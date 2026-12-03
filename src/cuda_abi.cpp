#include "xia_sim/cuda_abi.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr std::uint8_t ImageMagic[XIA_SIM_IMAGE_V1_MAGIC_SIZE] = {
    'X', 'I', 'A', 'I', 'M', 'G', '1', '\0'};
constexpr std::uint64_t FnvOffsetBasis = UINT64_C(14695981039346656037);
constexpr std::uint64_t FnvPrime = UINT64_C(1099511628211);
constexpr std::uint32_t CudaFatBinaryMagic = UINT32_C(0x466243b1);
constexpr std::uint32_t CudaFatBinaryVersion = 1;
constexpr std::size_t MaximumKernelNameSize = 4096;
constexpr std::uint64_t MaximumThreadsPerBlock = 1024;

thread_local cudaError_t cuda_abi_error = cudaSuccess;

cudaError_t remember(cudaError_t error) noexcept {
  if (error != cudaSuccess) {
    cuda_abi_error = error;
  }
  return error;
}

unsigned remember_as_unsigned(cudaError_t error) noexcept {
  return static_cast<unsigned>(remember(error));
}

std::uint16_t load_u16_le(const std::uint8_t *bytes) noexcept {
  return static_cast<std::uint16_t>(
      static_cast<std::uint16_t>(bytes[0]) |
      static_cast<std::uint16_t>(static_cast<std::uint16_t>(bytes[1]) << 8U));
}

std::uint32_t load_u32_le(const std::uint8_t *bytes) noexcept {
  std::uint32_t value = 0;
  for (unsigned index = 0; index < 4; ++index) {
    value |= static_cast<std::uint32_t>(bytes[index])
             << static_cast<unsigned>(index * 8U);
  }
  return value;
}

std::uint64_t load_u64_le(const std::uint8_t *bytes) noexcept {
  std::uint64_t value = 0;
  for (unsigned index = 0; index < 8; ++index) {
    value |= static_cast<std::uint64_t>(bytes[index])
             << static_cast<unsigned>(index * 8U);
  }
  return value;
}

struct ParsedImageHeader {
  std::uint64_t image_size = 0;
  std::uint64_t payload_offset = 0;
  std::uint64_t payload_size = 0;
  std::uint64_t payload_hash = 0;
  std::uint32_t flags = 0;
};

xia_sim_image_status parse_image_header(const void *image,
                                        std::size_t available_size,
                                        ParsedImageHeader &parsed) noexcept {
  if (image == nullptr) {
    return XIA_SIM_IMAGE_NULL;
  }
  if (available_size < XIA_SIM_IMAGE_V1_HEADER_SIZE) {
    return XIA_SIM_IMAGE_TRUNCATED;
  }

  const auto *bytes = static_cast<const std::uint8_t *>(image);
  if (std::memcmp(bytes, ImageMagic, sizeof(ImageMagic)) != 0) {
    return XIA_SIM_IMAGE_BAD_MAGIC;
  }

  const std::uint16_t version_major = load_u16_le(bytes + 8);
  const std::uint16_t version_minor = load_u16_le(bytes + 10);
  if (version_major != XIA_SIM_IMAGE_V1_VERSION_MAJOR ||
      version_minor != XIA_SIM_IMAGE_V1_VERSION_MINOR) {
    return XIA_SIM_IMAGE_UNSUPPORTED_VERSION;
  }

  const std::uint32_t header_size = load_u32_le(bytes + 12);
  parsed.image_size = load_u64_le(bytes + 16);
  const std::uint64_t image_size_complement = load_u64_le(bytes + 24);
  parsed.payload_offset = load_u64_le(bytes + 32);
  parsed.payload_size = load_u64_le(bytes + 40);
  parsed.payload_hash = load_u64_le(bytes + 48);
  parsed.flags = load_u32_le(bytes + 56);
  const std::uint32_t reserved = load_u32_le(bytes + 60);

  if (header_size != XIA_SIM_IMAGE_V1_HEADER_SIZE ||
      image_size_complement != ~parsed.image_size ||
      parsed.payload_offset != XIA_SIM_IMAGE_V1_HEADER_SIZE ||
      parsed.payload_size == 0 ||
      parsed.flags != XIA_SIM_IMAGE_V1_FLAGS_NONE || reserved != 0) {
    return XIA_SIM_IMAGE_MALFORMED_HEADER;
  }

  if (parsed.image_size > XIA_SIM_IMAGE_V1_MAX_SIZE ||
      parsed.image_size >
          static_cast<std::uint64_t>(
              std::numeric_limits<std::size_t>::max())) {
    return XIA_SIM_IMAGE_TOO_LARGE;
  }

  if (parsed.payload_size >
          std::numeric_limits<std::uint64_t>::max() -
              parsed.payload_offset ||
      parsed.payload_offset + parsed.payload_size != parsed.image_size) {
    return XIA_SIM_IMAGE_MALFORMED_HEADER;
  }

  if (parsed.image_size != static_cast<std::uint64_t>(available_size)) {
    return XIA_SIM_IMAGE_SIZE_MISMATCH;
  }
  return XIA_SIM_IMAGE_VALID;
}

bool checked_multiply(std::uint64_t left, std::uint64_t right,
                      std::uint64_t &result) noexcept {
  if (left != 0 &&
      right > std::numeric_limits<std::uint64_t>::max() / left) {
    return false;
  }
  result = left * right;
  return true;
}

bool valid_launch_dimensions(dim3 grid, dim3 block) noexcept {
  if (grid.x == 0 || grid.y == 0 || grid.z == 0 || block.x == 0 ||
      block.y == 0 || block.z == 0) {
    return false;
  }

  std::uint64_t block_xy = 0;
  std::uint64_t block_volume = 0;
  std::uint64_t grid_xy = 0;
  std::uint64_t grid_volume = 0;
  return checked_multiply(block.x, block.y, block_xy) &&
         checked_multiply(block_xy, block.z, block_volume) &&
         block_volume <= MaximumThreadsPerBlock &&
         checked_multiply(grid.x, grid.y, grid_xy) &&
         checked_multiply(grid_xy, grid.z, grid_volume);
}

struct CallConfiguration {
  dim3 grid;
  dim3 block;
  std::size_t shared_memory_bytes = 0;
  cudaStream_t stream = nullptr;
};

thread_local std::vector<CallConfiguration> call_configuration_stack;

/*
 * This is the wrapper layout emitted by Clang around the bytes passed to
 * __cudaRegisterFatBinary. It is a host ABI structure, unlike the fixed-width
 * XIA image header stored at data.
 */
struct CudaFatBinaryWrapper {
  std::uint32_t magic;
  std::uint32_t version;
  const void *data;
  const void *unused;
};

struct RegisteredModule {
  void **handle = nullptr;
  const std::uint8_t *image = nullptr;
  std::size_t image_size = 0;
  std::atomic<bool> registration_ended{false};
  std::unordered_map<const void *, std::string> kernels;
};

struct RegisteredKernel {
  std::shared_ptr<RegisteredModule> module;
  std::string device_name;
};

class RegistrationState {
public:
  void **register_image(const void *image, std::size_t image_size) noexcept {
    void **handle = new (std::nothrow) void *(nullptr);
    if (handle == nullptr) {
      remember(cudaErrorMemoryAllocation);
      return nullptr;
    }

    std::shared_ptr<RegisteredModule> module;
    try {
      module = std::make_shared<RegisteredModule>();
      module->handle = handle;
      module->image = static_cast<const std::uint8_t *>(image);
      module->image_size = image_size;

      std::lock_guard<std::mutex> lock(mutex_);
      const auto inserted = modules_.emplace(handle, module);
      if (!inserted.second) {
        delete handle;
        remember(cudaErrorInitializationError);
        return nullptr;
      }
    } catch (const std::bad_alloc &) {
      delete handle;
      remember(cudaErrorMemoryAllocation);
      return nullptr;
    }
    return handle;
  }

  int register_function(void **handle, const void *host_function,
                        const std::string &device_name) noexcept {
    if (handle == nullptr || host_function == nullptr || device_name.empty()) {
      remember(cudaErrorInvalidValue);
      return static_cast<int>(cudaErrorInvalidValue);
    }

    try {
      std::lock_guard<std::mutex> lock(mutex_);
      const auto module_iterator = modules_.find(handle);
      if (module_iterator == modules_.end() ||
          module_iterator->second->registration_ended.load(
              std::memory_order_acquire)) {
        remember(cudaErrorInitializationError);
        return static_cast<int>(cudaErrorInitializationError);
      }

      const auto kernel_iterator = kernels_.find(host_function);
      if (kernel_iterator != kernels_.end()) {
        if (kernel_iterator->second.module == module_iterator->second &&
            kernel_iterator->second.device_name == device_name) {
          return 0;
        }
        remember(cudaErrorInvalidValue);
        return static_cast<int>(cudaErrorInvalidValue);
      }

      module_iterator->second->kernels.emplace(host_function, device_name);
      kernels_.emplace(
          host_function,
          RegisteredKernel{module_iterator->second, device_name});
      return 0;
    } catch (const std::bad_alloc &) {
      remember(cudaErrorMemoryAllocation);
      return static_cast<int>(cudaErrorMemoryAllocation);
    }
  }

  void end_registration(void **handle) noexcept {
    if (handle == nullptr) {
      remember(cudaErrorInvalidValue);
      return;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const auto iterator = modules_.find(handle);
    if (iterator == modules_.end()) {
      remember(cudaErrorInvalidValue);
      return;
    }
    iterator->second->registration_ended.store(true,
                                                std::memory_order_release);
  }

  std::shared_ptr<RegisteredModule>
  find_launch_module(const void *host_function) noexcept {
    if (host_function == nullptr) {
      return nullptr;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const auto iterator = kernels_.find(host_function);
    if (iterator == kernels_.end()) {
      return nullptr;
    }
    return iterator->second.module;
  }

  void unregister_image(void **handle) noexcept {
    if (handle == nullptr) {
      return;
    }

    std::shared_ptr<RegisteredModule> module;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const auto iterator = modules_.find(handle);
      if (iterator == modules_.end()) {
        remember(cudaErrorInvalidValue);
        return;
      }
      module = std::move(iterator->second);
      modules_.erase(iterator);

      for (const auto &kernel : module->kernels) {
        const auto registered = kernels_.find(kernel.first);
        if (registered != kernels_.end() &&
            registered->second.module == module) {
          kernels_.erase(registered);
        }
      }
    }
    delete handle;
  }

private:
  std::mutex mutex_;
  std::unordered_map<void **, std::shared_ptr<RegisteredModule>> modules_;
  std::unordered_map<const void *, RegisteredKernel> kernels_;
};

RegistrationState &registrations() {
  static RegistrationState state;
  return state;
}

bool bounded_string(const char *text, std::string &result) {
  if (text == nullptr) {
    return false;
  }
  std::size_t length = 0;
  while (length < MaximumKernelNameSize && text[length] != '\0') {
    ++length;
  }
  if (length == 0 || length == MaximumKernelNameSize) {
    return false;
  }
  result.assign(text, length);
  return true;
}

} // namespace

extern "C" std::uint64_t
xiaSimImagePayloadHashV1(const void *payload,
                         std::size_t payload_size) {
  if (payload == nullptr && payload_size != 0) {
    return 0;
  }

  const auto *bytes = static_cast<const std::uint8_t *>(payload);
  std::uint64_t hash = FnvOffsetBasis;
  for (std::size_t index = 0; index < payload_size; ++index) {
    hash ^= bytes[index];
    hash *= FnvPrime;
  }
  return hash;
}

extern "C" xia_sim_image_status
xiaSimValidateImageV1(const void *image, std::size_t available_size,
                      xia_sim_image_view_v1 *view) {
  if (view != nullptr) {
    *view = {};
  }

  ParsedImageHeader parsed;
  const xia_sim_image_status header_status =
      parse_image_header(image, available_size, parsed);
  if (header_status != XIA_SIM_IMAGE_VALID) {
    return header_status;
  }

  const auto *bytes = static_cast<const std::uint8_t *>(image);
  const auto payload_offset = static_cast<std::size_t>(parsed.payload_offset);
  const auto payload_size = static_cast<std::size_t>(parsed.payload_size);
  const std::uint64_t actual_hash =
      xiaSimImagePayloadHashV1(bytes + payload_offset, payload_size);
  if (actual_hash != parsed.payload_hash) {
    return XIA_SIM_IMAGE_HASH_MISMATCH;
  }

  if (view != nullptr) {
    view->image = bytes;
    view->image_size = available_size;
    view->payload = bytes + payload_offset;
    view->payload_size = payload_size;
    view->flags = parsed.flags;
  }
  return XIA_SIM_IMAGE_VALID;
}

extern "C" const char *
xiaSimImageStatusString(xia_sim_image_status status) {
  switch (status) {
  case XIA_SIM_IMAGE_VALID:
    return "valid XIA image v1";
  case XIA_SIM_IMAGE_NULL:
    return "null XIA image";
  case XIA_SIM_IMAGE_TRUNCATED:
    return "truncated XIA image header";
  case XIA_SIM_IMAGE_BAD_MAGIC:
    return "unrecognized XIA image magic";
  case XIA_SIM_IMAGE_UNSUPPORTED_VERSION:
    return "unsupported XIA image version";
  case XIA_SIM_IMAGE_MALFORMED_HEADER:
    return "malformed XIA image header";
  case XIA_SIM_IMAGE_TOO_LARGE:
    return "XIA image exceeds the v1 size limit";
  case XIA_SIM_IMAGE_SIZE_MISMATCH:
    return "XIA image size does not match its header";
  case XIA_SIM_IMAGE_HASH_MISMATCH:
    return "XIA image payload hash mismatch";
  }
  return "unknown XIA image validation status";
}

extern "C" unsigned
__cudaPushCallConfiguration(dim3 grid_dimension, dim3 block_dimension,
                            std::size_t shared_memory_bytes,
                            cudaStream_t stream) {
  if (!valid_launch_dimensions(grid_dimension, block_dimension)) {
    return remember_as_unsigned(cudaErrorInvalidConfiguration);
  }

  try {
    call_configuration_stack.push_back(CallConfiguration{
        grid_dimension, block_dimension, shared_memory_bytes, stream});
  } catch (const std::bad_alloc &) {
    return remember_as_unsigned(cudaErrorMemoryAllocation);
  }
  return static_cast<unsigned>(cudaSuccess);
}

extern "C" unsigned
__cudaPopCallConfiguration(dim3 *grid_dimension, dim3 *block_dimension,
                           std::size_t *shared_memory_bytes,
                           cudaStream_t *stream) {
  if (grid_dimension == nullptr || block_dimension == nullptr ||
      shared_memory_bytes == nullptr || stream == nullptr) {
    return remember_as_unsigned(cudaErrorInvalidValue);
  }
  if (call_configuration_stack.empty()) {
    return remember_as_unsigned(cudaErrorInvalidConfiguration);
  }

  const CallConfiguration configuration = call_configuration_stack.back();
  call_configuration_stack.pop_back();
  *grid_dimension = configuration.grid;
  *block_dimension = configuration.block;
  *shared_memory_bytes = configuration.shared_memory_bytes;
  *stream = configuration.stream;
  return static_cast<unsigned>(cudaSuccess);
}

extern "C" cudaError_t
cudaLaunchKernel(const void *host_function, dim3 grid_dimension,
                 dim3 block_dimension, void **arguments,
                 std::size_t shared_memory_bytes, cudaStream_t stream) {
  (void)arguments;
  (void)shared_memory_bytes;
  (void)stream;

  if (host_function == nullptr) {
    return remember(cudaErrorInvalidValue);
  }
  if (!valid_launch_dimensions(grid_dimension, block_dimension)) {
    return remember(cudaErrorInvalidConfiguration);
  }

  const std::shared_ptr<RegisteredModule> module =
      registrations().find_launch_module(host_function);
  if (!module) {
    return remember(cudaErrorInvalidValue);
  }
  if (!module->registration_ended.load(std::memory_order_acquire)) {
    return remember(cudaErrorInitializationError);
  }

  xia_sim_image_view_v1 view{};
  if (xiaSimValidateImageV1(module->image, module->image_size, &view) !=
      XIA_SIM_IMAGE_VALID) {
    return remember(cudaErrorInvalidValue);
  }

  /*
   * A valid compiler-produced XIA image is intentionally not routed to the
   * host-reference executor. Until an XIA executor exists, the only correct
   * result is an explicit unsupported error.
   */
  return remember(cudaErrorNotSupported);
}

extern "C" void **__cudaRegisterFatBinary(void *fat_binary) {
  if (fat_binary == nullptr) {
    remember(cudaErrorInvalidValue);
    return nullptr;
  }

  CudaFatBinaryWrapper wrapper{};
  std::memcpy(&wrapper, fat_binary, sizeof(wrapper));
  if (wrapper.magic != CudaFatBinaryMagic ||
      wrapper.version != CudaFatBinaryVersion || wrapper.data == nullptr ||
      wrapper.unused != nullptr) {
    remember(cudaErrorInvalidValue);
    return nullptr;
  }

  ParsedImageHeader parsed;
  const xia_sim_image_status header_status =
      parse_image_header(wrapper.data, XIA_SIM_IMAGE_V1_HEADER_SIZE, parsed);
  if (header_status != XIA_SIM_IMAGE_SIZE_MISMATCH &&
      header_status != XIA_SIM_IMAGE_VALID) {
    remember(cudaErrorInvalidValue);
    return nullptr;
  }

  if (parsed.image_size >
      static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    remember(cudaErrorInvalidValue);
    return nullptr;
  }
  const auto image_size = static_cast<std::size_t>(parsed.image_size);
  if (xiaSimValidateImageV1(wrapper.data, image_size, nullptr) !=
      XIA_SIM_IMAGE_VALID) {
    remember(cudaErrorInvalidValue);
    return nullptr;
  }
  return registrations().register_image(wrapper.data, image_size);
}

extern "C" int
__cudaRegisterFunction(void **fat_binary_handle,
                       const char *host_function, char *device_function,
                       const char *device_name, int thread_limit,
                       uint3 *thread_id, uint3 *block_id,
                       dim3 *block_dimension, dim3 *grid_dimension,
                       int *warp_size) {
  if (thread_limit != -1 || thread_id != nullptr || block_id != nullptr ||
      block_dimension != nullptr || grid_dimension != nullptr ||
      warp_size != nullptr) {
    remember(cudaErrorNotSupported);
    return static_cast<int>(cudaErrorNotSupported);
  }

  std::string registered_device_function;
  std::string registered_device_name;
  try {
    if (!bounded_string(device_function, registered_device_function) ||
        !bounded_string(device_name, registered_device_name) ||
        registered_device_function != registered_device_name) {
      remember(cudaErrorInvalidValue);
      return static_cast<int>(cudaErrorInvalidValue);
    }
  } catch (const std::bad_alloc &) {
    remember(cudaErrorMemoryAllocation);
    return static_cast<int>(cudaErrorMemoryAllocation);
  }

  return registrations().register_function(
      fat_binary_handle, static_cast<const void *>(host_function),
      registered_device_name);
}

extern "C" void
__cudaRegisterFatBinaryEnd(void **fat_binary_handle) {
  registrations().end_registration(fat_binary_handle);
}

extern "C" void
__cudaUnregisterFatBinary(void **fat_binary_handle) {
  registrations().unregister_image(fat_binary_handle);
}

namespace xia {
namespace sim {
namespace detail {

cudaError_t peek_cuda_abi_error() noexcept { return cuda_abi_error; }

cudaError_t take_cuda_abi_error() noexcept {
  const cudaError_t result = cuda_abi_error;
  cuda_abi_error = cudaSuccess;
  return result;
}

} // namespace detail
} // namespace sim
} // namespace xia
