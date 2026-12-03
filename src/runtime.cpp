#include "xia_sim/runtime.h"
#include "cuda_runtime.h"
#include "xia_sim/cuda_abi.h"

#include <algorithm>
#include <cerrno>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

thread_local uint3 threadIdx{};
thread_local uint3 blockIdx{};
thread_local dim3 blockDim{};
thread_local dim3 gridDim{};

namespace {

thread_local cudaError_t last_error = cudaSuccess;

struct Allocation {
  void *base = nullptr;
  std::size_t size = 0;
};

enum class PointerRangeKind {
  host,
  device_valid,
  device_out_of_bounds,
};

struct PendingLaunch {
  std::string kernel_name;
  dim3 grid;
  dim3 block;
  std::function<void()> invocation;
};

bool checked_multiply(std::uint64_t left, std::uint64_t right,
                      std::uint64_t &result) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    return false;
  }
  result = left * right;
  return true;
}

bool volume(dim3 value, std::uint64_t &result) {
  std::uint64_t xy = 0;
  return checked_multiply(value.x, value.y, xy) &&
         checked_multiply(xy, value.z, result);
}

std::uint64_t maximum_work_items() {
  constexpr std::uint64_t DefaultLimit = 16ULL * 1024ULL * 1024ULL;
  const char *text = std::getenv("XIA_SIM_MAX_WORK_ITEMS");
  if (text == nullptr || text[0] == '\0') {
    return DefaultLimit;
  }

  errno = 0;
  char *end = nullptr;
  const unsigned long long parsed = std::strtoull(text, &end, 10);
  if (errno != 0 || end == text || *end != '\0' || parsed == 0) {
    return DefaultLimit;
  }
  return static_cast<std::uint64_t>(parsed);
}

bool tracing_enabled() {
  const char *value = std::getenv("XIA_SIM_TRACE");
  return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

bool xia_executor_requested() {
  const char *value = std::getenv("XIA_SIM_EXECUTOR");
  return value != nullptr &&
         (std::strcmp(value, "xia") == 0 || std::strcmp(value, "xia-isa") == 0);
}

constexpr std::size_t DefaultDevicePrintfBufferSize = 1024U * 1024U;

std::size_t maximum_device_printf_bytes() {
  const char *text = std::getenv("XIA_SIM_PRINTF_BUFFER_SIZE");
  if (text == nullptr || text[0] == '\0') {
    return DefaultDevicePrintfBufferSize;
  }

  errno = 0;
  char *end = nullptr;
  const unsigned long long parsed = std::strtoull(text, &end, 10);
  if (errno != 0 || end == text || *end != '\0' ||
      parsed > std::numeric_limits<std::size_t>::max()) {
    return DefaultDevicePrintfBufferSize;
  }
  return static_cast<std::size_t>(parsed);
}

struct DevicePrintfBuffer {
  explicit DevicePrintfBuffer(std::size_t byte_capacity)
      : capacity(byte_capacity) {}

  bool append(const char *characters, std::size_t length) {
    const std::size_t remaining = capacity - text.size();
    const std::size_t accepted = std::min(remaining, length);
    text.append(characters, accepted);
    if (accepted != length) {
      overflowed = true;
      return false;
    }
    return true;
  }

  std::string text;
  std::size_t capacity = 0;
  bool overflowed = false;
};

thread_local DevicePrintfBuffer *active_device_printf_buffer = nullptr;

class ScopedDevicePrintfCapture {
public:
  explicit ScopedDevicePrintfCapture(DevicePrintfBuffer &buffer)
      : previous_(active_device_printf_buffer) {
    active_device_printf_buffer = &buffer;
  }

  ScopedDevicePrintfCapture(const ScopedDevicePrintfCapture &) = delete;
  ScopedDevicePrintfCapture &
  operator=(const ScopedDevicePrintfCapture &) = delete;

  ~ScopedDevicePrintfCapture() { active_device_printf_buffer = previous_; }

private:
  DevicePrintfBuffer *previous_;
};

int capture_device_vprintf(const char *format, va_list arguments) noexcept {
  if (format == nullptr || active_device_printf_buffer == nullptr) {
    return -1;
  }

  try {
    va_list length_arguments;
    va_copy(length_arguments, arguments);
    const int required = std::vsnprintf(nullptr, 0, format, length_arguments);
    va_end(length_arguments);
    if (required < 0) {
      return -1;
    }

    std::vector<char> formatted(static_cast<std::size_t>(required) + 1U);
    va_list format_arguments;
    va_copy(format_arguments, arguments);
    const int written = std::vsnprintf(formatted.data(), formatted.size(),
                                       format, format_arguments);
    va_end(format_arguments);
    if (written != required) {
      return -1;
    }

    return active_device_printf_buffer->append(
               formatted.data(), static_cast<std::size_t>(required))
               ? required
               : -1;
  } catch (...) {
    return -1;
  }
}

void flush_device_printf(const char *kernel_name,
                         const DevicePrintfBuffer &buffer) {
  if (!buffer.text.empty()) {
    (void)std::fwrite(buffer.text.data(), 1, buffer.text.size(), stdout);
    (void)std::fflush(stdout);
  }
  if (buffer.overflowed) {
    std::fprintf(stderr,
                 "[xia-sim] device printf buffer exhausted for kernel '%s' "
                 "(limit=%zu bytes); output was truncated\n",
                 kernel_name, buffer.capacity);
  }
}

cudaError_t remember(cudaError_t error) {
  if (error != cudaSuccess) {
    last_error = error;
  }
  return error;
}

class RuntimeState {
public:
  RuntimeState() = default;
  RuntimeState(const RuntimeState &) = delete;
  RuntimeState &operator=(const RuntimeState &) = delete;

  ~RuntimeState() {
    for (const auto &entry : allocations_) {
      std::free(entry.second.base);
    }
  }

  cudaError_t allocate(void **output, std::size_t size) {
    if (output == nullptr || size == 0) {
      return cudaErrorInvalidValue;
    }

    void *storage = std::malloc(size);
    if (storage == nullptr) {
      *output = nullptr;
      return cudaErrorMemoryAllocation;
    }

    const auto address = reinterpret_cast<std::uintptr_t>(storage);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      allocations_.emplace(address, Allocation{storage, size});
    }
    *output = storage;
    return cudaSuccess;
  }

  cudaError_t release(void *pointer) {
    if (pointer == nullptr) {
      return cudaSuccess;
    }

    const auto address = reinterpret_cast<std::uintptr_t>(pointer);
    void *storage = nullptr;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const auto iterator = allocations_.find(address);
      if (iterator == allocations_.end()) {
        return cudaErrorInvalidDevicePointer;
      }
      storage = iterator->second.base;
      allocations_.erase(iterator);
    }
    std::free(storage);
    return cudaSuccess;
  }

  PointerRangeKind classify_pointer_range(const void *pointer,
                                          std::size_t size) const {
    if (pointer == nullptr) {
      return PointerRangeKind::host;
    }

    const auto address = reinterpret_cast<std::uintptr_t>(pointer);
    std::lock_guard<std::mutex> lock(mutex_);
    const auto upper = allocations_.upper_bound(address);
    if (upper == allocations_.begin()) {
      return PointerRangeKind::host;
    }

    const auto candidate = std::prev(upper);
    const std::uintptr_t base = candidate->first;
    const std::size_t allocation_size = candidate->second.size;
    if (address < base) {
      return PointerRangeKind::host;
    }

    const std::uintptr_t offset_address = address - base;
    if (offset_address > allocation_size) {
      return PointerRangeKind::host;
    }
    const auto offset = static_cast<std::size_t>(offset_address);
    return size <= allocation_size - offset
               ? PointerRangeKind::device_valid
               : PointerRangeKind::device_out_of_bounds;
  }

  cudaError_t enqueue(const char *kernel_name, dim3 grid, dim3 block,
                      std::size_t shared_memory_bytes, cudaStream_t stream,
                      std::function<void()> invocation) {
    if (kernel_name == nullptr || kernel_name[0] == '\0' || !invocation) {
      return cudaErrorInvalidValue;
    }
    if (stream != nullptr || shared_memory_bytes != 0) {
      return cudaErrorNotSupported;
    }
    if (xia_executor_requested()) {
      if (tracing_enabled()) {
        std::fprintf(
            stderr,
            "[xia-sim] refused HOST_REF kernel '%s': "
            "XIA_SIM_EXECUTOR=xia requires a compiler-produced XIA image\n",
            kernel_name);
      }
      return cudaErrorNotSupported;
    }
    if (grid.x == 0 || grid.y == 0 || grid.z == 0 || block.x == 0 ||
        block.y == 0 || block.z == 0) {
      return cudaErrorInvalidConfiguration;
    }

    std::uint64_t block_work_items = 0;
    std::uint64_t grid_blocks = 0;
    std::uint64_t total_work_items = 0;
    if (!volume(block, block_work_items) || block_work_items > 1024 ||
        !volume(grid, grid_blocks) ||
        !checked_multiply(block_work_items, grid_blocks, total_work_items) ||
        total_work_items > maximum_work_items()) {
      return cudaErrorInvalidConfiguration;
    }

    std::lock_guard<std::mutex> execution_lock(execution_mutex_);
    std::lock_guard<std::mutex> lock(mutex_);
    pending_.push_back(
        PendingLaunch{kernel_name, grid, block, std::move(invocation)});
    return cudaSuccess;
  }

  cudaError_t synchronize() {
    std::lock_guard<std::mutex> execution_lock(execution_mutex_);
    return drain_pending();
  }

  template <typename Operation>
  cudaError_t synchronize_then(Operation &&operation) {
    std::lock_guard<std::mutex> execution_lock(execution_mutex_);
    const cudaError_t synchronization = drain_pending();
    if (synchronization != cudaSuccess) {
      return synchronization;
    }
    return std::forward<Operation>(operation)();
  }

  cudaError_t reset() {
    std::lock_guard<std::mutex> execution_lock(execution_mutex_);
    const cudaError_t synchronization = drain_pending();

    std::vector<void *> storage;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      storage.reserve(allocations_.size());
      for (const auto &entry : allocations_) {
        storage.push_back(entry.second.base);
      }
      allocations_.clear();
      pending_.clear();
    }

    for (void *pointer : storage) {
      std::free(pointer);
    }
    return synchronization;
  }

private:
  cudaError_t drain_pending() {
    for (;;) {
      PendingLaunch launch;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (pending_.empty()) {
          return cudaSuccess;
        }
        launch = std::move(pending_.front());
        pending_.pop_front();
      }

      const cudaError_t result = execute(launch);
      if (result != cudaSuccess) {
        std::lock_guard<std::mutex> lock(mutex_);
        pending_.clear();
        return result;
      }
    }
  }

  cudaError_t execute(const PendingLaunch &launch) {
    std::uint64_t block_work_items = 0;
    std::uint64_t grid_blocks = 0;
    std::uint64_t total_work_items = 0;
    (void)volume(launch.block, block_work_items);
    (void)volume(launch.grid, grid_blocks);
    (void)checked_multiply(block_work_items, grid_blocks, total_work_items);

    if (tracing_enabled()) {
      std::fprintf(stderr,
                   "[xia-sim] engine=host-reference-v1 kernel=%s "
                   "grid=(%u,%u,%u) block=(%u,%u,%u) work_items=%llu\n",
                   launch.kernel_name.c_str(), launch.grid.x, launch.grid.y,
                   launch.grid.z, launch.block.x, launch.block.y,
                   launch.block.z,
                   static_cast<unsigned long long>(total_work_items));
    }

    gridDim = launch.grid;
    blockDim = launch.block;

    DevicePrintfBuffer device_printf(maximum_device_printf_bytes());
    cudaError_t execution_result = cudaSuccess;
    {
      ScopedDevicePrintfCapture capture(device_printf);
      try {
        for (unsigned int block_z = 0; block_z < launch.grid.z; ++block_z) {
          for (unsigned int block_y = 0; block_y < launch.grid.y; ++block_y) {
            for (unsigned int block_x = 0; block_x < launch.grid.x; ++block_x) {
              blockIdx = uint3{block_x, block_y, block_z};
              for (unsigned int thread_z = 0; thread_z < launch.block.z;
                   ++thread_z) {
                for (unsigned int thread_y = 0; thread_y < launch.block.y;
                     ++thread_y) {
                  for (unsigned int thread_x = 0; thread_x < launch.block.x;
                       ++thread_x) {
                    threadIdx = uint3{thread_x, thread_y, thread_z};
                    launch.invocation();
                  }
                }
              }
            }
          }
        }
      } catch (const std::exception &error) {
        if (tracing_enabled()) {
          std::fprintf(stderr, "[xia-sim] kernel '%s' failed: %s\n",
                       launch.kernel_name.c_str(), error.what());
        }
        execution_result = cudaErrorLaunchFailure;
      } catch (...) {
        if (tracing_enabled()) {
          std::fprintf(stderr, "[xia-sim] kernel '%s' failed: unknown error\n",
                       launch.kernel_name.c_str());
        }
        execution_result = cudaErrorLaunchFailure;
      }
    }

    flush_device_printf(launch.kernel_name.c_str(), device_printf);
    return execution_result;
  }

  std::mutex execution_mutex_;
  mutable std::mutex mutex_;
  std::map<std::uintptr_t, Allocation> allocations_;
  std::deque<PendingLaunch> pending_;
};

RuntimeState &runtime() {
  static RuntimeState state;
  return state;
}

cudaError_t synchronize_and_remember() {
  return remember(runtime().synchronize());
}

} // namespace

extern "C" int xiaSimDevicePrintf(const char *format, ...) {
  va_list arguments;
  va_start(arguments, format);
  const int result = capture_device_vprintf(format, arguments);
  va_end(arguments);
  return result;
}

extern "C" cudaError_t cudaMalloc(void **device_pointer, std::size_t size) {
  return remember(runtime().allocate(device_pointer, size));
}

extern "C" cudaError_t cudaFree(void *device_pointer) {
  return remember(runtime().synchronize_then(
      [device_pointer] { return runtime().release(device_pointer); }));
}

extern "C" cudaError_t cudaMemcpy(void *destination, const void *source,
                                  std::size_t size, enum cudaMemcpyKind kind) {
  return remember(runtime().synchronize_then([&] {
    if (size == 0) {
      return cudaSuccess;
    }
    if (destination == nullptr || source == nullptr) {
      return cudaErrorInvalidValue;
    }

    const PointerRangeKind destination_range =
        runtime().classify_pointer_range(destination, size);
    const PointerRangeKind source_range =
        runtime().classify_pointer_range(source, size);
    if (destination_range == PointerRangeKind::device_out_of_bounds ||
        source_range == PointerRangeKind::device_out_of_bounds) {
      return cudaErrorInvalidValue;
    }

    const bool destination_is_device =
        destination_range == PointerRangeKind::device_valid;
    const bool source_is_device =
        source_range == PointerRangeKind::device_valid;

    cudaMemcpyKind resolved_kind = kind;
    if (kind == cudaMemcpyDefault) {
      if (destination_is_device && source_is_device) {
        resolved_kind = cudaMemcpyDeviceToDevice;
      } else if (destination_is_device) {
        resolved_kind = cudaMemcpyHostToDevice;
      } else if (source_is_device) {
        resolved_kind = cudaMemcpyDeviceToHost;
      } else {
        resolved_kind = cudaMemcpyHostToHost;
      }
    }

    bool direction_is_valid = false;
    switch (resolved_kind) {
    case cudaMemcpyHostToHost:
      direction_is_valid = !destination_is_device && !source_is_device;
      break;
    case cudaMemcpyHostToDevice:
      direction_is_valid = destination_is_device && !source_is_device;
      break;
    case cudaMemcpyDeviceToHost:
      direction_is_valid = !destination_is_device && source_is_device;
      break;
    case cudaMemcpyDeviceToDevice:
      direction_is_valid = destination_is_device && source_is_device;
      break;
    case cudaMemcpyDefault:
      break;
    }

    if (!direction_is_valid) {
      return cudaErrorInvalidMemcpyDirection;
    }

    std::memmove(destination, source, size);
    return cudaSuccess;
  }));
}

extern "C" cudaError_t cudaMemset(void *device_pointer, int value,
                                  std::size_t size) {
  return remember(runtime().synchronize_then([&] {
    if (size == 0) {
      return cudaSuccess;
    }
    const PointerRangeKind range =
        runtime().classify_pointer_range(device_pointer, size);
    if (range == PointerRangeKind::device_out_of_bounds) {
      return cudaErrorInvalidValue;
    }
    if (range != PointerRangeKind::device_valid) {
      return cudaErrorInvalidDevicePointer;
    }
    std::memset(device_pointer, value, size);
    return cudaSuccess;
  }));
}

extern "C" cudaError_t cudaDeviceSynchronize(void) {
  return synchronize_and_remember();
}

extern "C" cudaError_t cudaDeviceReset(void) {
  return remember(runtime().reset());
}

extern "C" cudaError_t cudaGetDeviceCount(int *count) {
  if (count == nullptr) {
    return remember(cudaErrorInvalidValue);
  }
  *count = 1;
  return cudaSuccess;
}

extern "C" cudaError_t cudaGetDevice(int *device) {
  if (device == nullptr) {
    return remember(cudaErrorInvalidValue);
  }
  *device = 0;
  return cudaSuccess;
}

extern "C" cudaError_t cudaSetDevice(int device) {
  return device == 0 ? cudaSuccess : remember(cudaErrorInvalidValue);
}

extern "C" cudaError_t cudaGetLastError(void) {
  const cudaError_t runtime_error = last_error;
  last_error = cudaSuccess;
  const cudaError_t abi_error = xia::sim::detail::take_cuda_abi_error();
  return runtime_error != cudaSuccess ? runtime_error : abi_error;
}

extern "C" cudaError_t cudaPeekAtLastError(void) {
  return last_error != cudaSuccess ? last_error
                                   : xia::sim::detail::peek_cuda_abi_error();
}

extern "C" const char *cudaGetErrorName(cudaError_t error) {
  switch (error) {
  case cudaSuccess:
    return "cudaSuccess";
  case cudaErrorInvalidValue:
    return "cudaErrorInvalidValue";
  case cudaErrorMemoryAllocation:
    return "cudaErrorMemoryAllocation";
  case cudaErrorInitializationError:
    return "cudaErrorInitializationError";
  case cudaErrorInvalidConfiguration:
    return "cudaErrorInvalidConfiguration";
  case cudaErrorInvalidDevicePointer:
    return "cudaErrorInvalidDevicePointer";
  case cudaErrorInvalidMemcpyDirection:
    return "cudaErrorInvalidMemcpyDirection";
  case cudaErrorNotReady:
    return "cudaErrorNotReady";
  case cudaErrorLaunchFailure:
    return "cudaErrorLaunchFailure";
  case cudaErrorNotSupported:
    return "cudaErrorNotSupported";
  case cudaErrorUnknown:
    return "cudaErrorUnknown";
  }
  return "cudaErrorUnknown";
}

extern "C" const char *cudaGetErrorString(cudaError_t error) {
  switch (error) {
  case cudaSuccess:
    return "no error";
  case cudaErrorInvalidValue:
    return "invalid argument";
  case cudaErrorMemoryAllocation:
    return "memory allocation failed";
  case cudaErrorInitializationError:
    return "runtime initialization failed";
  case cudaErrorInvalidConfiguration:
    return "invalid kernel launch configuration";
  case cudaErrorInvalidDevicePointer:
    return "invalid device pointer";
  case cudaErrorInvalidMemcpyDirection:
    return "invalid memcpy direction";
  case cudaErrorNotReady:
    return "operation not ready";
  case cudaErrorLaunchFailure:
    return "simulated kernel launch failed";
  case cudaErrorNotSupported:
    return "operation is not supported by the selected simulator executor";
  case cudaErrorUnknown:
    return "unknown error";
  }
  return "unknown error";
}

namespace xia {
namespace sim {
namespace detail {

cudaError_t enqueue_kernel_erased(const char *kernel_name, dim3 grid,
                                  dim3 block, std::size_t shared_memory_bytes,
                                  cudaStream_t stream,
                                  std::function<void()> invocation) {
  return remember(runtime().enqueue(kernel_name, grid, block,
                                    shared_memory_bytes, stream,
                                    std::move(invocation)));
}

[[noreturn]] void unsupported_barrier() {
  throw std::runtime_error(
      "__syncthreads is not supported by host-reference-v1");
}

} // namespace detail
} // namespace sim
} // namespace xia

extern "C" std::uint32_t xiaSimGetAbiVersion(void) {
  return XIA_SIM_ABI_VERSION;
}

extern "C" const char *xiaSimGetExecutionEngine(void) {
  return "host-reference-v1";
}

extern "C" const char *xiaSimGetVersionString(void) { return "0.2.0"; }
