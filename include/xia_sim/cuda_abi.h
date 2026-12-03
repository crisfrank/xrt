#ifndef XIA_SIM_CUDA_ABI_H
#define XIA_SIM_CUDA_ABI_H

#include "cuda_runtime.h"
#include "xia_sim/image.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Modern Clang CUDA launch ABI. These declarations match the calls emitted by
 * the local Clang 23 host CUDA code generator.
 */
unsigned __cudaPushCallConfiguration(dim3 grid_dimension,
                                     dim3 block_dimension,
                                     size_t shared_memory_bytes = 0,
                                     cudaStream_t stream = 0);

unsigned __cudaPopCallConfiguration(dim3 *grid_dimension,
                                    dim3 *block_dimension,
                                    size_t *shared_memory_bytes,
                                    cudaStream_t *stream);

cudaError_t cudaLaunchKernel(const void *host_function,
                             dim3 grid_dimension, dim3 block_dimension,
                             void **arguments, size_t shared_memory_bytes,
                             cudaStream_t stream);

void **__cudaRegisterFatBinary(void *fat_binary);

int __cudaRegisterFunction(void **fat_binary_handle,
                           const char *host_function,
                           char *device_function,
                           const char *device_name,
                           int thread_limit,
                           uint3 *thread_id,
                           uint3 *block_id,
                           dim3 *block_dimension,
                           dim3 *grid_dimension,
                           int *warp_size);

void __cudaRegisterFatBinaryEnd(void **fat_binary_handle);
void __cudaUnregisterFatBinary(void **fat_binary_handle);

#ifdef __cplusplus
}

namespace xia {
namespace sim {
namespace detail {

/*
 * runtime.cpp currently owns the public cudaGetLastError state. These helpers
 * let that implementation consume errors produced inside compiler-generated
 * launch stubs without exposing another public CUDA entry point.
 */
cudaError_t peek_cuda_abi_error() noexcept;
cudaError_t take_cuda_abi_error() noexcept;

} // namespace detail
} // namespace sim
} // namespace xia
#endif

#endif
