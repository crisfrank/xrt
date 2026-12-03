#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(expression)                                                 \
  do {                                                                         \
    const cudaError_t error = (expression);                                    \
    if (error != cudaSuccess) {                                                \
      std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(error));     \
      return EXIT_FAILURE;                                                     \
    }                                                                          \
  } while (false)

__device__ int print_work_item(int value) {
  return printf("KERNEL_PRINTF block=%u thread=%u value=%d\n", blockIdx.x,
                threadIdx.x, value);
}

__global__ void printf_kernel(int *return_values, int base) {
  const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index == 0) {
    std::printf("KERNEL_PRINTF launch grid=%u block=%u\n", gridDim.x,
                blockDim.x);
  }
  return_values[index] = print_work_item(base + static_cast<int>(index));
}

int main() {
  constexpr int count = 4;
  int *device_return_values = nullptr;
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&device_return_values),
                        static_cast<std::size_t>(count) *
                            sizeof(*device_return_values)));

  printf_kernel<<<2, 2>>>(device_return_values, 40);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  int host_return_values[count] = {};
  CUDA_CHECK(cudaMemcpy(host_return_values, device_return_values,
                        sizeof(host_return_values), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(device_return_values));

  for (int value : host_return_values) {
    if (value <= 0) {
      std::fprintf(stderr, "device printf returned %d\n", value);
      return EXIT_FAILURE;
    }
  }

  std::puts("PRINTF TEST PASSED");
  return EXIT_SUCCESS;
}
