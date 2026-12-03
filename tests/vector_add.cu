#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t error = (call);                                                \
    if (error != cudaSuccess) {                                                \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                   cudaGetErrorString(error));                                 \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

__global__ void vector_add_kernel(const float *a, const float *b, float *output,
                                  int n) {
  int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);

  if (index < n) {
    output[index] = a[index] + b[index];
  }
}

int main() {
  const int n = 1024;
  const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(float);

  std::vector<float> host_a(n);
  std::vector<float> host_b(n);
  std::vector<float> host_output(n);
  std::vector<float> host_reference(n);

  for (int i = 0; i < n; ++i) {
    host_a[i] = static_cast<float>(i) * 0.5F;
    host_b[i] = static_cast<float>(i) * 0.25F;
    host_reference[i] = host_a[i] + host_b[i];
  }

  float *device_a = nullptr;
  float *device_b = nullptr;
  float *device_output = nullptr;

  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&device_a), bytes));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&device_b), bytes));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&device_output), bytes));

  CUDA_CHECK(
      cudaMemcpy(device_a, host_a.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(
      cudaMemcpy(device_b, host_b.data(), bytes, cudaMemcpyHostToDevice));

  const int block_size = 256;
  const int grid_size = (n + block_size - 1) / block_size;

  vector_add_kernel<<<grid_size, block_size>>>(device_a, device_b,
                                               device_output, n);

  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaMemcpy(host_output.data(), device_output, bytes,
                        cudaMemcpyDeviceToHost));

  bool passed = true;
  const float tolerance = 1.0e-6F;
  for (int i = 0; i < n; ++i) {
    const float difference =
        std::fabs(host_output[i] - host_reference[i]);
    if (difference > tolerance) {
      std::printf(
          "Mismatch at index %d: device=%f, host=%f, diff=%f\n", i,
          host_output[i], host_reference[i], difference);
      passed = false;
      break;
    }
  }

  std::printf("%s\n", passed ? "TEST PASSED" : "TEST FAILED");

  CUDA_CHECK(cudaFree(device_a));
  CUDA_CHECK(cudaFree(device_b));
  CUDA_CHECK(cudaFree(device_output));

  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
