#include "cuda_runtime.h"
#include "xia_sim/runtime.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

int failures = 0;

void expect(bool condition, const char *message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message);
    ++failures;
  }
}

void scale_kernel(float *values, int count, float scale) {
  const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < static_cast<unsigned int>(count)) {
    values[index] *= scale;
  }
}

void barrier_kernel() { __syncthreads(); }

void test_in_flight_free_waits() {
  int *device_value = nullptr;
  expect(cudaMalloc(reinterpret_cast<void **>(&device_value),
                    sizeof(*device_value)) == cudaSuccess,
         "concurrency test allocation succeeds");
  if (device_value == nullptr) {
    return;
  }

  std::mutex gate_mutex;
  std::condition_variable gate_condition;
  bool kernel_entered = false;
  bool release_kernel = false;
  bool free_started = false;
  std::atomic<bool> free_completed{false};
  cudaError_t synchronize_result = cudaErrorUnknown;
  cudaError_t free_result = cudaErrorUnknown;

  const cudaError_t enqueue_result = xia::sim::detail::enqueue_kernel(
      "blocking_kernel", dim3(1), dim3(1), 0, nullptr, [&] {
        std::unique_lock<std::mutex> lock(gate_mutex);
        kernel_entered = true;
        gate_condition.notify_all();
        gate_condition.wait(lock, [&] { return release_kernel; });
      });
  expect(enqueue_result == cudaSuccess,
         "blocking concurrency-test kernel is queued");
  if (enqueue_result != cudaSuccess) {
    (void)cudaFree(device_value);
    (void)cudaGetLastError();
    return;
  }

  std::thread synchronize_thread(
      [&] { synchronize_result = cudaDeviceSynchronize(); });

  {
    std::unique_lock<std::mutex> lock(gate_mutex);
    const bool entered = gate_condition.wait_for(
        lock, std::chrono::seconds(2), [&] { return kernel_entered; });
    expect(entered, "blocking kernel starts within the test timeout");
    if (!entered) {
      release_kernel = true;
      gate_condition.notify_all();
    }
  }

  if (!kernel_entered) {
    synchronize_thread.join();
    (void)cudaFree(device_value);
    (void)cudaGetLastError();
    return;
  }

  std::thread free_thread([&] {
    {
      std::lock_guard<std::mutex> lock(gate_mutex);
      free_started = true;
      gate_condition.notify_all();
    }
    free_result = cudaFree(device_value);
    free_completed.store(true, std::memory_order_release);
  });

  {
    std::unique_lock<std::mutex> lock(gate_mutex);
    const bool started = gate_condition.wait_for(lock, std::chrono::seconds(2),
                                                 [&] { return free_started; });
    expect(started, "concurrent cudaFree starts within the test timeout");
  }

  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  expect(!free_completed.load(std::memory_order_acquire),
         "cudaFree waits for an in-flight default-queue kernel");

  {
    std::lock_guard<std::mutex> lock(gate_mutex);
    release_kernel = true;
  }
  gate_condition.notify_all();

  synchronize_thread.join();
  free_thread.join();
  expect(synchronize_result == cudaSuccess,
         "the blocking kernel synchronizes successfully");
  expect(free_result == cudaSuccess,
         "cudaFree succeeds after the in-flight kernel completes");
}

} // namespace

int main() {
  expect(xiaSimGetAbiVersion() == XIA_SIM_ABI_VERSION,
         "runtime ABI version is visible");
  expect(std::strcmp(xiaSimGetExecutionEngine(), "host-reference-v1") == 0,
         "bring-up executor is explicitly identified");

  expect(xiaSimDevicePrintf("outside kernel\n") == -1,
         "device printf rejects calls outside a simulated work-item");

  constexpr int Count = 37;
  constexpr std::size_t Bytes = Count * sizeof(float);
  std::vector<float> input(Count);
  std::vector<float> output(Count, 0.0F);
  for (int index = 0; index < Count; ++index) {
    input[index] = static_cast<float>(index) + 0.25F;
  }

  float *device_values = nullptr;
  expect(cudaMalloc(reinterpret_cast<void **>(&device_values), Bytes) ==
             cudaSuccess,
         "cudaMalloc allocates simulator memory");
  expect(cudaMemcpy(device_values, input.data(), Bytes,
                    cudaMemcpyHostToDevice) == cudaSuccess,
         "host-to-device copy succeeds");

  const dim3 block(16);
  const dim3 grid((Count + static_cast<int>(block.x) - 1) /
                  static_cast<int>(block.x));
  expect(xia::sim::detail::enqueue_kernel(
             "scale_kernel", grid, block, 0, nullptr,
             xia::sim::detail::bind_kernel(&scale_kernel, device_values, Count,
                                           2.0F)) == cudaSuccess,
         "valid kernel launch is queued");
  expect(cudaDeviceSynchronize() == cudaSuccess,
         "queued work runs at synchronization");
  expect(cudaMemcpy(output.data(), device_values, Bytes,
                    cudaMemcpyDeviceToHost) == cudaSuccess,
         "device-to-host copy succeeds");

  for (int index = 0; index < Count; ++index) {
    const float expected = input[index] * 2.0F;
    if (std::fabs(output[index] - expected) > 1.0e-6F) {
      expect(false, "grid scheduling exposes the expected CUDA indices");
      break;
    }
  }

  expect(xia::sim::detail::enqueue_kernel("invalid", dim3(0), dim3(1), 0,
                                          nullptr, [] {}) ==
             cudaErrorInvalidConfiguration,
         "zero-sized grids are rejected");
  expect(cudaGetLastError() == cudaErrorInvalidConfiguration,
         "launch configuration errors are reported through last-error state");
  expect(cudaGetLastError() == cudaSuccess,
         "cudaGetLastError clears the error");

  expect(cudaMemcpy(output.data(), device_values, Bytes,
                    cudaMemcpyHostToDevice) == cudaErrorInvalidMemcpyDirection,
         "copy direction is validated");
  (void)cudaGetLastError();

  const float tail_source[2] = {3.0F, 4.0F};
  float *const device_tail = device_values + Count - 1;
  expect(cudaMemcpy(device_tail, tail_source, sizeof(tail_source),
                    cudaMemcpyDefault) == cudaErrorInvalidValue,
         "cudaMemcpyDefault rejects a device range past its allocation");
  expect(cudaMemcpy(device_tail, tail_source, sizeof(tail_source),
                    cudaMemcpyHostToHost) == cudaErrorInvalidValue,
         "host-to-host copies cannot downgrade an out-of-bounds device range");
  expect(cudaMemset(device_tail, 0, sizeof(tail_source)) ==
             cudaErrorInvalidValue,
         "cudaMemset rejects a device range past its allocation");
  (void)cudaGetLastError();

  expect(xia::sim::detail::enqueue_kernel(
             "barrier_kernel", dim3(1), dim3(1), 0, nullptr,
             xia::sim::detail::bind_kernel(&barrier_kernel)) == cudaSuccess,
         "barrier failure is asynchronous");
  expect(cudaDeviceSynchronize() == cudaErrorLaunchFailure,
         "unsupported barriers fail instead of producing silent wrong data");
  (void)cudaGetLastError();

  expect(cudaFree(device_values) == cudaSuccess, "cudaFree releases memory");
  expect(cudaFree(device_values) == cudaErrorInvalidDevicePointer,
         "double free is diagnosed");
  (void)cudaGetLastError();

  test_in_flight_free_waits();

  expect(cudaDeviceReset() == cudaSuccess, "runtime reset succeeds");

  if (failures == 0) {
    std::puts("runtime tests passed");
  }
  return failures == 0 ? 0 : 1;
}
