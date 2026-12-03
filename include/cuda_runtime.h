#ifndef XIA_SIM_CUDA_RUNTIME_H
#define XIA_SIM_CUDA_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#include <xia_sim/runtime.h>

/*
 * CUDA source compatibility for the XIA software simulator.
 *
 * xiasimcc compiles the transformed source as ordinary C++, so CUDA
 * declaration attributes become compatibility macros. The simulator keeps
 * the CUDA spelling at the application boundary while owning the runtime
 * implementation.
 */
#if defined(__CUDA__) || defined(__CUDACC__)
#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __managed__ __attribute__((managed))
#define __device_builtin__ __attribute__((device_builtin))
#define __cudart_builtin__ __attribute__((cudart_builtin))
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#define __align__(n) __attribute__((aligned(n)))
#define __forceinline__ inline __attribute__((always_inline))
#else
#define __host__
#define __device__
#define __global__
#define __shared__
#define __constant__
#define __managed__
#define __device_builtin__
#define __cudart_builtin__
#define __launch_bounds__(...)
#define __align__(n) alignas(n)
#if defined(__clang__) || defined(__GNUC__)
#define __forceinline__ inline __attribute__((always_inline))
#else
#define __forceinline__ inline
#endif
#endif

#ifdef __cplusplus

struct uint3 {
  unsigned int x;
  unsigned int y;
  unsigned int z;

  constexpr uint3(unsigned int vx = 0, unsigned int vy = 0,
                  unsigned int vz = 0) noexcept
      : x(vx), y(vy), z(vz) {}
};

struct dim3 {
  unsigned int x;
  unsigned int y;
  unsigned int z;

  constexpr dim3(unsigned int vx = 1, unsigned int vy = 1,
                 unsigned int vz = 1) noexcept
      : x(vx), y(vy), z(vz) {}

  constexpr dim3(uint3 value) noexcept : x(value.x), y(value.y), z(value.z) {}

  constexpr operator uint3() const noexcept { return uint3{x, y, z}; }
};

/*
 * These variables are rebound for every simulated work item. Sequential,
 * deterministic execution is the reference scheduling policy in v0.1.
 */
#if defined(__CUDA__) || defined(__CUDACC__)
extern const __device_builtin__ uint3 threadIdx;
extern const __device_builtin__ uint3 blockIdx;
extern const __device_builtin__ dim3 blockDim;
extern const __device_builtin__ dim3 gridDim;
#else
extern thread_local uint3 threadIdx;
extern thread_local uint3 blockIdx;
extern thread_local dim3 blockDim;
extern thread_local dim3 gridDim;
#endif

#endif

typedef enum cudaError {
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
  cudaErrorMemoryAllocation = 2,
  cudaErrorInitializationError = 3,
  cudaErrorInvalidConfiguration = 9,
  cudaErrorInvalidDevicePointer = 17,
  cudaErrorInvalidMemcpyDirection = 21,
  cudaErrorNotReady = 34,
  cudaErrorLaunchFailure = 719,
  cudaErrorNotSupported = 801,
  cudaErrorUnknown = 999
} cudaError_t;

typedef enum cudaMemcpyKind {
  cudaMemcpyHostToHost = 0,
  cudaMemcpyHostToDevice = 1,
  cudaMemcpyDeviceToHost = 2,
  cudaMemcpyDeviceToDevice = 3,
  cudaMemcpyDefault = 4
} cudaMemcpyKind;

typedef void *cudaStream_t;

#ifdef __cplusplus
extern "C" {
#endif

cudaError_t cudaMalloc(void **device_pointer, size_t size);
cudaError_t cudaFree(void *device_pointer);
cudaError_t cudaMemcpy(void *destination, const void *source, size_t size,
                       enum cudaMemcpyKind kind);
cudaError_t cudaMemset(void *device_pointer, int value, size_t size);

cudaError_t cudaDeviceSynchronize(void);
cudaError_t cudaDeviceReset(void);
cudaError_t cudaGetDeviceCount(int *count);
cudaError_t cudaGetDevice(int *device);
cudaError_t cudaSetDevice(int device);

cudaError_t cudaGetLastError(void);
cudaError_t cudaPeekAtLastError(void);
const char *cudaGetErrorName(cudaError_t error);
const char *cudaGetErrorString(cudaError_t error);

#ifdef __cplusplus
}

#include <xia_sim/cuda_abi.h>

#if !defined(__CUDA__) && !defined(__CUDACC__)
#include "xia_sim/launch.hpp"

/*
 * A barrier cannot be modeled correctly by the v0.1 run-to-completion thread
 * scheduler. Fail the launch instead of silently returning incorrect data.
 */
#define __syncthreads() ::xia::sim::detail::unsupported_barrier()
#endif

#endif

#endif
