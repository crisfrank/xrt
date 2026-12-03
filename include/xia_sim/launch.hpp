#ifndef XIA_SIM_LAUNCH_HPP
#define XIA_SIM_LAUNCH_HPP

#include <cstddef>
#include <functional>
#include <tuple>
#include <type_traits>
#include <utility>

namespace xia {
namespace sim {
namespace detail {

cudaError_t enqueue_kernel_erased(const char *kernel_name, dim3 grid,
                                  dim3 block, std::size_t shared_memory_bytes,
                                  cudaStream_t stream,
                                  std::function<void()> invocation);

[[noreturn]] void unsupported_barrier();

inline constexpr dim3 to_dim3(dim3 value) noexcept { return value; }

inline constexpr dim3 to_dim3(uint3 value) noexcept { return dim3{value}; }

template <typename Integer,
          typename = std::enable_if_t<std::is_integral_v<
              std::remove_reference_t<Integer>>>>
inline constexpr dim3 to_dim3(Integer value) noexcept {
  return dim3{static_cast<unsigned int>(value), 1, 1};
}

template <typename Kernel, typename... Arguments>
auto bind_kernel(Kernel &&kernel, Arguments &&...arguments) {
  using BoundKernel = std::decay_t<Kernel>;
  using BoundArguments = std::tuple<std::decay_t<Arguments>...>;

  static_assert(std::is_copy_constructible_v<BoundKernel>,
                "a simulated kernel must be copy constructible");
  static_assert((std::is_copy_constructible_v<std::decay_t<Arguments>> && ...),
                "simulated kernel arguments must be copy constructible");

  return [function = BoundKernel(std::forward<Kernel>(kernel)),
          values = BoundArguments(std::forward<Arguments>(arguments)...)]()
             mutable { std::apply(function, values); };
}

template <typename Grid, typename Block, typename Invocation>
cudaError_t enqueue_kernel(const char *kernel_name, Grid &&grid,
                           Block &&block, std::size_t shared_memory_bytes,
                           cudaStream_t stream, Invocation &&invocation) {
  return enqueue_kernel_erased(
      kernel_name, to_dim3(std::forward<Grid>(grid)),
      to_dim3(std::forward<Block>(block)), shared_memory_bytes, stream,
      std::function<void()>(std::forward<Invocation>(invocation)));
}

} // namespace detail
} // namespace sim
} // namespace xia

#endif
