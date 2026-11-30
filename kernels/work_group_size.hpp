#pragma once
// Work-group sizes of the "explicit_wg" variants (same rule in every backend that registers them).
//
// The base kernels launch over a plain range and leave the work-group size to the implementation.
// The explicit_wg variants pass a work-group size that divides the range exactly (no partial groups):
//   naive        2D, work-group = 1 x wg_j: (a piece of) one C row, wg_j = largest divisor of N <= 1024
//                (N = 1000 -> 1000, N = 1024 -> 1024: one full row per group, M groups)
//   interchange  1D, wg = largest divisor of M <= 8
//                (M = 1000 -> 8: 125 groups, M = 1024 -> 8: 128 groups; >= 2 groups per thread at 64 threads)
// The cap is lowered to the device's maximum work-group size if that is smaller.

#include <cstddef>

namespace gemm {

inline constexpr std::size_t naive_wg_cap = 1024;
inline constexpr std::size_t interchange_wg_cap = 8;

// Largest divisor of n that is <= cap (1 if n or cap is 0)
inline std::size_t largest_divisor_at_most(std::size_t n, std::size_t cap) {
  if (n == 0 || cap == 0) return 1;
  for (std::size_t d = cap < n ? cap : n; d > 1; --d)
    if (n % d == 0) return d;
  return 1;
}

} // namespace gemm
