#pragma once
// Stage "naive", variant "explicit_wg": the naive kernel body, launched as nd_range with an explicit
// work-group size (kernels/work_group_size.hpp) instead of a plain range.
// Implementations then need no bounds check for partial work-groups (AdaptiveCpp's range launch compiles
// one into the kernel, which keeps PoCL from moving the work-item loop into the k loop).

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>

#include "bench/config.hpp"
#include "gemm_args.hpp"
#include "work_group_size.hpp"

namespace kernels::naive_explicit_wg {
    inline std::size_t workspace_bytes(const bench::Problem &) { return 0; }

    inline void run(sycl::queue &q, const GemmArgs &g) {
        const double *a = g.a;
        const double *b = g.b;
        double *c = g.c;
        const std::size_t m = g.m, n = g.n, k = g.k;
        const std::size_t lda = g.lda, ldb = g.ldb, ldc = g.ldc;

        const std::size_t dev_max = q.get_device().get_info<sycl::info::device::max_work_group_size>();
        const std::size_t wg_j = gemm::largest_divisor_at_most(n, std::min(gemm::naive_wg_cap, dev_max));

        // Same index mapping as the base kernel: idx[0] = i, idx[1] = j (fastest)
        q.parallel_for(sycl::nd_range<2>{{m, n}, {1, wg_j}}, [=](sycl::nd_item<2> it) {
            const std::size_t i = it.get_global_id(0);
            const std::size_t j = it.get_global_id(1);

            double sum = 0.0;
            for (std::size_t kk = 0; kk < k; ++kk) {
                sum += a[i * lda + kk] * b[kk * ldb + j];
            }
            c[i * ldc + j] = sum;
        });
    }
} // namespace kernels::naive_explicit_wg
