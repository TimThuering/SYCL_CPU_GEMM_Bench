#pragma once
// Stage "interchange", variant "explicit_wg": the interchange kernel body, launched as nd_range with an
// explicit work-group size (kernels/work_group_size.hpp) instead of a plain range.
// Gives every implementation enough work-groups for all threads (PoCL's own choice for a range of
// 1000 / 1024 rows is a single work-group, i.e. one thread) and removes AdaptiveCpp's bounds check.

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>

#include "bench/config.hpp"
#include "gemm_args.hpp"
#include "work_group_size.hpp"

namespace kernels::interchange_explicit_wg {
    inline std::size_t workspace_bytes(const bench::Problem &) { return 0; }

    inline void run(sycl::queue &q, const GemmArgs &g) {
        const double *a = g.a;
        const double *b = g.b;
        double *c = g.c;
        const std::size_t m = g.m, n = g.n, k = g.k;
        const std::size_t lda = g.lda, ldb = g.ldb, ldc = g.ldc;

        const std::size_t dev_max = q.get_device().get_info<sycl::info::device::max_work_group_size>();
        const std::size_t wg = gemm::largest_divisor_at_most(m, std::min(gemm::interchange_wg_cap, dev_max));

        q.parallel_for(sycl::nd_range<1>{{m}, {wg}}, [=](sycl::nd_item<1> it) {
            const std::size_t i = it.get_global_id(0);

            for (std::size_t j = 0; j < n; j++) {
                c[i * ldc + j] = 0.0;
            }

            for (std::size_t kk = 0; kk < k; kk++) {
                const double a_ik = a[i * lda + kk];
                for (std::size_t j = 0; j < n; j++) {
                    c[i * ldc + j] +=  a_ik * b[kk * ldb + j];
                }
            }
        });
    }
} // namespace kernels::interchange_explicit_wg
