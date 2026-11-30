#pragma once
// Stage "naive", variant "explicit_wg" (OpenCL reference), host part: the naive kernel (naive.cl), launched
// with an explicit work-group size (kernels/work_group_size.hpp) instead of leaving it to the driver.

#include <algorithm>
#include <cstddef>

#include "backend_opencl/gemm_args.hpp"
#include "backend_opencl/program.hpp"
#include "bench/config.hpp"
#include "work_group_size.hpp"

namespace kernels::opencl::naive_explicit_wg {
    inline std::size_t workspace_bytes(const bench::Problem &) { return 0; }

    inline void run(bench::ClStageProgram &prog, const bench::ClGemmArgs &g) {
        const cl_kernel kernel = prog.kernel("gemm_naive");
        bench::set_args(kernel, g.a, g.b, g.c, g.m, g.n, g.k, g.lda, g.ldb, g.ldc);

        const std::size_t dev_max = bench::max_work_group_size(prog.runtime(), kernel);
        const std::size_t wg_j = gemm::largest_divisor_at_most(g.n, std::min(gemm::naive_wg_cap, dev_max));

        // SYCL nd_range<2>{{m, n}, {1, wg_j}} = OpenCL global {n, m}, local {wg_j, 1}
        bench::enqueue_2d(prog.runtime(), kernel, g.n, g.m, wg_j, 1);
    }
} // namespace kernels::opencl::naive_explicit_wg
