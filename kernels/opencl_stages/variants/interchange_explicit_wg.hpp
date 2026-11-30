#pragma once
// Stage "interchange", variant "explicit_wg" (OpenCL reference), host part: the interchange kernel
// (interchange.cl), launched with an explicit work-group size (kernels/work_group_size.hpp) instead of
// leaving it to the driver.

#include <algorithm>
#include <cstddef>

#include "backend_opencl/gemm_args.hpp"
#include "backend_opencl/program.hpp"
#include "bench/config.hpp"
#include "work_group_size.hpp"

namespace kernels::opencl::interchange_explicit_wg {
    inline std::size_t workspace_bytes(const bench::Problem &) { return 0; }

    inline void run(bench::ClStageProgram &prog, const bench::ClGemmArgs &g) {
        const cl_kernel kernel = prog.kernel("gemm_interchange");
        bench::set_args(kernel, g.a, g.b, g.c, g.m, g.n, g.k, g.lda, g.ldb, g.ldc);

        const std::size_t dev_max = bench::max_work_group_size(prog.runtime(), kernel);
        const std::size_t wg = gemm::largest_divisor_at_most(g.m, std::min(gemm::interchange_wg_cap, dev_max));

        // SYCL nd_range<1>{{m}, {wg}} = OpenCL global {m}, local {wg}
        bench::enqueue_1d(prog.runtime(), kernel, g.m, wg);
    }
} // namespace kernels::opencl::interchange_explicit_wg
