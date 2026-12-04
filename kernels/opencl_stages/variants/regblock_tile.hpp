#pragma once
// Stage "regblock" (OpenCL reference), variants t<MR>x<NR>, vec_j*, unroll_*, rows_*, host part: kernels in
// regblock_tile.cl, built with -DRB_MR=MR -DRB_NR=NR -DRB_VEC=0/1 [-DRB_UNROLL=1] (the ClStage's options).
// run(): same launch as the base kernel (one tile per work-item); run_rows(): one block row per work-item, global
// range {blocks_m} with work-group size 1; run_cols(): one tile per work-item, work-groups of one whole tile column
// (local {1, blocks_m}, capped at the kernel's maximum work-group size).

#include <algorithm>
#include <cstddef>

#include "backend_opencl/gemm_args.hpp"
#include "backend_opencl/program.hpp"
#include "bench/config.hpp"
#include "work_group_size.hpp"

namespace kernels::opencl::regblock_tile {
    inline std::size_t workspace_bytes(const bench::Problem &) { return 0; }

    template <std::size_t MR, std::size_t NR>
    inline void run(bench::ClStageProgram &prog, const bench::ClGemmArgs &g) {
        const cl_kernel kernel = prog.kernel("gemm_regblock_tile");
        bench::set_args(kernel, g.a, g.b, g.c, g.m, g.n, g.k, g.lda, g.ldb, g.ldc);

        const std::size_t blocks_m = (g.m + MR - 1) / MR;
        const std::size_t blocks_n = (g.n + NR - 1) / NR;
        bench::enqueue_2d(prog.runtime(), kernel, blocks_n, blocks_m);
    }

    template <std::size_t MR, std::size_t NR>
    inline void run_rows(bench::ClStageProgram &prog, const bench::ClGemmArgs &g) {
        const cl_kernel kernel = prog.kernel("gemm_regblock_rows");
        bench::set_args(kernel, g.a, g.b, g.c, g.m, g.n, g.k, g.lda, g.ldb, g.ldc);

        const std::size_t blocks_m = (g.m + MR - 1) / MR;
        // SYCL nd_range<1>{{blocks_m}, {1}} = OpenCL global {blocks_m}, local {1}
        bench::enqueue_1d(prog.runtime(), kernel, blocks_m, 1);
    }

    template <std::size_t MR, std::size_t NR>
    inline void run_cols(bench::ClStageProgram &prog, const bench::ClGemmArgs &g) {
        const cl_kernel kernel = prog.kernel("gemm_regblock_tile");
        bench::set_args(kernel, g.a, g.b, g.c, g.m, g.n, g.k, g.lda, g.ldb, g.ldc);

        const std::size_t blocks_m = (g.m + MR - 1) / MR;
        const std::size_t blocks_n = (g.n + NR - 1) / NR;
        const std::size_t dev_max = bench::max_work_group_size(prog.runtime(), kernel);
        const std::size_t wg_i = gemm::largest_divisor_at_most(blocks_m, dev_max);  // whole column if allowed
        // SYCL nd_range<2>{{blocks_m, blocks_n}, {wg_i, 1}} = OpenCL global {blocks_n, blocks_m}, local {1, wg_i}
        bench::enqueue_2d(prog.runtime(), kernel, blocks_n, blocks_m, 1, wg_i);
    }
} // namespace kernels::opencl::regblock_tile
