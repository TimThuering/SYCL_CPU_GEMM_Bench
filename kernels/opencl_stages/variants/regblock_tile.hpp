#pragma once
// Stage "regblock" (OpenCL reference), variants t<MR>x<NR>, vec_j*, unroll_*, rows_*, host part: kernels in
// regblock_tile.cl, built with -DRB_MR=MR -DRB_NR=NR -DRB_VEC=0/1 [-DRB_UNROLL=1] (the ClStage's options).
// run(): same launch as the base kernel (one tile per work-item); run_rows(): one block row per work-item, global
// range {blocks_m} with work-group size 1.

#include <cstddef>

#include "backend_opencl/gemm_args.hpp"
#include "backend_opencl/program.hpp"
#include "bench/config.hpp"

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
} // namespace kernels::opencl::regblock_tile
