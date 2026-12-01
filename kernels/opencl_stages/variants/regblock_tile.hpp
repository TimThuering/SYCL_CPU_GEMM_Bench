#pragma once
// Stage "regblock" (OpenCL reference), variants t<MR>x<NR> and vec_j*, host part: kernel in regblock_tile.cl, built
// with -DRB_MR=MR -DRB_NR=NR -DRB_VEC=0/1 (the ClStage's options). Same launch as the base kernel.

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
} // namespace kernels::opencl::regblock_tile
