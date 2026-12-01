#pragma once
// Stage "regblock" (OpenMP twin), variants t<MR>x<NR> and vec_j*: the S3 kernel with another tile size and / or an
// explicit vector type along j (kernels/regblock_tile_body.hpp). Same loop structure as the base kernel.

#include <cstddef>

#include "bench/config.hpp"
#include "gemm_args.hpp"
#include "regblock_tile_body.hpp"

namespace kernels::omp::regblock_tile {
    inline std::size_t workspace_bytes(const bench::Problem &) { return 0; }

    template <std::size_t MR, std::size_t NR, bool VEC>
    inline void run(const GemmArgs &g) {
        const double *a = g.a;
        const double *b = g.b;
        double *c = g.c;
        const std::size_t m = g.m, n = g.n, k = g.k;
        const std::size_t lda = g.lda, ldb = g.ldb, ldc = g.ldc;

        const std::size_t blocks_m = (m + MR - 1) / MR;
        const std::size_t blocks_n = (n + NR - 1) / NR;
#pragma omp parallel for collapse(2) schedule(static)
        for (std::size_t i = 0; i < blocks_m; ++i) {
            for (std::size_t j = 0; j < blocks_n; ++j) {
                gemm::regblock_tile<MR, NR, VEC>(i, j, a, b, c, m, n, k, lda, ldb, ldc);
            }
        }
    }
} // namespace kernels::omp::regblock_tile
