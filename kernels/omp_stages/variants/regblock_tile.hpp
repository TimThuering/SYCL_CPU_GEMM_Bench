#pragma once
// Stage "regblock" (OpenMP twin), variants t<MR>x<NR>, vec_j*, unroll_*: the S3 kernel with another tile size, an
// explicit vector type along j and / or #pragma unroll (kernels/regblock_tile_body.hpp). run(): same loop structure
// as the base kernel (collapse(2) over the tiles).
// rows_*: run_rows(): one loop iteration = one whole block row of tiles (j inner, in order), static schedule over the
// block rows (counterpart of the SYCL nd_range over block rows).
// cols_*: run_cols(): one block column of tiles per loop iteration (i inner, in order), static schedule over the block
// columns (counterpart of the SYCL work-groups of one tile column). novk_*: k loop not vectorized (NOVK).
// fc_*: fast floating-point contraction in the tile (FC, as AdaptiveCpp's default -ffp-contract=fast). nobr_*: tile
// without the b_r array (NOBR).
// vec4n_ext_j: run_vec4n_ext(): the tile of cols_vec4n_ext_j with the loop structure of run() (collapse(2) over the tiles).

#include <cstddef>

#include "bench/config.hpp"
#include "gemm_args.hpp"
#include "regblock_tile_body.hpp"

namespace kernels::omp::regblock_tile {
    inline std::size_t workspace_bytes(const bench::Problem &) { return 0; }

    template <std::size_t MR, std::size_t NR, bool VEC, bool UNROLL = false, bool NOVK = false>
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
                gemm::regblock_tile<MR, NR, VEC, UNROLL, NOVK>(i, j, a, b, c, m, n, k, lda, ldb, ldc);
            }
        }
    }

    template <std::size_t MR, std::size_t NR, bool VEC>
    inline void run_rows(const GemmArgs &g) {
        const double *a = g.a;
        const double *b = g.b;
        double *c = g.c;
        const std::size_t m = g.m, n = g.n, k = g.k;
        const std::size_t lda = g.lda, ldb = g.ldb, ldc = g.ldc;

        const std::size_t blocks_m = (m + MR - 1) / MR;
        const std::size_t blocks_n = (n + NR - 1) / NR;
#pragma omp parallel for schedule(static)
        for (std::size_t i = 0; i < blocks_m; ++i) {
            for (std::size_t j = 0; j < blocks_n; ++j) {
                gemm::regblock_tile<MR, NR, VEC>(i, j, a, b, c, m, n, k, lda, ldb, ldc);
            }
        }
    }

    template <std::size_t MR, std::size_t NR, bool VEC, bool UNROLL = false, bool NOVK = false, bool FC = false,
              bool NOBR = false>
    inline void run_cols(const GemmArgs &g) {
        const double *a = g.a;
        const double *b = g.b;
        double *c = g.c;
        const std::size_t m = g.m, n = g.n, k = g.k;
        const std::size_t lda = g.lda, ldb = g.ldb, ldc = g.ldc;

        const std::size_t blocks_m = (m + MR - 1) / MR;
        const std::size_t blocks_n = (n + NR - 1) / NR;
#pragma omp parallel for schedule(static)
        for (std::size_t j = 0; j < blocks_n; ++j) {
            for (std::size_t i = 0; i < blocks_m; ++i) {
                gemm::regblock_tile<MR, NR, VEC, UNROLL, NOVK, FC, NOBR>(i, j, a, b, c, m, n, k, lda, ldb, ldc);
            }
        }
    }

    // vec4n_ext_j: tile loop as run() with the 4 x 8 tile in the compiler's vector extension (workaround)
    inline void run_vec4n_ext(const GemmArgs &g) {
        const double *a = g.a;
        const double *b = g.b;
        double *c = g.c;
        const std::size_t m = g.m, n = g.n, k = g.k;
        const std::size_t lda = g.lda, ldb = g.ldb, ldc = g.ldc;
        const std::size_t blocks_m = (m + 3) / 4;
        const std::size_t blocks_n = (n + 7) / 8;
#pragma omp parallel for collapse(2) schedule(static)
        for (std::size_t i = 0; i < blocks_m; ++i) {
            for (std::size_t j = 0; j < blocks_n; ++j) {
                gemm::regblock_tile_vec4n_ext(i, j, a, b, c, m, n, k, lda, ldb, ldc);
            }
        }
    }

    // cols_vec4n_ext_j: column loop as run_cols() with the 4 x 8 tile in the compiler's vector extension (workaround)
    inline void run_cols_vec4n_ext(const GemmArgs &g) {
        const double *a = g.a;
        const double *b = g.b;
        double *c = g.c;
        const std::size_t m = g.m, n = g.n, k = g.k;
        const std::size_t lda = g.lda, ldb = g.ldb, ldc = g.ldc;
        const std::size_t blocks_m = (m + 3) / 4;
        const std::size_t blocks_n = (n + 7) / 8;
#pragma omp parallel for schedule(static)
        for (std::size_t j = 0; j < blocks_n; ++j) {
            for (std::size_t i = 0; i < blocks_m; ++i) {
                gemm::regblock_tile_vec4n_ext(i, j, a, b, c, m, n, k, lda, ldb, ldc);
            }
        }
    }
} // namespace kernels::omp::regblock_tile
