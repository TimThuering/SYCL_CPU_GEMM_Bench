#pragma once
// Stage "regblock", variants t<MR>x<NR>, vec_j*, unroll_*: the S3 kernel with another tile size, an explicit vector
// type along j and / or #pragma unroll (kernels/regblock_tile_body.hpp). run(): same launch as the base kernel,
// range<2>{ceil(M/MR), ceil(N/NR)}, one tile per work-item.
// rows_*: run_rows(): one work-item computes a whole block row of tiles (all j, in order), nd_range<1> over the
// ceil(M/MR) block rows with work-group size 1, so every implementation hands out whole rows and all threads walk
// the B column strips j = 0, 1, ... in the same order.
// cols_*: run_cols(): one tile per work-item as run(), but nd_range<2> with work-groups of one whole tile column
// ({blocks_m, 1}; capped at the device's maximum work-group size): every implementation executes the tiles of a
// column one after another on one thread (PoCL's own choice for the OpenCL launch at N=1000), so the B strip of the
// column is reused from cache. novk_*: k loop not vectorized (NOVK).
// fc_*: fast floating-point contraction in the tile (FC, as AdaptiveCpp's default -ffp-contract=fast). nobr_*: tile
// without the b_r array (NOBR).
// cols_vecn_j / cols_vec4n_j: run_cols_vecn<W>(): the 4 x 8 tile with the accumulators as named sycl::vec variables
// (W = 8: one vec<double, 8> per tile row; W = 4: two vec<double, 4> per row), the column work-groups of run_cols();
// border tiles: scalar code. Counterpart of the OpenCL kernel with RB_VECN (named vector variables instead of an array).
// cols_marray4n_j: run_cols_vecn<4, true>(): cols_vec4n_j with sycl::marray<double, 4> instead of sycl::vec<double, 4>.
// vec4n_j / vec4n_ext_j: run_vecn<4>() / run_vec4n_ext(): the tiles of cols_vec4n_j / cols_vec4n_ext_j with the launch of
// run(), range<2> without a work-group size (each implementation's own distribution of the tiles).

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <type_traits>

#include "bench/config.hpp"
#include "gemm_args.hpp"
#include "regblock_tile_body.hpp"
#include "work_group_size.hpp"

namespace kernels::regblock_tile {
    inline std::size_t workspace_bytes(const bench::Problem &) { return 0; }

    template <std::size_t MR, std::size_t NR, bool VEC, bool UNROLL = false, bool NOVK = false>
    inline void run(sycl::queue &q, const GemmArgs &g) {
        const double *a = g.a;
        const double *b = g.b;
        double *c = g.c;
        const std::size_t m = g.m, n = g.n, k = g.k;
        const std::size_t lda = g.lda, ldb = g.ldb, ldc = g.ldc;

        const std::size_t blocks_m = (m + MR - 1) / MR;
        const std::size_t blocks_n = (n + NR - 1) / NR;
        q.parallel_for(sycl::range<2>{blocks_m, blocks_n}, [=](sycl::id<2> idx) {
            gemm::regblock_tile<MR, NR, VEC, UNROLL, NOVK>(idx[0], idx[1], a, b, c, m, n, k, lda, ldb, ldc);
        });
    }

    template <std::size_t MR, std::size_t NR, bool VEC>
    inline void run_rows(sycl::queue &q, const GemmArgs &g) {
        const double *a = g.a;
        const double *b = g.b;
        double *c = g.c;
        const std::size_t m = g.m, n = g.n, k = g.k;
        const std::size_t lda = g.lda, ldb = g.ldb, ldc = g.ldc;

        const std::size_t blocks_m = (m + MR - 1) / MR;
        const std::size_t blocks_n = (n + NR - 1) / NR;
        q.parallel_for(sycl::nd_range<1>{{blocks_m}, {1}}, [=](sycl::nd_item<1> it) {
            const std::size_t i = it.get_global_id(0);
            for (std::size_t j = 0; j < blocks_n; ++j) {
                gemm::regblock_tile<MR, NR, VEC>(i, j, a, b, c, m, n, k, lda, ldb, ldc);
            }
        });
    }

    template <std::size_t MR, std::size_t NR, bool VEC, bool UNROLL = false, bool NOVK = false, bool FC = false,
              bool NOBR = false>
    inline void run_cols(sycl::queue &q, const GemmArgs &g) {
        const double *a = g.a;
        const double *b = g.b;
        double *c = g.c;
        const std::size_t m = g.m, n = g.n, k = g.k;
        const std::size_t lda = g.lda, ldb = g.ldb, ldc = g.ldc;

        const std::size_t blocks_m = (m + MR - 1) / MR;
        const std::size_t blocks_n = (n + NR - 1) / NR;
        const std::size_t dev_max = q.get_device().get_info<sycl::info::device::max_work_group_size>();
        const std::size_t wg_i = gemm::largest_divisor_at_most(blocks_m, dev_max);  // whole column if allowed
        q.parallel_for(sycl::nd_range<2>{{blocks_m, blocks_n}, {wg_i, 1}}, [=](sycl::nd_item<2> it) {
            gemm::regblock_tile<MR, NR, VEC, UNROLL, NOVK, FC, NOBR>(it.get_global_id(0), it.get_global_id(1), a, b, c, m,
                                                                 n, k, lda, ldb, ldc);
        });
    }

    // Full 4 x 8 tile (i, j) with named sycl::vec accumulators (MARRAY: sycl::marray, width 4 only); border tiles: the
    // scalar tile code
    template <int W, bool MARRAY = false>
    inline void tile_vecn(std::size_t i, std::size_t j, const double *a, const double *b, double *c, std::size_t m,
                          std::size_t n, std::size_t k, std::size_t lda, std::size_t ldb, std::size_t ldc) {
        static_assert(W == 8 || W == 4, "W = 8 or 4");
        static_assert(!MARRAY || W == 4, "marray only with W = 4");
        const std::size_t i0 = i * 4, j0 = j * 8;
        if (i0 + 4 > m || j0 + 8 > n) {
            gemm::regblock_tile<4, 8, false>(i, j, a, b, c, m, n, k, lda, ldb, ldc);
            return;
        }
        const double *a0 = a + (i0 + 0) * lda, *a1 = a + (i0 + 1) * lda, *a2 = a + (i0 + 2) * lda,
                     *a3 = a + (i0 + 3) * lda;
        if constexpr (W == 8) {
            using V = sycl::vec<double, 8>;
            V c0(0.0), c1(0.0), c2(0.0), c3(0.0);
            for (std::size_t kk = 0; kk < k; ++kk) {
                const double *br = b + kk * ldb + j0;
                const V b_v(br[0], br[1], br[2], br[3], br[4], br[5], br[6], br[7]);  // 8 contiguous doubles of B
                c0 = c0 + b_v * a0[kk];
                c1 = c1 + b_v * a1[kk];
                c2 = c2 + b_v * a2[kk];
                c3 = c3 + b_v * a3[kk];
            }
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                c[(i0 + 0) * ldc + j0 + jj] = c0[jj];
                c[(i0 + 1) * ldc + j0 + jj] = c1[jj];
                c[(i0 + 2) * ldc + j0 + jj] = c2[jj];
                c[(i0 + 3) * ldc + j0 + jj] = c3[jj];
            }
        } else {
            using V = std::conditional_t<MARRAY, sycl::marray<double, 4>, sycl::vec<double, 4>>;
            V c00(0.0), c01(0.0), c10(0.0), c11(0.0), c20(0.0), c21(0.0), c30(0.0), c31(0.0);
            for (std::size_t kk = 0; kk < k; ++kk) {
                const double *br = b + kk * ldb + j0;
                const V b0(br[0], br[1], br[2], br[3]);  // columns 0-3 of the B row segment
                const V b1(br[4], br[5], br[6], br[7]);  // columns 4-7
                c00 = c00 + b0 * a0[kk];
                c01 = c01 + b1 * a0[kk];
                c10 = c10 + b0 * a1[kk];
                c11 = c11 + b1 * a1[kk];
                c20 = c20 + b0 * a2[kk];
                c21 = c21 + b1 * a2[kk];
                c30 = c30 + b0 * a3[kk];
                c31 = c31 + b1 * a3[kk];
            }
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                c[(i0 + 0) * ldc + j0 + jj] = c00[jj];
                c[(i0 + 0) * ldc + j0 + 4 + jj] = c01[jj];
                c[(i0 + 1) * ldc + j0 + jj] = c10[jj];
                c[(i0 + 1) * ldc + j0 + 4 + jj] = c11[jj];
                c[(i0 + 2) * ldc + j0 + jj] = c20[jj];
                c[(i0 + 2) * ldc + j0 + 4 + jj] = c21[jj];
                c[(i0 + 3) * ldc + j0 + jj] = c30[jj];
                c[(i0 + 3) * ldc + j0 + 4 + jj] = c31[jj];
            }
        }
    }

    template <int W, bool MARRAY = false>
    inline void run_cols_vecn(sycl::queue &q, const GemmArgs &g) {
        const double *a = g.a;
        const double *b = g.b;
        double *c = g.c;
        const std::size_t m = g.m, n = g.n, k = g.k;
        const std::size_t lda = g.lda, ldb = g.ldb, ldc = g.ldc;

        const std::size_t blocks_m = (m + 3) / 4;
        const std::size_t blocks_n = (n + 7) / 8;
        const std::size_t dev_max = q.get_device().get_info<sycl::info::device::max_work_group_size>();
        const std::size_t wg_i = gemm::largest_divisor_at_most(blocks_m, dev_max);  // whole column if allowed
        q.parallel_for(sycl::nd_range<2>{{blocks_m, blocks_n}, {wg_i, 1}}, [=](sycl::nd_item<2> it) {
            tile_vecn<W, MARRAY>(it.get_global_id(0), it.get_global_id(1), a, b, c, m, n, k, lda, ldb, ldc);
        });
    }

    template <int W>
    inline void run_vecn(sycl::queue &q, const GemmArgs &g) {
        const double *a = g.a;
        const double *b = g.b;
        double *c = g.c;
        const std::size_t m = g.m, n = g.n, k = g.k;
        const std::size_t lda = g.lda, ldb = g.ldb, ldc = g.ldc;

        const std::size_t blocks_m = (m + 3) / 4;
        const std::size_t blocks_n = (n + 7) / 8;
        q.parallel_for(sycl::range<2>{blocks_m, blocks_n}, [=](sycl::id<2> idx) {
            tile_vecn<W>(idx[0], idx[1], a, b, c, m, n, k, lda, ldb, ldc);
        });
    }

    // vec4n_ext_j (AdaptiveCpp only): run_vecn<4> with the compiler's vector extension instead of sycl::vec
    inline void run_vec4n_ext(sycl::queue &q, const GemmArgs &g) {
        const double *a = g.a;
        const double *b = g.b;
        double *c = g.c;
        const std::size_t m = g.m, n = g.n, k = g.k;
        const std::size_t lda = g.lda, ldb = g.ldb, ldc = g.ldc;

        const std::size_t blocks_m = (m + 3) / 4;
        const std::size_t blocks_n = (n + 7) / 8;
        q.parallel_for(sycl::range<2>{blocks_m, blocks_n}, [=](sycl::id<2> idx) {
            gemm::regblock_tile_vec4n_ext(idx[0], idx[1], a, b, c, m, n, k, lda, ldb, ldc);
        });
    }

    // cols_vec4n_ext_j (AdaptiveCpp only): run_cols_vecn<4> with the compiler's vector extension instead of sycl::vec
    inline void run_cols_vec4n_ext(sycl::queue &q, const GemmArgs &g) {
        const double *a = g.a;
        const double *b = g.b;
        double *c = g.c;
        const std::size_t m = g.m, n = g.n, k = g.k;
        const std::size_t lda = g.lda, ldb = g.ldb, ldc = g.ldc;

        const std::size_t blocks_m = (m + 3) / 4;
        const std::size_t blocks_n = (n + 7) / 8;
        const std::size_t dev_max = q.get_device().get_info<sycl::info::device::max_work_group_size>();
        const std::size_t wg_i = gemm::largest_divisor_at_most(blocks_m, dev_max);  // whole column if allowed
        q.parallel_for(sycl::nd_range<2>{{blocks_m, blocks_n}, {wg_i, 1}}, [=](sycl::nd_item<2> it) {
            gemm::regblock_tile_vec4n_ext(it.get_global_id(0), it.get_global_id(1), a, b, c, m, n, k, lda, ldb, ldc);
        });
    }
} // namespace kernels::regblock_tile
