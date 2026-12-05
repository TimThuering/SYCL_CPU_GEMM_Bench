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

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>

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
} // namespace kernels::regblock_tile
