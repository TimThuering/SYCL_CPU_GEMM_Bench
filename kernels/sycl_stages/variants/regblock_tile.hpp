#pragma once
// Stage "regblock", variants t<MR>x<NR>, vec_j*, unroll_*: the S3 kernel with another tile size, an explicit vector
// type along j and / or #pragma unroll (kernels/regblock_tile_body.hpp). run(): same launch as the base kernel,
// range<2>{ceil(M/MR), ceil(N/NR)}, one tile per work-item.
// rows_*: run_rows(): one work-item computes a whole block row of tiles (all j, in order), nd_range<1> over the
// ceil(M/MR) block rows with work-group size 1, so every implementation hands out whole rows and all threads walk
// the B column strips j = 0, 1, ... in the same order.

#include <sycl/sycl.hpp>

#include <cstddef>

#include "bench/config.hpp"
#include "gemm_args.hpp"
#include "regblock_tile_body.hpp"

namespace kernels::regblock_tile {
    inline std::size_t workspace_bytes(const bench::Problem &) { return 0; }

    template <std::size_t MR, std::size_t NR, bool VEC, bool UNROLL = false>
    inline void run(sycl::queue &q, const GemmArgs &g) {
        const double *a = g.a;
        const double *b = g.b;
        double *c = g.c;
        const std::size_t m = g.m, n = g.n, k = g.k;
        const std::size_t lda = g.lda, ldb = g.ldb, ldc = g.ldc;

        const std::size_t blocks_m = (m + MR - 1) / MR;
        const std::size_t blocks_n = (n + NR - 1) / NR;
        q.parallel_for(sycl::range<2>{blocks_m, blocks_n}, [=](sycl::id<2> idx) {
            gemm::regblock_tile<MR, NR, VEC, UNROLL>(idx[0], idx[1], a, b, c, m, n, k, lda, ldb, ldc);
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
} // namespace kernels::regblock_tile
