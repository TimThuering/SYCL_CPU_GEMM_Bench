#pragma once
// Stage "regblock", variants t<MR>x<NR> and vec_j*: the S3 kernel with another tile size and / or an explicit
// vector type along j (kernels/regblock_tile_body.hpp). Same launch as the base kernel:
// range<2>{ceil(M/MR), ceil(N/NR)}.

#include <sycl/sycl.hpp>

#include <cstddef>

#include "bench/config.hpp"
#include "gemm_args.hpp"
#include "regblock_tile_body.hpp"

namespace kernels::regblock_tile {
    inline std::size_t workspace_bytes(const bench::Problem &) { return 0; }

    template <std::size_t MR, std::size_t NR, bool VEC>
    inline void run(sycl::queue &q, const GemmArgs &g) {
        const double *a = g.a;
        const double *b = g.b;
        double *c = g.c;
        const std::size_t m = g.m, n = g.n, k = g.k;
        const std::size_t lda = g.lda, ldb = g.ldb, ldc = g.ldc;

        const std::size_t blocks_m = (m + MR - 1) / MR;
        const std::size_t blocks_n = (n + NR - 1) / NR;
        q.parallel_for(sycl::range<2>{blocks_m, blocks_n}, [=](sycl::id<2> idx) {
            gemm::regblock_tile<MR, NR, VEC>(idx[0], idx[1], a, b, c, m, n, k, lda, ldb, ldc);
        });
    }
} // namespace kernels::regblock_tile
