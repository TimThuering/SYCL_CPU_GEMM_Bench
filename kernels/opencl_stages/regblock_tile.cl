// Stage "regblock" (OpenCL reference), variants t<MR>x<NR>, vec_j*, unroll_*, rows_*: the base kernel (regblock.cl)
// with RB_MR, RB_NR instead of MR, NR, an optional vector path along j (RB_VEC = 1) and optional #pragma unroll on
// the row / column loops of full tiles (RB_UNROLL = 1), as kernels/regblock_tile_body.hpp. The tile code is the
// function rb_tile(); gemm_regblock_tile computes one tile per work-item (global range {blocks_n, blocks_m}),
// gemm_regblock_rows one whole block row per work-item (global range {blocks_m}, j inner, in order).
// RB_NOVK = 1 adds #pragma clang loop vectorize(disable) on the k loop of full scalar tiles (NOVK in the C++ body).
// RB_FC = 1 adds #pragma clang fp contract(fast) to the full scalar tile (FC in the C++ body; PoCL accepts only -cl-*
// build options, and none of them changes the contraction).
// RB_NOBR = 1 (with RB_NOVK, optionally RB_FC): the full scalar tile without the b_r array, B loaded directly (NOBR in
// the C++ body).
// RB_MR, RB_NR, RB_VEC, RB_UNROLL, RB_NOVK, RB_FC, RB_NOBR (0 / 1): passed as -D options per variant when the program
// is built.
// RB_VEC needs RB_NR in {2, 4, 8, 16} (OpenCL vector types).
// RB_VECN = 8 / 4 (only RB_MR = 4, RB_NR = 8): full tiles with the accumulators as named vector variables instead of an
// array (8: one double8 per tile row; 4: two double4 per row), same arithmetic as RB_VEC; border tiles: scalar code.

#pragma OPENCL EXTENSION cl_khr_fp64 : enable

#define RB_CAT2(a, b) a##b
#define RB_CAT(a, b) RB_CAT2(a, b)

#ifndef RB_UNROLL
#define RB_UNROLL 0
#endif
#if RB_UNROLL
#define RB_PRAGMA_UNROLL _Pragma("unroll")
#else
#define RB_PRAGMA_UNROLL
#endif

#ifndef RB_NOVK
#define RB_NOVK 0
#endif
#if RB_NOVK
#define RB_PRAGMA_NOVK _Pragma("clang loop vectorize(disable)")
#else
#define RB_PRAGMA_NOVK
#endif

#ifndef RB_FC
#define RB_FC 0
#endif
#if RB_FC
#define RB_PRAGMA_FC _Pragma("clang fp contract(fast)")
#else
#define RB_PRAGMA_FC
#endif

#ifndef RB_NOBR
#define RB_NOBR 0
#endif

#ifndef RB_VECN
#define RB_VECN 0
#endif
#if RB_VECN && !(RB_MR == 4 && RB_NR == 8 && (RB_VECN == 8 || RB_VECN == 4))
#error "RB_VECN = 8 or 4 needs RB_MR = 4, RB_NR = 8"
#endif

// Tile (i, j) of C: rows i * RB_MR ..., columns j * RB_NR ...
static inline void rb_tile(size_t i, size_t j, __global const double *a, __global const double *b,
                           __global double *c, ulong m, ulong n, ulong k, ulong lda, ulong ldb, ulong ldc) {

    // small arrays to be kept in registers
    double acc_r[RB_MR][RB_NR] = {{0.0}};
    double a_r[RB_MR] = {0.0};
    double b_r[RB_NR] = {0.0};

    const size_t i0 = i * RB_MR;
    const size_t j0 = j * RB_NR;
    const bool full = (i0 + RB_MR <= m) && (j0 + RB_NR <= n);

#if RB_VECN == 8
    // named vector accumulators, one double8 per tile row (no array)
    if (full) {
        double8 c0 = (double8)(0.0), c1 = (double8)(0.0), c2 = (double8)(0.0), c3 = (double8)(0.0);
        for (size_t kk = 0; kk < k; ++kk) {
            const double8 b_v = vload8(0, &b[kk * ldb + j0]); // 8 contiguous doubles of B
            c0 += a[(i0 + 0) * lda + kk] * b_v;
            c1 += a[(i0 + 1) * lda + kk] * b_v;
            c2 += a[(i0 + 2) * lda + kk] * b_v;
            c3 += a[(i0 + 3) * lda + kk] * b_v;
        }
        vstore8(c0, 0, &c[(i0 + 0) * ldc + j0]);
        vstore8(c1, 0, &c[(i0 + 1) * ldc + j0]);
        vstore8(c2, 0, &c[(i0 + 2) * ldc + j0]);
        vstore8(c3, 0, &c[(i0 + 3) * ldc + j0]);
        return;
    }
#elif RB_VECN == 4
    // named vector accumulators, two double4 per tile row (columns 0-3, 4-7; no array)
    if (full) {
        double4 c00 = (double4)(0.0), c01 = (double4)(0.0), c10 = (double4)(0.0), c11 = (double4)(0.0);
        double4 c20 = (double4)(0.0), c21 = (double4)(0.0), c30 = (double4)(0.0), c31 = (double4)(0.0);
        for (size_t kk = 0; kk < k; ++kk) {
            const double4 b0 = vload4(0, &b[kk * ldb + j0]); // columns 0-3 of the B row segment
            const double4 b1 = vload4(1, &b[kk * ldb + j0]); // columns 4-7
            const double a0 = a[(i0 + 0) * lda + kk];
            const double a1 = a[(i0 + 1) * lda + kk];
            const double a2 = a[(i0 + 2) * lda + kk];
            const double a3 = a[(i0 + 3) * lda + kk];
            c00 += a0 * b0;
            c01 += a0 * b1;
            c10 += a1 * b0;
            c11 += a1 * b1;
            c20 += a2 * b0;
            c21 += a2 * b1;
            c30 += a3 * b0;
            c31 += a3 * b1;
        }
        vstore4(c00, 0, &c[(i0 + 0) * ldc + j0]);
        vstore4(c01, 1, &c[(i0 + 0) * ldc + j0]);
        vstore4(c10, 0, &c[(i0 + 1) * ldc + j0]);
        vstore4(c11, 1, &c[(i0 + 1) * ldc + j0]);
        vstore4(c20, 0, &c[(i0 + 2) * ldc + j0]);
        vstore4(c21, 1, &c[(i0 + 2) * ldc + j0]);
        vstore4(c30, 0, &c[(i0 + 3) * ldc + j0]);
        vstore4(c31, 1, &c[(i0 + 3) * ldc + j0]);
        return;
    }
#endif

#if RB_VEC
    // explicit vector type along j (full tiles only; border tiles: scalar code below)
    if (full) {
        RB_CAT(double, RB_NR) acc_v[RB_MR];
        for (size_t ii = 0; ii < RB_MR; ++ii) acc_v[ii] = (RB_CAT(double, RB_NR))(0.0);
        for (size_t kk = 0; kk < k; ++kk) {
            const RB_CAT(double, RB_NR) b_v = RB_CAT(vload, RB_NR)(0, &b[kk * ldb + j0]); // RB_NR contiguous doubles of B
            RB_PRAGMA_UNROLL
            for (size_t ii = 0; ii < RB_MR; ++ii) {
                acc_v[ii] += a[(i0 + ii) * lda + kk] * b_v;
            }
        }
        RB_PRAGMA_UNROLL
        for (size_t ii = 0; ii < RB_MR; ++ii) {
            RB_CAT(vstore, RB_NR)(acc_v[ii], 0, &c[(i0 + ii) * ldc + j0]);
        }
        return;
    }
#endif

#if RB_NOBR
    if (full) {
        RB_PRAGMA_FC
        // the full-tile path below without the b_r array: B loaded directly in the multiply-add
        RB_PRAGMA_NOVK
        for (size_t kk = 0; kk < k; ++kk) {
            RB_PRAGMA_UNROLL
            for (size_t ii = 0; ii < RB_MR; ++ii) {
                    a_r[ii] = a[(i0 + ii) * lda + kk];
            }
            RB_PRAGMA_UNROLL
            for (size_t ii = 0; ii < RB_MR; ++ii) {
                RB_PRAGMA_UNROLL
                for (size_t jj = 0; jj < RB_NR; ++jj) {
                    acc_r[ii][jj] += a_r[ii] * b[kk * ldb + j0 + jj];
                }
            }
        }
        RB_PRAGMA_UNROLL
        for (size_t ii = 0; ii < RB_MR; ++ii) {
            RB_PRAGMA_UNROLL
            for (size_t jj = 0; jj < RB_NR; ++jj) {
                    c[(i0 + ii) * ldc + j0 + jj] = acc_r[ii][jj];
            }
        }
        return;
    }
#endif

    if (full) {
        RB_PRAGMA_FC
        // no need for border checks
        RB_PRAGMA_NOVK
        for (size_t kk = 0; kk < k; ++kk) {
            // load a_r values
            RB_PRAGMA_UNROLL
            for (size_t ii = 0; ii < RB_MR; ++ii) {
                    a_r[ii] = a[(i0 + ii) * lda + kk];
            }

            // load b_r values
            RB_PRAGMA_UNROLL
            for (size_t jj = 0; jj < RB_NR; ++jj) {
                    b_r[jj] = b[kk * ldb + j0 + jj];
            }

            // a_r^T * b_r (outer product)
            RB_PRAGMA_UNROLL
            for (size_t ii = 0; ii < RB_MR; ++ii) {
                RB_PRAGMA_UNROLL
                for (size_t jj = 0; jj < RB_NR; ++jj) {
                    acc_r[ii][jj] += a_r[ii] * b_r[jj];
                }
            }
        }

        // write back local result to c
        RB_PRAGMA_UNROLL
        for (size_t ii = 0; ii < RB_MR; ++ii) {
            RB_PRAGMA_UNROLL
            for (size_t jj = 0; jj < RB_NR; ++jj) {
                    c[(i0 + ii) * ldc + j0 + jj] = acc_r[ii][jj];
            }
        }
    } else {
        // check borders as block does not fully overlay with matrix
        for (size_t kk = 0; kk < k; ++kk) {
            // load a_r values
            for (size_t ii = 0; ii < RB_MR; ++ii) {
                if (i0 + ii < m) {
                    a_r[ii] = a[(i0 + ii) * lda + kk];
                }
            }

            // load b_r values
            for (size_t jj = 0; jj < RB_NR; ++jj) {
                if (j0 + jj < n) {
                    b_r[jj] = b[kk * ldb + j0 + jj];
                }
            }

            // a_r^T * b_r (outer product)
            for (size_t ii = 0; ii < RB_MR; ++ii) {
                for (size_t jj = 0; jj < RB_NR; ++jj) {
                    acc_r[ii][jj] += a_r[ii] * b_r[jj];
                }
            }
        }

        // write back local result to c
        for (size_t ii = 0; ii < RB_MR; ++ii) {
            for (size_t jj = 0; jj < RB_NR; ++jj) {
                if (i0 + ii < m && j0 + jj < n) {
                    c[(i0 + ii) * ldc + j0 + jj] = acc_r[ii][jj];
                }
            }
        }
    }
}

// One tile per work-item. Global range {blocks_n, blocks_m}: dimension 0 (fastest) = block column j, dimension 1 =
// block row i
__kernel void gemm_regblock_tile(__global const double *a, __global const double *b, __global double *c,
                                 ulong m, ulong n, ulong k, ulong lda, ulong ldb, ulong ldc) {
    rb_tile(get_global_id(1), get_global_id(0), a, b, c, m, n, k, lda, ldb, ldc);
}

// One block row of tiles per work-item, j in order. Global range {blocks_m}, launched with work-group size 1
__kernel void gemm_regblock_rows(__global const double *a, __global const double *b, __global double *c,
                                 ulong m, ulong n, ulong k, ulong lda, ulong ldb, ulong ldc) {
    const size_t i = get_global_id(0);
    const size_t blocks_n = (n + RB_NR - 1) / RB_NR;
    for (size_t j = 0; j < blocks_n; ++j) {
        rb_tile(i, j, a, b, c, m, n, k, lda, ldb, ldc);
    }
}
