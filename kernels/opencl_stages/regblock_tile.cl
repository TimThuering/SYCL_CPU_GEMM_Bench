// Stage "regblock" (OpenCL reference), variants t<MR>x<NR> and vec_j*: the base kernel (regblock.cl) with
// RB_MR, RB_NR instead of MR, NR and an optional vector path along j (RB_VEC = 1), as kernels/regblock_tile_body.hpp.
// RB_MR, RB_NR, RB_VEC (0 / 1): passed as -D options per variant when the program is built. RB_VEC needs
// RB_NR in {2, 4, 8, 16} (OpenCL vector types).

#pragma OPENCL EXTENSION cl_khr_fp64 : enable

#define RB_CAT2(a, b) a##b
#define RB_CAT(a, b) RB_CAT2(a, b)

// Global range {blocks_n, blocks_m}: dimension 0 (fastest) = block column j, dimension 1 = block row i
__kernel void gemm_regblock_tile(__global const double *a, __global const double *b, __global double *c,
                                 ulong m, ulong n, ulong k, ulong lda, ulong ldb, ulong ldc) {
    const size_t i = get_global_id(1);
    const size_t j = get_global_id(0);

    // small arrays to be kept in registers
    double acc_r[RB_MR][RB_NR] = {{0.0}};
    double a_r[RB_MR] = {0.0};
    double b_r[RB_NR] = {0.0};

    const size_t i0 = i * RB_MR;
    const size_t j0 = j * RB_NR;
    const bool full = (i0 + RB_MR <= m) && (j0 + RB_NR <= n);

#if RB_VEC
    // explicit vector type along j (full tiles only; border tiles: scalar code below)
    if (full) {
        RB_CAT(double, RB_NR) acc_v[RB_MR];
        for (size_t ii = 0; ii < RB_MR; ++ii) acc_v[ii] = (RB_CAT(double, RB_NR))(0.0);
        for (size_t kk = 0; kk < k; ++kk) {
            const RB_CAT(double, RB_NR) b_v = RB_CAT(vload, RB_NR)(0, &b[kk * ldb + j0]); // RB_NR contiguous doubles of B
            for (size_t ii = 0; ii < RB_MR; ++ii) {
                acc_v[ii] += a[(i0 + ii) * lda + kk] * b_v;
            }
        }
        for (size_t ii = 0; ii < RB_MR; ++ii) {
            RB_CAT(vstore, RB_NR)(acc_v[ii], 0, &c[(i0 + ii) * ldc + j0]);
        }
        return;
    }
#endif

    if (full) {
        // no need for border checks
        for (size_t kk = 0; kk < k; ++kk) {
            // load a_r values
            for (size_t ii = 0; ii < RB_MR; ++ii) {
                    a_r[ii] = a[(i0 + ii) * lda + kk];
            }

            // load b_r values
            for (size_t jj = 0; jj < RB_NR; ++jj) {
                    b_r[jj] = b[kk * ldb + j0 + jj];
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
