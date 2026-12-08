#pragma once
// Stage "regblock" variants: the S3 register block with the tile size MR x NR as template parameters and an
// optional explicit vector type along j. One work-item / loop iteration computes the MR x NR tile (i, j) of C.
// Shared by the SYCL backend (called inside the kernel) and the OpenMP twin (called inside the parallel loop),
// so both compile exactly this code; the OpenCL reference has the same code in regblock_tile.cl.
//
//   VEC = false: the base kernel's code (kernels/*/regblock.hpp) with MR, NR as template parameters
//   VEC = true:  full tiles keep one row of the accumulator and the B row segment as a vector of NR doubles
//                (clang / GCC vector extension, the same type in every clang-based compiler of the study):
//                per k one vector load of B, MR scalar loads of A, MR vector multiply-adds. Border tiles use
//                the scalar code.
//   UNROLL = true: the same code for full tiles, with #pragma unroll on the loops over the MR rows and NR columns
//                (constant trip counts); a hint for implementations that do not unroll on their own (PoCL's kernel
//                compiler keeps the accumulators in memory otherwise). Border tiles and UNROLL = false: unchanged.
//   NOVK = true (only with UNROLL, scalar): additionally #pragma clang loop vectorize(disable) on the k loop of full
//                tiles, so a compiler cannot vectorize along k (AdaptiveCpp does: ordered reductions); the tile stays
//                scalar as in PoCL's OpenCL C path.
//   FC = true (only with NOVK): additionally #pragma clang fp contract(fast) for the full-tile code, i.e. the
//                floating-point contraction that the acpp driver adds by default (-ffp-contract=fast at -O2 and above);
//                clang's default for C++ and OpenCL C is "on" (fmuladd), which keeps the tile from being SLP-vectorized.
//   NOBR = true (only with NOVK; with or without FC): the NOVK full-tile code without the b_r array (B loaded directly in the
//                multiply-add); checks whether a compiler keeps the B row in memory (DPC++ SPIR-V path through PoCL).

#include <cstddef>

namespace gemm {

// Vector of N doubles (vector_size with a dependent size is not reliable in alias templates: explicit types)
template <std::size_t N> struct vec_double_t;
template <> struct vec_double_t<2> { typedef double type __attribute__((vector_size(2 * sizeof(double)))); };
template <> struct vec_double_t<4> { typedef double type __attribute__((vector_size(4 * sizeof(double)))); };
template <> struct vec_double_t<8> { typedef double type __attribute__((vector_size(8 * sizeof(double)))); };
template <> struct vec_double_t<16> { typedef double type __attribute__((vector_size(16 * sizeof(double)))); };
template <std::size_t N> using vec_double = typename vec_double_t<N>::type;

template <std::size_t MR, std::size_t NR, bool VEC, bool UNROLL = false, bool NOVK = false, bool FC = false,
          bool NOBR = false>
inline void regblock_tile(std::size_t i, std::size_t j, const double *a, const double *b, double *c,
                          std::size_t m, std::size_t n, std::size_t k, std::size_t lda, std::size_t ldb,
                          std::size_t ldc) {
    // small arrays to be kept in registers
    double acc_r[MR][NR] = {};
    double a_r[MR] = {};
    double b_r[NR] = {};

    const std::size_t i0 = i * MR;
    const std::size_t j0 = j * NR;
    const bool full = (i0 + MR <= m) && (j0 + NR <= n);

    if constexpr (VEC) {
        // explicit vector type along j (full tiles only; border tiles: scalar code below)
        if (full) {
            using V = vec_double<NR>;  // NR in {2, 4, 8, 16}
            static_assert(sizeof(V) == NR * sizeof(double), "vector type of NR doubles");
            V acc_v[MR] = {};
            if constexpr (UNROLL) {
                for (std::size_t kk = 0; kk < k; ++kk) {
                    V b_v;
                    __builtin_memcpy(&b_v, &b[kk * ldb + j0], sizeof(V)); // NR contiguous doubles of B
#pragma unroll
                    for (std::size_t ii = 0; ii < MR; ++ii) {
                        acc_v[ii] += a[(i0 + ii) * lda + kk] * b_v;
                    }
                }
#pragma unroll
                for (std::size_t ii = 0; ii < MR; ++ii) {
                    __builtin_memcpy(&c[(i0 + ii) * ldc + j0], &acc_v[ii], sizeof(V));
                }
                return;
            }
            for (std::size_t kk = 0; kk < k; ++kk) {
                V b_v;
                __builtin_memcpy(&b_v, &b[kk * ldb + j0], sizeof(V)); // NR contiguous doubles of B
                for (std::size_t ii = 0; ii < MR; ++ii) {
                    acc_v[ii] += a[(i0 + ii) * lda + kk] * b_v;
                }
            }
            for (std::size_t ii = 0; ii < MR; ++ii) {
                __builtin_memcpy(&c[(i0 + ii) * ldc + j0], &acc_v[ii], sizeof(V));
            }
            return;
        }
    }

    static_assert(!NOVK || (UNROLL && !VEC), "NOVK only with the unrolled scalar tile");
    static_assert(!FC || NOVK, "FC only with the NOVK tile");
    if constexpr (FC && !NOBR) {
        // the NOVK full-tile path below, with fast floating-point contraction
        if (full) {
#pragma clang fp contract(fast)
#pragma clang loop vectorize(disable)
            for (std::size_t kk = 0; kk < k; ++kk) {
#pragma unroll
                for (std::size_t ii = 0; ii < MR; ++ii) {
                    a_r[ii] = a[(i0 + ii) * lda + kk];
                }
#pragma unroll
                for (std::size_t jj = 0; jj < NR; ++jj) {
                    b_r[jj] = b[kk * ldb + j0 + jj];
                }
#pragma unroll
                for (std::size_t ii = 0; ii < MR; ++ii) {
#pragma unroll
                    for (std::size_t jj = 0; jj < NR; ++jj) {
                        acc_r[ii][jj] += a_r[ii] * b_r[jj];
                    }
                }
            }
#pragma unroll
            for (std::size_t ii = 0; ii < MR; ++ii) {
#pragma unroll
                for (std::size_t jj = 0; jj < NR; ++jj) {
                    c[(i0 + ii) * ldc + j0 + jj] = acc_r[ii][jj];
                }
            }
            return;
        }
    }

    static_assert(!NOBR || NOVK, "NOBR only with the NOVK tile");
    if constexpr (NOBR && FC) {
        // the NOBR full-tile path below, with fast floating-point contraction (as FC)
        if (full) {
#pragma clang fp contract(fast)
#pragma clang loop vectorize(disable)
            for (std::size_t kk = 0; kk < k; ++kk) {
#pragma unroll
                for (std::size_t ii = 0; ii < MR; ++ii) {
                    a_r[ii] = a[(i0 + ii) * lda + kk];
                }
#pragma unroll
                for (std::size_t ii = 0; ii < MR; ++ii) {
#pragma unroll
                    for (std::size_t jj = 0; jj < NR; ++jj) {
                        acc_r[ii][jj] += a_r[ii] * b[kk * ldb + j0 + jj];
                    }
                }
            }
#pragma unroll
            for (std::size_t ii = 0; ii < MR; ++ii) {
#pragma unroll
                for (std::size_t jj = 0; jj < NR; ++jj) {
                    c[(i0 + ii) * ldc + j0 + jj] = acc_r[ii][jj];
                }
            }
            return;
        }
    }
    if constexpr (NOBR && !FC) {
        // the NOVK full-tile path below without the b_r array: B is loaded directly in the update
        if (full) {
#pragma clang loop vectorize(disable)
            for (std::size_t kk = 0; kk < k; ++kk) {
#pragma unroll
                for (std::size_t ii = 0; ii < MR; ++ii) {
                    a_r[ii] = a[(i0 + ii) * lda + kk];
                }
#pragma unroll
                for (std::size_t ii = 0; ii < MR; ++ii) {
#pragma unroll
                    for (std::size_t jj = 0; jj < NR; ++jj) {
                        acc_r[ii][jj] += a_r[ii] * b[kk * ldb + j0 + jj];
                    }
                }
            }
#pragma unroll
            for (std::size_t ii = 0; ii < MR; ++ii) {
#pragma unroll
                for (std::size_t jj = 0; jj < NR; ++jj) {
                    c[(i0 + ii) * ldc + j0 + jj] = acc_r[ii][jj];
                }
            }
            return;
        }
    }

    if constexpr (NOVK) {
        // the unrolled full-tile path below, k loop not vectorized
        if (full) {
#pragma clang loop vectorize(disable)
            for (std::size_t kk = 0; kk < k; ++kk) {
#pragma unroll
                for (std::size_t ii = 0; ii < MR; ++ii) {
                    a_r[ii] = a[(i0 + ii) * lda + kk];
                }
#pragma unroll
                for (std::size_t jj = 0; jj < NR; ++jj) {
                    b_r[jj] = b[kk * ldb + j0 + jj];
                }
#pragma unroll
                for (std::size_t ii = 0; ii < MR; ++ii) {
#pragma unroll
                    for (std::size_t jj = 0; jj < NR; ++jj) {
                        acc_r[ii][jj] += a_r[ii] * b_r[jj];
                    }
                }
            }
#pragma unroll
            for (std::size_t ii = 0; ii < MR; ++ii) {
#pragma unroll
                for (std::size_t jj = 0; jj < NR; ++jj) {
                    c[(i0 + ii) * ldc + j0 + jj] = acc_r[ii][jj];
                }
            }
            return;
        }
    }

    if constexpr (UNROLL && !VEC) {
        // the full-tile path below with #pragma unroll on the row / column loops
        if (full) {
            for (std::size_t kk = 0; kk < k; ++kk) {
#pragma unroll
                for (std::size_t ii = 0; ii < MR; ++ii) {
                    a_r[ii] = a[(i0 + ii) * lda + kk];
                }
#pragma unroll
                for (std::size_t jj = 0; jj < NR; ++jj) {
                    b_r[jj] = b[kk * ldb + j0 + jj];
                }
#pragma unroll
                for (std::size_t ii = 0; ii < MR; ++ii) {
#pragma unroll
                    for (std::size_t jj = 0; jj < NR; ++jj) {
                        acc_r[ii][jj] += a_r[ii] * b_r[jj];
                    }
                }
            }
#pragma unroll
            for (std::size_t ii = 0; ii < MR; ++ii) {
#pragma unroll
                for (std::size_t jj = 0; jj < NR; ++jj) {
                    c[(i0 + ii) * ldc + j0 + jj] = acc_r[ii][jj];
                }
            }
            return;
        }
    }

    if (full) {
        // no need for border checks
        for (std::size_t kk = 0; kk < k; ++kk) {
            // load a_r values
            for (std::size_t ii = 0; ii < MR; ++ii) {
                    a_r[ii] = a[(i0 + ii) * lda + kk];
            }

            // load b_r values
            for (std::size_t jj = 0; jj < NR; ++jj) {
                    b_r[jj] = b[kk * ldb + j0 + jj];
            }

            // a_r^T * b_r (outer product)
            for (std::size_t ii = 0; ii < MR; ++ii) {
                for (std::size_t jj = 0; jj < NR; ++jj) {
                    acc_r[ii][jj] += a_r[ii] * b_r[jj];
                }
            }
        }

        // write back local result to c
        for (std::size_t ii = 0; ii < MR; ++ii) {
            for (std::size_t jj = 0; jj < NR; ++jj) {
                    c[(i0 + ii) * ldc + j0 + jj] = acc_r[ii][jj];
            }
        }
    } else {
        // check borders as block does not fully overlay with matrix
        for (std::size_t kk = 0; kk < k; ++kk) {
            // load a_r values
            for (std::size_t ii = 0; ii < MR; ++ii) {
                if (i0 + ii < m) {
                    a_r[ii] = a[(i0 + ii) * lda + kk];
                }
            }

            // load b_r values
            for (std::size_t jj = 0; jj < NR; ++jj) {
                if (j0 + jj < n) {
                    b_r[jj] = b[kk * ldb + j0 + jj];
                }
            }

            // a_r^T * b_r (outer product)
            for (std::size_t ii = 0; ii < MR; ++ii) {
                for (std::size_t jj = 0; jj < NR; ++jj) {
                    acc_r[ii][jj] += a_r[ii] * b_r[jj];
                }
            }
        }

        // write back local result to c
        for (std::size_t ii = 0; ii < MR; ++ii) {
            for (std::size_t jj = 0; jj < NR; ++jj) {
                if (i0 + ii < m && j0 + jj < n) {
                    c[(i0 + ii) * ldc + j0 + jj] = acc_r[ii][jj];
                }
            }
        }
    }
}

// Workaround tile (not standard SYCL / OpenMP): the 4 x 8 tile with the accumulators as named vectors of 4 doubles in
// the compiler's vector extension (clang / GCC vector_size), the same arithmetic as the named sycl::vec / OpenCL
// double4 tile (cols_vec4n_j). For implementations whose sycl::vec is not a vector type for the compiler
// (AdaptiveCpp: element array) and for the OpenMP twin. Full tiles only; border tiles: the scalar tile code.
inline void regblock_tile_vec4n_ext(std::size_t i, std::size_t j, const double *a, const double *b, double *c,
                                    std::size_t m, std::size_t n, std::size_t k, std::size_t lda, std::size_t ldb,
                                    std::size_t ldc) {
    const std::size_t i0 = i * 4, j0 = j * 8;
    if (i0 + 4 > m || j0 + 8 > n) {
        regblock_tile<4, 8, false>(i, j, a, b, c, m, n, k, lda, ldb, ldc);
        return;
    }
    using V = vec_double<4>;
    const double *a0 = a + (i0 + 0) * lda, *a1 = a + (i0 + 1) * lda, *a2 = a + (i0 + 2) * lda, *a3 = a + (i0 + 3) * lda;
    V c00 = {}, c01 = {}, c10 = {}, c11 = {}, c20 = {}, c21 = {}, c30 = {}, c31 = {};
    for (std::size_t kk = 0; kk < k; ++kk) {
        V b0, b1;
        __builtin_memcpy(&b0, &b[kk * ldb + j0], sizeof(V));      // columns 0-3 of the B row segment
        __builtin_memcpy(&b1, &b[kk * ldb + j0 + 4], sizeof(V));  // columns 4-7
        c00 += a0[kk] * b0;
        c01 += a0[kk] * b1;
        c10 += a1[kk] * b0;
        c11 += a1[kk] * b1;
        c20 += a2[kk] * b0;
        c21 += a2[kk] * b1;
        c30 += a3[kk] * b0;
        c31 += a3[kk] * b1;
    }
    __builtin_memcpy(&c[(i0 + 0) * ldc + j0], &c00, sizeof(V));
    __builtin_memcpy(&c[(i0 + 0) * ldc + j0 + 4], &c01, sizeof(V));
    __builtin_memcpy(&c[(i0 + 1) * ldc + j0], &c10, sizeof(V));
    __builtin_memcpy(&c[(i0 + 1) * ldc + j0 + 4], &c11, sizeof(V));
    __builtin_memcpy(&c[(i0 + 2) * ldc + j0], &c20, sizeof(V));
    __builtin_memcpy(&c[(i0 + 2) * ldc + j0 + 4], &c21, sizeof(V));
    __builtin_memcpy(&c[(i0 + 3) * ldc + j0], &c30, sizeof(V));
    __builtin_memcpy(&c[(i0 + 3) * ldc + j0 + 4], &c31, sizeof(V));
}

} // namespace gemm
