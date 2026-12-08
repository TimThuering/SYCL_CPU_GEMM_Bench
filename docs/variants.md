# Kernel variants

Every stage has a **base** variant: the apples-to-apples kernels, identical in all backends (SYCL,
OpenMP twin, OpenCL reference). A backend may register further **variants** of a stage: the same
algorithm with one implementation-specific change, to test why a flow is slower or faster than the
others (e.g. an explicit work-group size, `sycl::vec`, an implementation extension, `#pragma omp simd`).

```
gemm_bench -s naive                      # base variant
gemm_bench -s naive --variant <name>     # registered variant
gemm_bench --list-stages                 # stages and the variants registered in this build
```

A (stage, variant) that is not registered in a build (e.g. a variant using an AdaptiveCpp extension in a
DPC++ build) ends with status `UNSUPPORTED` (exit code 4). The variant is recorded in the JSON
(`config.variant`).

## Rules

1. Base kernels are not changed for a single implementation (only for a real flaw, then in all backends).
2. A variant changes one thing. It is named after the change, not after an implementation
   (`simd_j`, not `acpp`); names: 1–32 characters of `a-z`, `0-9`, `_`.
3. It computes the same result: the stage tests run every registered variant on all test shapes.
4. It is registered in every backend where it can be expressed, so that it can be measured on all flows.

## Registered variants

| Stage | Variant | Change | Backends | Target |
|---|---|---|---|---|
| naive | `explicit_wg` | launch with an explicit work-group size 1 x `wg_j`, `wg_j` = largest divisor of N ≤ 1024 (N = 1000 → 1000, 1024 → 1024: one C row per group); SYCL: `nd_range` instead of `range` | SYCL, OpenCL | acpp_pocl: AdaptiveCpp's `range` launch adds a bounds check for partial work-groups; with `nd_range` it has none |
| interchange | `explicit_wg` | launch with an explicit work-group size = largest divisor of M ≤ 8 (M = 1000 → 125 groups, 1024 → 128 groups); SYCL: `nd_range` | SYCL, OpenCL | PoCL flows: PoCL's own choice for a 1D range of 1000 / 1024 is a single work-group (one thread) |
| regblock | `t4x8` | control: the base tile 4 x 8 through the variant code path (template parameters, shared tile function); should equal base | SYCL, OpenMP twin, OpenCL | all flows: checks that the t* / vec_j comparisons change only one thing |
| regblock | `t4x4`, `t2x8`, `t4x6`, `t8x4`, `t6x8` | tile size MR x NR instead of the base 4 x 8 (template parameters), same code and launch | SYCL, OpenMP twin, OpenCL | all flows: the scalar 4 x 8 tile needs 44 values in 32 FP registers (spills) |
| regblock | `vec_j` (4 x 8), `vec_j_t6x8` (6 x 8) | full tiles keep each accumulator row and the B row segment as a vector of 8 doubles (clang / GCC `vector_size` type; OpenCL `double8`): per k one vector load of B, MR scalar loads of A, MR vector multiply-adds; border tiles scalar | SYCL, OpenMP twin, OpenCL (not in dpcpp_native: `BENCH_VEC_VARIANTS=OFF`, see `flows.sh`) | all flows: vectorization along j (contiguous) instead of along k |
| regblock | `rows_t4x8`, `rows_vec_j` | one work-item computes a whole block row of tiles (j inner, in order) instead of one tile; nd_range over the ceil(M/MR) block rows with work-group size 1 (OpenMP twin: static loop over the block rows) | SYCL, OpenMP twin, OpenCL | all flows: the same traversal everywhere, so all threads walk the B column strips in the same order (shared in cache) |
| regblock | `unroll_t4x8`, `unroll_t8x4`, `unroll_vec_j` | `#pragma unroll` on the loops over the MR rows / NR columns of full tiles | SYCL, OpenMP twin, OpenCL | PoCL flows: PoCL's kernel compiler does not unroll on its own and keeps the accumulators in memory |
| regblock | `cols_t4x8`, `cols_unroll_t4x8`, `cols_vec_j` | one tile per work-item as `t4x8` / `unroll_t4x8` / `vec_j`, but `nd_range` with work-groups of one whole tile column (local `{blocks_m, 1}`, capped at the device maximum); OpenMP twin: static loop over the block columns, i inner | SYCL, OpenMP twin, OpenCL | all flows: the same traversal everywhere (each thread reuses the B strip of its column from cache, as PoCL's own work-groups for the OpenCL launch at N=1000) |
| regblock | `novk_unroll_t4x8`, `cols_novk_unroll_t4x8` | `unroll_t4x8` with `#pragma clang loop vectorize(disable)` on the k loop (scalar tile, no vectorization along k); the `cols_` one combines it with the column work-groups | SYCL, OpenMP twin, OpenCL | ACpp flows: their compiler vectorizes the scalar tile along k (ordered reductions) |
| regblock | `fc_cols_novk_unroll_t4x8` | `cols_novk_unroll_t4x8` with `#pragma clang fp contract(fast)` on the full-tile code (fast floating-point contraction) | SYCL, OpenMP twin, OpenCL | omp_twin, PoCL flows: the `acpp` driver compiles with `-ffp-contract=fast` by default; with clang's default (`on`, `fmuladd`) the tile is not SLP-vectorized (88 vs 36 instructions per k step) |
| regblock | `ufc_cols_novk_unroll_t4x8` | `cols_novk_unroll_t4x8` built with `-cl-unsafe-math-optimizations` (PoCL then sets the contraction mode to fast; the option also allows other unsafe FP transformations) | OpenCL | opencl_pocl: the contraction pragma has no effect through PoCL |
| regblock | `nobr_cols_novk_unroll_t4x8` | `cols_novk_unroll_t4x8` without the `b_r` array (B loaded directly in the multiply-add) | SYCL, OpenMP twin, OpenCL | dpcpp_pocl: the B row is stored and reloaded every k step |
| regblock | `fc_cols_s1_novk_unroll_t4x8`, `fc_cols_dyn_novk_unroll_t4x8`, `fc_cols_guided_novk_unroll_t4x8` | `fc_cols_novk_unroll_t4x8` with `schedule(static, 1)` / `(dynamic, 1)` / `(guided)` over the block columns | OpenMP twin only | omp_twin vs acpp_generic (hand-out order) |
| regblock | `cols_unroll_vec_j` | `unroll_vec_j` with work-groups of one whole tile column | SYCL, OpenMP twin, OpenCL (not in dpcpp_native) | PoCL flows: explicit vector tile with the column walk |
| regblock | `fc_nobr_cols_novk_unroll_t4x8` | `nobr_cols_novk_unroll_t4x8` with fast FP contraction (`fc_` + `nobr_`) | SYCL, OpenMP twin, OpenCL | all flows: one tile code (`fc_` for the twin, `nobr_` for the SPIR-V PoCL paths) |
| regblock | `cols_vecn_j`, `cols_vec4n_j` | 4 x 8 tile with the accumulators as named vector variables instead of an array (`vecn`: one 8-wide vector per row; `vec4n`: two 4-wide vectors per row), column work-groups; border tiles scalar. OpenCL: `double8` / `double4` with `vload` / `vstore`; SYCL: `sycl::vec<double, 8>` / `<double, 4>` | SYCL (not in dpcpp_native), OpenCL | opencl_pocl: PoCL keeps the accumulator array of `vec_j` in memory |
| regblock | `cols_vec4n_ext_j` | `cols_vec4n_j` with the compiler's vector extension (`vector_size`, 4 doubles) instead of `sycl::vec`; **workaround, not standard SYCL / OpenMP** | SYCL **AdaptiveCpp builds only**, OpenMP twin | AdaptiveCpp: `sycl::vec` is an element array (scalarized); twin: no vector type in standard C++ / OpenMP |
| regblock | `rows_dyn_vec_j`, `rows_s1_vec_j`, `rows_dyn4_vec_j` | `rows_vec_j` with `schedule(dynamic, 1)` / `(static, 1)` / `(dynamic, 4)` over the block rows | OpenMP twin only | diagnostics of the static / dynamic difference |

The regblock variants share one implementation (`kernels/regblock_tile_body.hpp`, called from the SYCL kernel and the
OpenMP loop; OpenCL: `kernels/opencl_stages/regblock_tile.cl` with `-DRB_MR / -DRB_NR / -DRB_VEC` per variant). The
vector variants can be left out of a build with `-DBENCH_VEC_VARIANTS=OFF` (then UNSUPPORTED).

`explicit_wg`: the work-group size rule is shared (`kernels/work_group_size.hpp`); the cap is lowered to the
device's maximum work-group size if that is smaller. The kernel bodies are the base ones (OpenCL: the same `.cl`
source). Not in the OpenMP twin (no work-groups).

## Adding a variant

SYCL backend (OpenMP twin and OpenCL analogous: `kernels/omp_stages/`, `kernels/opencl_stages/`):

1. `kernels/sycl_stages/variants/<stage>_<variant>.hpp`, namespace `kernels::<stage>_<variant>`, with the
   same interface as the base stage: `workspace_bytes(const bench::Problem&)` and
   `run(sycl::queue&, const GemmArgs&)` (OpenCL: plus a `.cl` file, embedded via `bench_embed_cl` in
   `CMakeLists.txt`).
2. One entry in the stage table (`src/backend_sycl/stages.cpp`):
   `{"<stage>", "<variant>", "<what it changes>", "<flow(s) it targets>", workspace_bytes, run}`;
   implementation-specific code inside `#if BENCH_IMPL_ACPP` / `#if BENCH_IMPL_DPCPP`.
3. Build with tests: the stage tests pick up the new entry automatically.
