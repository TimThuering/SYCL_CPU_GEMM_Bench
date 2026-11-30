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

The work-group size rule is shared (`kernels/work_group_size.hpp`); the cap is lowered to the device's maximum
work-group size if that is smaller. The kernel bodies are the base ones (OpenCL: the same `.cl` source). Not in
the OpenMP twin (no work-groups).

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
