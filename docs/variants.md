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
