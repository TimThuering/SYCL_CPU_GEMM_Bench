# Removed flows, variants and campaign definitions

Dead ends of the analysis, removed before the final measurements (2026-12-15) to keep the suite compact. All of them
are still in commit `86dd6a9` (and on the branch that saves the state before the cleanup); the measured data and the
findings that use them are unchanged in the analysis directory (`GEMM_Benchmark_Analysis/`, finding IDs below).

Restore: `git show 86dd6a9:<path>` for a file, or copy the entry back from that commit (stage table entry in
`src/backend_{sycl,omp,opencl}/stages.cpp`, flow in `scripts/server/flows.sh`). The variants below are instantiations of
the shared tile templates (`kernels/regblock_tile_body.hpp`, `kernels/opencl_stages/regblock_tile.cl`), so most of them
only need their stage table entry again.

## Flows

| Flow | Kind | What it did | Why removed |
|---|---|---|---|
| `dpcpp_pocl_noearly` | own build | DPC++ spir64 with `-fno-sycl-early-optimizations` (unoptimized SPIR-V to PoCL) | no effect, hypothesis rejected (F-S3-23) |
| `dpcpp_native_vec` | own build | `dpcpp_native` (Vecz, scalar device ISA) with the vector variants built | slower than both other Native CPU paths (S3_native, section 20) |
| `dpcpp_native_novecz_nolv` | own build | `dpcpp_native_novecz` with `-fno-vectorize` | no effect: the slow scalar tile is the SLP vectorizer's (F-S3-31) |
| `opencl_pocl_cbs`, `dpcpp_pocl_cbs` | derived | `POCL_WORK_GROUP_METHOD=cbs` | byte-identical kernels to loopvec (F-X-02) |
| `acpp_pocl_noaff` | derived | `POCL_AFFINITY=0` | no effect on the acpp_pocl cap (F-S3-16) |
| `acpp_generic_adapt0` | derived | `ACPP_ADAPTIVITY_LEVEL=0` | no effect / explained (F-S3-19, F-S3-35) |
| `dpcpp_pocl_fma_novec` | derived | `dpcpp_pocl_fma` with `POCL_WORK_GROUP_METHOD=loops` | no effect (S3_j) |
| `opencl_pocl_remarks` | derived | `POCL_VECTORIZER_REMARKS=1` | one-off diagnostic (S3_jcache) |

The machine profile `machines/peak.sh` no longer names `dpcpp_native_vec` (scalar device ISA only for `dpcpp_native`).

## Variants (stage regblock)

| Variant | Backends | What it did | Why removed |
|---|---|---|---|
| `t4x4`, `t2x8`, `t4x6`, `t6x8` | SYCL, OpenMP, OpenCL | other scalar tile sizes | tile sweep: dead end (F-S3-02, S3_tiles) |
| `vec_j_t6x8` | SYCL, OpenMP, OpenCL | `vec_j` with a 6 x 8 tile | tile sweep (S3_tiles) |
| `unroll_t8x4` | SYCL, OpenMP, OpenCL | `t8x4` with `#pragma unroll` | superseded by the column traversal (S3_phaseb, F-S3-04) |
| `ufc_cols_novk_unroll_t4x8` | OpenCL | `cols_novk_unroll_t4x8` built with `-cl-unsafe-math-optimizations` | identical code to `fc_cols_novk_unroll_t4x8` (F-S3-21) |
| `fc_nobr_cols_novk_unroll_t4x8` | SYCL, OpenMP, OpenCL | `fc_` + `nobr_` combined | no gain in any flow (F-S3-26); the combined path (FC and NOBR) was removed from `regblock_tile_body.hpp` with it |
| `fc_cols_s1_…`, `fc_cols_dyn_…`, `fc_cols_guided_novk_unroll_t4x8` | OpenMP | other schedules over the block columns | no effect (F-S3-20); launchers `run_cols_s1 / _dyn / _guided` removed |
| `rows_s1_vec_j`, `rows_dyn_vec_j`, `rows_dyn4_vec_j` | OpenMP | other schedules over the block rows | diagnostics of the abandoned rows path (F-S3-09, F-S3-15); launchers `run_rows_s1 / _dyn / _dyn4` removed |

## Campaign definitions

Removed from `scripts/server/campaigns/` because they use removed flows or variants. Every result directory keeps its
own copy (`definition.sh`), and `git show 86dd6a9:scripts/server/campaigns/<file>` restores them.

| File | Uses |
|---|---|
| `s1_extra.sh`, `s2_cache.sh`, `s2_diag.sh` | `_cbs` |
| `s3_adapt.sh` | `acpp_generic_adapt0` |
| `s3_aff.sh` | `acpp_pocl_noaff` |
| `s3_cache.sh`, `s3_tiles.sh`, `s3_pad.sh` | tile sweep |
| `s3_cache2.sh`, `s3_phaseb.sh`, `s3_unrollpad.sh` | `unroll_t8x4` |
| `s3_dyn.sh`, `s3_sched.sh` | `rows_*_vec_j` schedules |
| `s3_generic.sh`, `s3_i1.sh` | `fc_cols_{s1,dyn,guided}_*`, `acpp_generic_adapt0` |
| `s3_i2.sh`, `s3_icache.sh` | `dpcpp_pocl_noearly`, `ufc_` |
| `s3_j.sh`, `s3_jcache.sh` | `fc_nobr_`, `dpcpp_pocl_fma_novec`, `_cbs`, `opencl_pocl_remarks` |
| `s3_native.sh` | `dpcpp_native_vec`, `dpcpp_native_novecz_nolv` |
| `stage_final.sh` | replaced by `final.sh` (configurations per stage instead of all flows x one variant, N=1000 only) |
