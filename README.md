# SYCL_CPU_GEMM_Bench

GEMM benchmark (C = A·B, double, row-major) for comparing SYCL implementations on CPUs
(AdaptiveCpp, DPC++, PoCL) with a sequence of optimization stages, plus two references without SYCL:
a plain C++/OpenMP twin (`SYCL_IMPL=none`) and a plain OpenCL version (`SYCL_IMPL=none_opencl`).
One run = one stage, one problem size, one result JSON.

| Stage | Name | Kernel |
|---|---|---|
| – | `ref` | single_task triple loop (harness testing only) |
| S1 | `naive` | one C element per work-item |
| S2 | `interchange` | one C row per work-item, k outer / j inner |
| S3 | `regblock` | MR × NR register block per work-item |
| S4 | `packed` | packed panels + KC/MC cache blocking around the S3 micro-kernel |

## Repository layout

```
CMakeLists.txt, cmake/     build (SYCL_IMPL / SYCL_TARGETS / ARCH_FLAGS, dependencies, build info)
include/bench/, src/       harness: CLI, data, verification, timing, metadata, JSON, drivers
src/backend_sycl|omp|opencl/  arena, device query, stage table per backend
kernels/                   GemmArgs, parameters, the stages (sycl_stages/, omp_stages/)
tests/                     GoogleTest tests (-DBENCH_BUILD_TESTS=ON)
scripts/local/             run on the local PC: sync to the server, pull results
scripts/server/            run on the server: machine profiles, flows, build, run, campaigns
docs/                      building.md, json_schema.md, variants.md
```

## Running the binary

```
gemm_bench -s <stage> [--variant V] [--size N | -m M -n N -k K] [--ld-pad P] [--seed S]
           [--warmup W] [--reps R] [--no-verify] [-o result.json] [--label TEXT] [-q]
           [--require-alignment] [--arena-offset BYTES]
gemm_bench --help | --version | --list-stages | --list-devices
```

Sequence: allocation (one arena, page-aligned where the implementation honors it, e.g. not PoCL: 128 bytes;
`--arena-offset BYTES` places the arena at that address mod 4096 in every implementation), parallel initialization (OpenMP loop, OpenCL kernel, SYCL kernels with
explicit work-groups of up to 1024 consecutive elements; plain range in AdaptiveCpp library-only mode, which runs
nd_range kernels on fibers), 1 cold + W warmup + R timed
iterations (`std::chrono::steady_clock`, submit + wait), verification against a host reference,
JSON to `-o` or stdout. Exit codes: 0 OK, 1 VERIFY_FAIL, 2 usage error, 3 ERROR, 4 UNSUPPORTED.
Fields: `docs/json_schema.md`. Kernel variants (`--variant`, default `base` = the apples-to-apples kernels): `docs/variants.md`. Building single flows by hand and the tests: `docs/building.md`.

## Workflow (local PC ↔ server)

The repository on the local PC is the only source. The server gets a plain copy of the sources (no `.git`)
through the sshfs mount of the server home; results come back the same way.

**Local configuration (once):** `cp scripts/local/targets.example.sh scripts/local/targets.local.sh` and set
the mount point, the benchmark directory on the server and the local analysis directory
(`targets.local.sh` is git-ignored).

**Server layout** (`~/SYCL_RISC_V_Project/GEMM_Benchmark` on Monte Cimone):

```
src/       synced sources (+ SOURCE_VERSION, SOURCE_PATCH)
build/<machine>/<flow>/   (json, cxxopts, googletest fetched by CMake per build, compute node)
results/<date>_<tag>_<name>/<host>/<flow>/<stage>.<variant>_m<M>_n<N>_k<K>_t<threads>_r<rep>.json
logs/
caches/<campaign>/<flow>/<run>/   kept JIT / kernel caches (only campaigns with KEEP_CACHES=1, for code inspection)
artifacts/<campaign>/   snapshot of the binaries a campaign ran (bin/gemm_bench.<flow>, build configs, build logs)
```

### 1. Sync the sources (local)

```bash
scripts/local/sync_to_server.sh monte_cimone            # dry run: what would change
scripts/local/sync_to_server.sh monte_cimone --apply    # transfer
scripts/local/sync_to_server.sh monte_cimone --apply --final   # refuses uncommitted changes
```

Only a whitelist is transferred (`CMakeLists.txt README.md cmake docs include kernels scripts src tests`),
never dotfiles (`.git`, `.idea`) or `targets.local.sh`; the transfer aborts if a whitelisted file contains
something that looks like a credential. The version goes along as `src/SOURCE_VERSION` (commit, describe,
dirty), the uncommitted changes as `src/SOURCE_PATCH`; the build info (and every result JSON) reads it.

### 2. Build and test all flows (server, compute node)

```bash
cd ~/SYCL_RISC_V_Project/GEMM_Benchmark
sbatch -p peak src/scripts/server/build.sbatch                  # all flows of the machine
sbatch -p peak src/scripts/server/build.sbatch acpp_omp_accel   # single flows
sbatch -p peak --export=ALL,GB_CLEAN=1 src/scripts/server/build.sbatch
sbatch -p peak --export=ALL,GB_STACK=llvm22 src/scripts/server/build.sbatch   # LLVM-22 software stack (see Flows)
```

Per flow: module load, CMake, build, `gemm_bench --list-devices`, `ctest`; logs in
`logs/build_<machine>_<flow>.log`, summary at the end of the job output (`logs/gemm-build_<job>.out`).
The job fails if any flow fails to build or has failing tests; a campaign that should run anyway is chained
with `--dependency=afterany:<build job>` (flows without a binary are skipped by the campaign).
Known test failures: stage `ref` on the PoCL flows (harness test only; see `docs/building.md`, Tests).

### 3. Run a campaign (server, compute node)

```bash
sbatch -p peak src/scripts/server/campaign.sbatch src/scripts/server/campaigns/smoke.sh
sbatch -p peak --export=ALL,STAGE=naive src/scripts/server/campaign.sbatch src/scripts/server/campaigns/stage_dev.sh
sbatch -p peak --nodelist=mc-peak-1 --time=02:00:00 --export=ALL,PART=s3 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/final.sh
```

`stage_dev.sh`: one process per point (development loop); takes `CAMPAIGN_VARIANTS` and `CAMPAIGN_FLOWS` from the
environment (e.g. `--export=ALL,STAGE=naive,CAMPAIGN_VARIANTS="base simd_j"`). `final.sh`: the paper configurations
per stage (`PART=s1 | s2 | s2slow | s3`), 5 processes per configuration, tag `final` (sorted into `data/final/`);
`CHECK=1` runs the same configurations once (tag `check`) as a check before the final campaign.

A campaign definition (`scripts/server/campaigns/*.sh`) lists tag, name, stages, kernel variants
(`VARIANTS`, default `base`), sizes, thread counts, flows, repetitions, the timeout per run and further
`gemm_bench` options; see the header of `campaign.sh`. A (stage, variant) a flow does not register is
recorded as UNSUPPORTED (exit code 4). `KEEP_CACHES=1` keeps the PoCL / ACpp caches of every run (incl. PoCL's intermediate
compiler files) under `caches/` for inspecting the generated code; such runs are not meant for measurements
(`s1_cache.sh`). Without it, every run compiles into a fresh temporary cache that is deleted afterwards. `PRIME=n`
runs every point n times unmeasured first and lets all its runs share one persistent cache (AdaptiveCpp adaptivity
level 2, `adapt2.sh`; `PRIME_FLOWS` limits it to some flows). Flows of the list that
are not built are skipped with a warning and listed in `campaign.json` (`flows_skipped`). Single runs:
`bash src/scripts/server/run_one.sh <flow> <threads> <out.json> -s naive --size 1000`.

### 4. Pull the results (local)

```bash
scripts/local/pull_results.sh monte_cimone            # dry run
scripts/local/pull_results.sh monte_cimone --apply    # all campaigns, or name single campaigns
scripts/local/pull_results.sh monte_cimone --apply --artifacts <campaign> ...   # + binaries / build logs / kept caches
scripts/local/pull_results.sh monte_cimone --apply --full        # walk finished campaigns again
```

Sorted by the campaign tag into the analysis directory: `data/dev/S1_naive|S2_interchange|S3_regblock|S4_packed/`,
`data/dev/<tag>/` (e.g. smoke) and `data/final/`; a target with `TARGET_DATA[<target>]=<name>` in
`targets.local.sh` (another machine, e.g. `ipvs_epyc1` -> `x86_epyc7742`) the same way below `data/<name>/` and
`artifacts/<name>/`. With `--artifacts`, the campaign's binary snapshot and kept caches
go to `artifacts/<campaign>/` (`bin/`, `logs/`, `caches/`), e.g. for disassembly later; `--artifacts` needs the campaign
names. A finished campaign is pulled once: after a complete pull, a marker (`.pull_complete`, `.pull_complete_artifacts`)
with the SHA-256 of the server's `campaign.json` is stored in the local copy, and later pulls read only that
`campaign.json` on the server and skip the campaign (running campaigns are walked every time; `--full` ignores the
markers). Nothing is ever deleted, the server is only read, and local files newer than the server's copy are kept.

## Flows and machines

| Flow | Module | Build | Run time |
|---|---|---|---|
| `acpp_omp_accel` | `acpp/88ae0ef_omp` | acpp, `omp.accelerated` | OpenMP, `OMP_PROC_BIND=close`, `OMP_PLACES=cores` |
| `acpp_omp_libonly` | `acpp/88ae0ef_omp` | acpp, `omp.library-only` | same |
| `acpp_generic` | `acpp/88ae0ef_omp` | acpp, `generic` (JIT) | same |
| `acpp_pocl` | `acpp/88ae0ef_omp_pocl` | acpp (OpenCL backend), `generic` | PoCL pthread, `POCL_AFFINITY=1` |
| `dpcpp_native` | `dpcpp/7.1.0_nativecpu` | DPC++ `native_cpu` (Vecz) | Native CPU pool (no pinning option) |
| `dpcpp_native_novecz` | `dpcpp/7.1.0_nativecpu` | DPC++ `native_cpu`, Vecz off | same |
| `dpcpp_pocl` | `dpcpp/7.1.0_nativecpu_pocl` | DPC++ `spir64` (JIT by PoCL) | PoCL pthread, `POCL_AFFINITY=1` |
| `omp_twin` | `llvm/21.1.8` | clang++, `SYCL_IMPL=none` | OpenMP, as above |
| `opencl_pocl` | `pocl/7.2_pthread` | clang++, `SYCL_IMPL=none_opencl` (OpenCL C kernels, JIT by PoCL) | PoCL pthread, `POCL_AFFINITY=1` |

Modules above = software stack `llvm21` (default). `GB_STACK=llvm22` (environment, e.g. `sbatch --export=ALL,GB_STACK=llvm22 ...`)
or `STACK=llvm22` in a campaign definition switches all flows to the LLVM-22 set: `acpp/f93989d_omp(_pocl)`,
`dpcpp/7.1.0_nativecpu_pocl_llvm22`, `llvm/22.1.8` (omp_twin), `pocl/7.2_llvm22_pthread`; `dpcpp/7.1.0_nativecpu` is the
same in both. The stacks build into separate directories (`build/<machine>/`, `build/<machine>_llvm22/`; logs
`build_<machine>[_llvm22]_<flow>.log`), so a campaign uses the binaries of its stack; `campaign.json` records `stack` and
`flow_modules`. A run whose loaded `llvm/` module is not the stack's ends with exit code 3 (ERROR).
Before the measurements, every campaign writes `toolchain/<flow>.txt` (`toolchain_record.sh`): modules, environment,
devices and the shared libraries a short probe run of the flow loads (libLLVM, libpocl, libomp, AdaptiveCpp, ...).
Check after pulling: `python3 analysis/check_toolchain.py <campaign dir> --require-record` (analysis directory).

Derived flows (`GB_DERIVED_FLOWS` in `flows.sh`): the binary and modules of a base flow plus extra run-time
environment variables (e.g. `[omp_twin_nobind]="omp_twin|OMP_PROC_BIND=false"`); they are not
built separately and their results are stored under the derived name. Fixes that need other compiler flags
are full flows with their own build (like `dpcpp_native_novecz`).

Every run is confined to the first t cores with `taskset`; JIT and kernel caches go to a fresh
temporary directory per run (the cold iteration always includes the kernel compilation).
Definitions: `scripts/server/flows.sh`. Machines (`scripts/server/machines/`): `peak` (SG2044), `blade`
(SG2042) and `epyc7742` (ipvs-epyc1, x86 comparison: socket 0 only, runs from a server-local scratch copy),
detected from the host name; a new machine = a new profile (partition, module tree, thread counts,
ISA flags, flow list).

### Machines with a scratch working copy (ipvs-epyc1)

The working copy lies on server-local scratch that cannot be mounted locally; the NAS benchmark directory
(`~/scripts/SYCL_RISC_V_Project/GEMM_Benchmark`) is the exchange point. The sources are synced to the NAS as usual
(`sync_to_server.sh`); jobs are submitted from the NAS directory with the `nas_*` wrappers, which copy the NAS sources to
scratch at the start of every job, run `build.sh` / `campaign.sh` there and copy back only build logs and campaign
results (`scripts/server/nas.sh`):

```bash
cd ~/scripts/SYCL_RISC_V_Project/GEMM_Benchmark
B=$(sbatch --parsable src/scripts/server/nas_build.sbatch [flow ...])
sbatch --dependency=afterany:$B src/scripts/server/nas_campaign.sbatch src/scripts/server/campaigns/smoke.sh
sbatch src/scripts/server/nas_export.sbatch [--artifacts] <campaign> ...   # export again / binaries + kept caches
```

All jobs take the node exclusively (one job at a time on the scratch copy). A campaign exports its results at the end
and 5 minutes before its walltime.
