# Result JSON (schema version 2)

Every run writes exactly one JSON document (to `--output FILE` or stdout), also when it fails after
the command line was parsed. Command line errors (exit code 2) produce no JSON.
Parts that were not reached are `null`. Non-finite numbers (inf, NaN) are written as `null`.

## Status and exit code

| `status` | Exit code | Meaning |
|---|---|---|
| `OK` | 0 | ran; verified, or verification disabled (`--no-verify`) |
| `VERIFY_FAIL` | 1 | ran; result does not match the host reference |
| `UNSUPPORTED` | 4 | the selected (stage, variant) is not registered in this build |
| `ERROR` | 3 | any other failure (allocation, SYCL exception, ...); message in `error` |

(Exit code 2: invalid command line, no JSON. Exit code 3 is also returned if the JSON cannot be written.)

## Fields

| Field | Content |
|---|---|
| `schema_version` | `2` (version 1: without `config.variant`, i.e. always the base kernels) |
| `status`, `error` | see above; `error` is `null` unless `UNSUPPORTED` / `ERROR` |
| `label` | `--label` text (empty if not given) |
| `timestamp` | local start time, ISO 8601 with UTC offset |
| `command_line` | full command line |
| `config` | `stage`, `variant` (`base` = apples-to-apples kernel, see `docs/variants.md`), `m`, `n`, `k`, `lda`, `ldb`, `ldc`, `ld_pad`, `require_alignment`, `arena_offset` (`--arena-offset` in bytes, null without it), `seed`, `warmup`, `reps`, `verify` |
| `build` | `sycl_impl`, `sycl_targets`, `sycl_extra_flags`, `arch_flags`, `effective_flags`, `cxx_flags`, `build_type`, `compiler` {`path`, `id`, `version`, `version_output`}, `cmake_version`, `git` {`commit`, `describe`, `dirty`}, `build_host` {`hostname`, `cpu`, `logical_cores`, `os`, `arch`}, `params` {`MR`, `NR`, `KC`, `MC`} |
| `host` | machine running the binary: `hostname`, `cpu_model`, `os`, `online_cpus`, `affinity` {`count`, `list`} |
| `env` | relevant environment variables (`OMP_*`, `GOMP_*`, `KMP_*`, `ACPP_*`, `HIPSYCL_*`, `POCL_*`, `SYCL_*`, `ONEAPI_*`, `UR_*`, `OCL_ICD*`, `TBB_*`, `LD_LIBRARY_PATH`, `LD_PRELOAD`) |
| `device` | `name`, `vendor`, `driver_version`, `device_version`, `platform_name`, `platform_version`, `max_compute_units` |
| `arena` | `alloc_kind`, `requested_alignment` (4096; 0 for the OpenCL reference: `clCreateBuffer` takes no alignment, the base is whatever the implementation returns), `requested_offset` (`--arena-offset`: the arena starts this many bytes past a page boundary inside an allocation one page larger, so every implementation gets the same base address mod 4096; null without it), `base_mod_page` (actual base address mod 4096; OpenCL: the address the kernels see), `alignment_honored` (`base_mod_page == requested_offset`, 0 without an offset; e.g. false with PoCL without an offset, which aligns to 128 bytes only — the run continues unless `--require-alignment`), `total_bytes`, `regions` {`A`, `B`, `C`, `workspace`: {`offset`, `bytes`}} (offsets relative to the base) |
| `timing` | `clock`, `flops` (2·M·N·K), `cold_s`, `warmup_s` [], `times_s` [] (timed iterations), `mean_s`, `min_s`, `max_s`, `gflops_mean`, `gflops_best` (from `min_s`) |
| `os_threads` | OS threads of the process after the timed iterations |
| `verify` | `performed`, `passed` (`null` if not performed), `entries_checked`, `max_abs_error`, `tolerance`, `failure` (first failure or `null`) |

All times are in seconds.

## Example (shortened)

```json
{
  "schema_version": 2,
  "status": "OK",
  "error": null,
  "label": "peak_s1",
  "timestamp": "2026-11-10T09:38:28+0100",
  "command_line": "./gemm_bench -s naive --size 1000 --label peak_s1 -o r.json",
  "config": { "stage": "naive", "variant": "base", "m": 1000, "n": 1000, "k": 1000, "lda": 1000, "ldb": 1000, "ldc": 1000,
              "ld_pad": 0, "require_alignment": false, "seed": 123, "warmup": 2, "reps": 10, "verify": true },
  "build": { "sycl_impl": "acpp", "sycl_targets": "omp.accelerated", "...": "..." },
  "host": { "hostname": "...", "cpu_model": "...", "os": "...", "online_cpus": 64,
            "affinity": { "count": 64, "list": "0-63" } },
  "env": { "ACPP_VISIBILITY_MASK": "omp", "OMP_NUM_THREADS": "64", "OMP_PLACES": "cores", "OMP_PROC_BIND": "close" },
  "device": { "name": "...", "platform_name": "...", "max_compute_units": 64, "...": "..." },
  "arena": { "alloc_kind": "sycl::aligned_alloc_device", "requested_alignment": 4096, "base_mod_page": 0,
             "alignment_honored": true, "total_bytes": 24010752,
             "regions": { "A": { "offset": 0, "bytes": 8000000 }, "...": "..." } },
  "timing": { "clock": "std::chrono::steady_clock", "flops": 2e9, "cold_s": 0.41,
              "warmup_s": [0.021, 0.020], "times_s": [0.020, 0.020, "..."],
              "mean_s": 0.0201, "min_s": 0.0199, "max_s": 0.0205, "gflops_mean": 99.5, "gflops_best": 100.5 },
  "os_threads": 65,
  "verify": { "performed": true, "passed": true, "entries_checked": 1000000, "max_abs_error": 1.1e-13,
              "tolerance": 1e-08, "failure": null }
}
```
