#!/usr/bin/env bash
# Toolchain record of one flow: what a run of this flow really uses, in the flow's exact run-time environment
# (modules, environment variables, devices, and the shared libraries the process loads). Called by campaign.sh once
# per flow before the measurements; checked by the analysis script check_toolchain.py.
#
#   bash src/scripts/server/toolchain_record.sh <flow> <out.txt>
#
# Probe run: gemm_bench -s naive --size 64 --warmup 0 --reps 1, one thread, with LD_DEBUG=libs; the dynamic linker's
# "calling init" lines list every shared library initialized in the process, including the ones opened at run time
# (OpenCL ICD -> libpocl -> libLLVM, AdaptiveCpp backends and JIT, Native CPU adapter). Only toolchain libraries are
# kept (LLVM, clang-cpp, PoCL, OpenCL loader, OpenMP runtimes, AdaptiveCpp, SYCL / UR, oneTBB, libstdc++).
# The probe runs without the machine's CPU confinement (one thread, no measurement). Exit code: the probe run's.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

[ $# -eq 2 ] || die "usage: $0 <flow> <out.txt>"
flow=$1 out=$2
flow_check "$flow"
base=$(flow_base "$flow")
bin=$GB_BUILD/$base/gemm_bench
[ -x "$bin" ] || die "$bin not built"
mkdir -p "$(dirname "$out")"
cache=$(mktemp -d "${TMPDIR:-/tmp}/gemm-toolchain.XXXXXX")
trap 'rm -rf "$cache"' EXIT

(
  flow_load "$flow"
  flow_run_env "$flow" 1 "$cache"
  echo "flow: $flow"
  echo "base_flow: $base"
  echo "stack: $GB_STACK"
  echo "machine: $GB_MACHINE"
  echo "host: $(hostname -s)"
  echo "date: $(date '+%Y-%m-%dT%H:%M:%S%z')"
  echo "binary: $bin"
  echo "modules: $(module -t list 2>&1 | awk 'NF && !/:$/ {print $1}' | tr '\n' ' ')"
  for v in OCL_ICD_VENDORS ONEAPI_DEVICE_SELECTOR ACPP_VISIBILITY_MASK POCL_DEVICES UR_ADAPTERS_FORCE_LOAD; do
    echo "env $v: ${!v:-}"
  done
  echo "env LD_LIBRARY_PATH: ${LD_LIBRARY_PATH:-}"
  echo "devices:"
  timeout 300 "$bin" --list-devices 2>&1 | sed 's/^/  /'
  timeout 300 env LD_DEBUG=libs "$bin" -s naive --size 64 --warmup 0 --reps 1 -q -o "$cache/probe.json" \
    > "$cache/probe.out" 2> "$cache/probe.err"
  rc=$?
  echo "probe_exit: $rc"
  echo "loaded_libraries:"
  grep -oE 'calling init: [^ ]+' "$cache/probe.err" | sed 's/^calling init: //' |
    grep -E '/lib(LLVM|clang-cpp|pocl|OpenCL|omp|gomp|iomp5|acpp|hipSYCL|rt-backend|llvm-to|sycl|ur_|tbb|stdc\+\+)[^/]*$' |
    sort -u | sed 's/^/  /'
  # PoCL / SYCL platform as the program reports it (same fields as in the result JSON)
  python3 - "$cache/probe.json" <<'EOF' 2>/dev/null || echo "probe_platform_version: (no probe result)"
import json, sys
d = json.load(open(sys.argv[1])).get("device") or {}
print("probe_platform_version:", d.get("platform_version", ""))
print("probe_device:", d.get("name", ""))
EOF
  exit $rc
) > "$out" 2>&1
