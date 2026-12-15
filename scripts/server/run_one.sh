#!/usr/bin/env bash
# One benchmark run of one flow: loads the flow's modules, sets its run-time environment for t threads,
# confines the process to the first t cores (machine profile: taskset, or a Slurm job step on ipvs-epyc1) and calls
# gemm_bench.
#
#   bash src/scripts/server/run_one.sh <flow> <threads> <out.json> [gemm_bench options ...]
#   e.g. run_one.sh acpp_omp_accel 64 /tmp/r.json -s naive --size 1000
#
# The flow name is passed as --label. JIT / kernel caches go to a fresh temporary directory, so the
# cold iteration always includes the kernel compilation; it is deleted afterwards.
# GB_KEEP_CACHE=<dir> (opt-in, for inspecting the generated code; not for measurements): the caches go to <dir>
# (must not exist yet, so it is fresh as well) and are kept; PoCL also keeps its intermediate compiler files
# (POCL_LEAVE_KERNEL_COMPILER_TEMP_FILES=1: parallel.bc etc.).
# GB_CACHE_DIR=<dir> (opt-in, for priming: campaign.sh PRIME): persistent caches, shared by consecutive runs of the
# same configuration; <dir> is created if missing, reused if present and kept (AdaptiveCpp's appdb then sees the
# earlier runs, as needed by adaptivity level 2). Exclusive with GB_KEEP_CACHE.
# Exit code = the one of gemm_bench
# (0 OK, 1 VERIFY_FAIL, 2 usage, 3 ERROR, 4 UNSUPPORTED; 124 timeout, GB_RUN_TIMEOUT seconds, default 3600).
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

[ $# -ge 3 ] || die "usage: $0 <flow> <threads> <out.json> [gemm_bench options ...]"
flow=$1 threads=$2 out=$3; shift 3
flow_check "$flow"
bin=$GB_BUILD/$(flow_base "$flow")/gemm_bench   # derived flows use the base flow's build
[ -x "$bin" ] || die "$bin not built (src/scripts/server/build.sh $(flow_base "$flow"))"
mkdir -p "$(dirname "$out")"

keep=${GB_KEEP_CACHE:-}
persist=${GB_CACHE_DIR:-}
[ -z "$keep" ] || [ -z "$persist" ] || die "GB_KEEP_CACHE and GB_CACHE_DIR are exclusive"
if [ -n "$keep" ]; then
  [ ! -e "$keep" ] || die "GB_KEEP_CACHE=$keep exists already (must be a new directory)"
  mkdir -p "$keep" || die "cannot create $keep"
  cache=$keep
elif [ -n "$persist" ]; then
  mkdir -p "$persist" || die "cannot create $persist"
  cache=$persist
else
  cache=$(mktemp -d "${TMPDIR:-/tmp}/gemm-cache.XXXXXX")
  trap 'rm -rf "$cache"' EXIT
fi
(
  flow_load "$flow"
  flow_run_env "$flow" "$threads" "$cache"
  if [ -n "$keep" ]; then export POCL_LEAVE_KERNEL_COMPILER_TEMP_FILES=1; fi
  # CPU confinement of the machine profile (default: taskset to the first t cores, see env.sh)
  gb_launcher "$threads" || { echo "error: no CPU set for $threads threads on $GB_MACHINE" >&2; exit 3; }
  # SIGTERM at the timeout, SIGKILL 60 s later if the process does not end
  exec timeout --kill-after=60 "${GB_RUN_TIMEOUT:-3600}" "${GB_LAUNCH[@]}" \
       "$bin" "$@" --label "$flow" -q -o "$out"
)
