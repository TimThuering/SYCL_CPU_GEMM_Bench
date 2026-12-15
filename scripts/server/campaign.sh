#!/usr/bin/env bash
# Runs a campaign: all combinations of a campaign definition, one gemm_bench process per combination.
#
#   bash src/scripts/server/campaign.sh <definition>     (e.g. src/scripts/server/campaigns/smoke.sh)
#
# A definition is a bash file that sets:
#   CAMPAIGN_TAG    S1 | S2 | S3 | S4 | final | smoke | ...  (sorting key of pull_results.sh)
#   CAMPAIGN_NAME   short name, e.g. dev1
#   STAGES          e.g. "naive"
#   VARIANTS        optional, kernel variants (default "base"); a (stage, variant) a flow does not register
#                   ends as UNSUPPORTED (exit code 4) and is recorded like any other run
#   SIZES           array of "M N K", e.g. ("1000 1000 1000" "1024 1024 1024")
#   THREADS         e.g. "1 node"  (numbers, or node / socket from the machine profile)
#   FLOWS           optional, default: all flows of the machine profile; flows without a built binary
#                   are skipped with a warning (campaign.json: flows_skipped)
#   REPS            optional, process repetitions per combination (default 1)
#   GEMM_ARGS       optional array of further gemm_bench options, e.g. (--warmup 2 --reps 10)
#   KEEP_CACHES     optional, 1 = keep the JIT / kernel caches of every run (for code inspection, not for
#                   measurements) in $GB_ROOT/caches/<campaign>/<flow>/<run>/ (outside results/); default 0
#   CONFIGS         optional array of single configurations "flow stage variant" (e.g. the best configuration per
#                   flow); replaces the product STAGES x VARIANTS x FLOWS (STAGES / VARIANTS / FLOWS are then derived
#                   from it); run for every size, thread count and repetition
#   STACK           optional, software stack llvm21 | llvm22 (env.sh; default: GB_STACK of the environment, else
#                   llvm21); selects the modules and the build directory of all flows; a GB_STACK in the
#                   environment that differs is an error
#   RUN_TIMEOUT     optional, seconds per run (default 3600); a run that exceeds it is killed, recorded
#                   with exit code 124 (no JSON) and the campaign continues with the next run. Keep
#                   (number of runs that may hit it) x RUN_TIMEOUT well below the job's walltime: a job
#                   killed by Slurm loses all remaining runs (stages are the outer loop).
#   PRIME           optional, number of priming runs per point (default 0): before the first measured run of a
#                   (flow, stage, variant, size, threads) point, PRIME unmeasured runs with the same options fill a
#                   persistent cache directory $GB_ROOT/caches/<campaign>/prime/<flow>/<point>/ (run_one.sh
#                   GB_CACHE_DIR), which all repetitions of that point then reuse (for AdaptiveCpp adaptivity level 2,
#                   which needs earlier application runs in its appdb); priming results in prime/<host>/<flow>/,
#                   listed in prime.tsv. Not together with KEEP_CACHES
#   PRIME_FLOWS     optional, the flows that are primed (default: all flows of the campaign); the others run with
#                   fresh caches as usual
#
# Output: $GB_ROOT/results/<date>_<tag>_<name>/
#   <host>/<flow>/<stage>.<variant>_m<M>_n<N>_k<K>_t<threads>_r<rep>.json
#   campaign.json (definition, job, node, software stack + modules per flow, source version, exit code counts),
#   toolchain/<flow>.txt (toolchain_record.sh: modules, environment, devices and the shared libraries a probe run of
#   the flow loads; written before the measurements, checked by analysis/check_toolchain.py), runs.tsv, definition copy,
#   SOURCE_VERSION / SOURCE_PATCH copies
# Snapshot of what the runs execute (the next clean build overwrites build/):
#   $GB_ROOT/artifacts/<campaign>/bin/gemm_bench.<flow> + build_config.<flow>.hpp, logs/build_<machine>_<flow>.log,
#   SOURCE_VERSION (one entry per built base flow; derived flows use their base flow's binary)
# Order: repetition > stage > variant > size > threads > flow (flows innermost, so slow drifts spread over all
# flows); with CONFIGS: repetition > size > threads > configuration (in the order given).
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

[ $# -eq 1 ] || die "usage: $0 <definition>"
def=$(realpath "$1"); [ -f "$def" ] || die "no definition $1"
FLOWS=$GB_FLOWS; REPS=1; GEMM_ARGS=(); SIZES=(); STAGES=""; VARIANTS="base"; THREADS=""; CAMPAIGN_TAG=""; CAMPAIGN_NAME=""
RUN_TIMEOUT=3600; KEEP_CACHES=0; CONFIGS=(); STACK=""; PRIME=0; PRIME_FLOWS=""
# shellcheck source=/dev/null
source "$def"
# Software stack of the definition (exported: run_one.sh reads GB_STACK)
if [ -n "$STACK" ]; then
  [ -z "$GB_STACK_FROM_ENV" ] || [ "$GB_STACK_FROM_ENV" = "$STACK" ] ||
    die "$def: STACK=$STACK, but GB_STACK=$GB_STACK_FROM_ENV in the environment"
  gb_set_stack "$STACK"
fi
# Definitions may spread lists over several lines: one line each (campaign.json, runs.tsv)
STAGES=$(echo $STAGES); VARIANTS=$(echo $VARIANTS); FLOWS=$(echo $FLOWS)
# Single configurations instead of the product: the lists only for checks and campaign.json (first occurrence order)
uniq_words() { local w out=" "; for w in "$@"; do case "$out" in *" $w "*) ;; *) out+="$w " ;; esac; done; echo $out; }
if [ ${#CONFIGS[@]} -gt 0 ]; then
  cf=(); cs=(); cv=()
  for c in "${CONFIGS[@]}"; do
    read -r cf_f cf_s cf_v cf_rest <<< "$c"
    [ -n "$cf_v" ] && [ -z "$cf_rest" ] || die "invalid CONFIGS entry '$c' (expected \"flow stage variant\")"
    cf+=("$cf_f"); cs+=("$cf_s"); cv+=("$cf_v")
  done
  FLOWS=$(uniq_words "${cf[@]}"); STAGES=$(uniq_words "${cs[@]}"); VARIANTS=$(uniq_words "${cv[@]}")
fi
[ -n "$CAMPAIGN_TAG" ] && [ -n "$CAMPAIGN_NAME" ] || die "$def: CAMPAIGN_TAG and CAMPAIGN_NAME required"
[ -n "$STAGES" ] && [ ${#SIZES[@]} -gt 0 ] && [ -n "$THREADS" ] || die "$def: STAGES, SIZES and THREADS required"
[[ $CAMPAIGN_TAG$CAMPAIGN_NAME != *_* ]] || die "CAMPAIGN_TAG / CAMPAIGN_NAME must not contain '_'"
[[ $RUN_TIMEOUT =~ ^[1-9][0-9]*$ ]] || die "RUN_TIMEOUT must be a positive number of seconds"
for v in $VARIANTS; do [[ $v =~ ^[a-z0-9_]{1,32}$ ]] || die "invalid variant name '$v'"; done
[ -n "$VARIANTS" ] || die "VARIANTS must not be empty"
[[ $PRIME =~ ^[0-9]+$ ]] || die "PRIME must be a number of runs"
[ "$PRIME" = 0 ] || [ "$KEEP_CACHES" != 1 ] || die "PRIME and KEEP_CACHES are exclusive"
PRIME_FLOWS=$(echo ${PRIME_FLOWS:-$FLOWS})
for f in $PRIME_FLOWS; do case " $FLOWS " in *" $f "*) ;; *) die "PRIME_FLOWS: $f is not a flow of the campaign" ;; esac; done
export GB_RUN_TIMEOUT=$RUN_TIMEOUT   # read by run_one.sh
# Flows without a binary (e.g. failed configure) are skipped, so one broken flow does not cost the others
built=""; FLOWS_SKIPPED=""
for f in $FLOWS; do
  flow_check "$f"
  bin=$GB_BUILD/$(flow_base "$f")/gemm_bench   # derived flows use the base flow's build
  if [ -x "$bin" ]; then built+="${built:+ }$f"
  else FLOWS_SKIPPED+="${FLOWS_SKIPPED:+ }$f"; log "warning: flow $f not built ($bin), skipped"; fi
done
[ -n "$built" ] || die "none of the flows is built: $FLOWS"
FLOWS=$built

threads_list=()
for t in $THREADS; do
  case $t in node) threads_list+=("$GB_THREADS_NODE") ;; socket) threads_list+=("$GB_THREADS_SOCKET") ;; *) threads_list+=("$t") ;; esac
done

name=$(date +%F)_${CAMPAIGN_TAG}_$CAMPAIGN_NAME
cdir=$GB_RESULTS/$name; i=2
while [ -e "$cdir" ]; do cdir=$GB_RESULTS/${name}-$i; i=$((i + 1)); done
name=$(basename "$cdir")
host=$(hostname -s)
mkdir -p "$cdir/$host"
cp "$def" "$cdir/definition.sh"
for f in SOURCE_VERSION SOURCE_PATCH; do [ -f "$GB_SRC/$f" ] && cp "$GB_SRC/$f" "$cdir/"; done

# Snapshot of the binaries, their build configuration and build logs (for later disassembly)
art=$GB_ROOT/artifacts/$name
mkdir -p "$art/bin" "$art/logs"
for f in SOURCE_VERSION SOURCE_PATCH; do [ -f "$GB_SRC/$f" ] && cp -p "$GB_SRC/$f" "$art/"; done
for f in $FLOWS; do
  b=$(flow_base "$f")
  [ -f "$art/bin/gemm_bench.$b" ] && continue
  cp -p "$GB_BUILD/$b/gemm_bench" "$art/bin/gemm_bench.$b"
  if [ -f "$GB_BUILD/$b/generated/build_config.hpp" ]; then cp -p "$GB_BUILD/$b/generated/build_config.hpp" "$art/bin/build_config.$b.hpp"; fi
  if [ -f "$GB_LOGS/build_${GB_BUILD_TAG}_$b.log" ]; then cp -p "$GB_LOGS/build_${GB_BUILD_TAG}_$b.log" "$art/logs/"; fi
done
printf 'flow\tstage\tvariant\tm\tn\tk\tthreads\trep\texit_code\tfile\n' > "$cdir/runs.tsv"
if [ "$PRIME" -gt 0 ]; then printf 'flow\tstage\tvariant\tm\tn\tk\tthreads\tprime\texit_code\tfile\n' > "$cdir/prime.tsv"; fi

json_str() { printf '"%s"' "$(printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g')"; }
write_campaign_json() {  # <end time or empty>
  {
    echo "{"
    echo "  \"name\": $(json_str "$name"),"
    echo "  \"tag\": $(json_str "$CAMPAIGN_TAG"),"
    echo "  \"machine\": $(json_str "$GB_MACHINE"),"
    echo "  \"stack\": $(json_str "$GB_STACK"),"
    echo "  \"flow_modules\": {$(for f in $FLOWS; do printf '"%s": %s, ' "$f" "$(json_str "$(flow_modules "$f")")"; done | sed 's/, $//')},"
    echo "  \"host\": $(json_str "$host"),"
    echo "  \"slurm_job_id\": $(json_str "${SLURM_JOB_ID:-}"),"
    echo "  \"start\": $(json_str "$start"),"
    echo "  \"end\": $([ -n "$1" ] && json_str "$1" || echo null),"
    echo "  \"flows\": $(json_str "$FLOWS"),"
    echo "  \"flows_skipped\": $(json_str "$FLOWS_SKIPPED"),"
    echo "  \"stages\": $(json_str "$STAGES"),"
    echo "  \"variants\": $(json_str "$VARIANTS"),"
    echo "  \"sizes\": $(json_str "${SIZES[*]}"),"
    echo "  \"threads\": $(json_str "${threads_list[*]}"),"
    echo "  \"reps\": $REPS,"
    echo "  \"run_timeout_s\": $RUN_TIMEOUT,"
    echo "  \"keep_caches\": $([ "$KEEP_CACHES" = 1 ] && echo true || echo false),"
    echo "  \"prime\": $PRIME,"
    echo "  \"prime_flows\": $(json_str "$([ "$PRIME" -gt 0 ] && echo "$PRIME_FLOWS")"),"
    echo "  \"artifacts\": $(json_str "artifacts/$name"),"
    echo "  \"gemm_args\": $(json_str "${GEMM_ARGS[*]}"),"
    echo "  \"source_version\": $(json_str "$(tr '\n' ' ' < "$GB_SRC/SOURCE_VERSION" 2>/dev/null)"),"
    echo "  \"exit_codes\": {$(for c in "${!COUNT[@]}"; do printf '"%s": %s, ' "$c" "${COUNT[$c]}"; done | sed 's/, $//')}"
    echo "}"
  } > "$cdir/campaign.json"
}

declare -A COUNT
start=$(date '+%Y-%m-%dT%H:%M:%S%z')
write_campaign_json ""
# Toolchain record per flow, in the flow's run-time environment (a short probe run, before the measurements)
mkdir -p "$cdir/toolchain"
for f in $FLOWS; do
  bash "$GB_SERVER_DIR/toolchain_record.sh" "$f" "$cdir/toolchain/$f.txt"
  log "toolchain record $f: exit $? -> toolchain/$f.txt"
done
# One run (flow, stage, variant, size m nn k, threads, repetition)
run_point() {  # <flow> <stage> <variant> <m> <n> <k> <threads> <rep>
  local f=$1 stage=$2 variant=$3 m=$4 nn=$5 k=$6 t=$7 rep=$8 rel keep rc point persist p prel
  n=$((n + 1))
  point=${stage}.${variant}_m${m}_n${nn}_k${k}_t${t}
  rel=$host/$f/${point}_r${rep}.json
  keep=""
  if [ "$KEEP_CACHES" = 1 ]; then keep=$GB_ROOT/caches/$name/$f/$(basename "$rel" .json); fi
  persist=""
  if [ "$PRIME" -gt 0 ] && [[ " $PRIME_FLOWS " == *" $f "* ]]; then
    persist=$GB_ROOT/caches/$name/prime/$f/$point
    # priming once per point, before its first measured run
    if [ ! -e "$persist" ]; then
      for ((p = 0; p < PRIME; p++)); do
        prel=prime/$host/$f/${point}_p${p}.json
        GB_CACHE_DIR=$persist bash "$GB_SERVER_DIR/run_one.sh" "$f" "$t" "$cdir/$prel" \
             -s "$stage" --variant "$variant" -m "$m" -n "$nn" -k "$k" "${GEMM_ARGS[@]}" 2>> "$cdir/stderr.log"
        rc=$?
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$f" "$stage" "$variant" "$m" "$nn" "$k" "$t" "$p" "$rc" "$prel" >> "$cdir/prime.tsv"
        log "  priming $((p + 1))/$PRIME $f $stage/$variant ${m}x${nn}x${k} t=$t -> exit $rc"
      done
    fi
  fi
  GB_KEEP_CACHE=$keep GB_CACHE_DIR=$persist bash "$GB_SERVER_DIR/run_one.sh" "$f" "$t" "$cdir/$rel" \
       -s "$stage" --variant "$variant" -m "$m" -n "$nn" -k "$k" "${GEMM_ARGS[@]}" 2>> "$cdir/stderr.log"
  rc=$?
  COUNT[$rc]=$(( ${COUNT[$rc]:-0} + 1 ))
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$f" "$stage" "$variant" "$m" "$nn" "$k" "$t" "$rep" "$rc" "$rel" >> "$cdir/runs.tsv"
  log "[$n/$total] $f $stage/$variant ${m}x${nn}x${k} t=$t r=$rep -> exit $rc"
}

if [ ${#CONFIGS[@]} -gt 0 ]; then
  # configurations whose flow is not built are skipped (as flows in the product)
  run_configs=()
  for c in "${CONFIGS[@]}"; do
    read -r cf_f cf_s cf_v <<< "$c"
    case " $FLOWS " in *" $cf_f "*) run_configs+=("$cf_f $cf_s $cf_v") ;; esac
  done
  total=$(( REPS * ${#SIZES[@]} * ${#threads_list[@]} * ${#run_configs[@]} ))
else
  total=$(( REPS * $(wc -w <<< "$STAGES") * $(wc -w <<< "$VARIANTS") * ${#SIZES[@]} * ${#threads_list[@]} * $(wc -w <<< "$FLOWS") ))
fi
log "campaign $name on $host, software stack $GB_STACK: $total runs (timeout per run ${RUN_TIMEOUT} s) -> $cdir"

n=0
for ((rep = 0; rep < REPS; rep++)); do
  if [ ${#CONFIGS[@]} -gt 0 ]; then
    for size in "${SIZES[@]}"; do
      read -r m nn k <<< "$size"
      for t in "${threads_list[@]}"; do
        for c in "${run_configs[@]}"; do
          read -r cf_f cf_s cf_v <<< "$c"
          run_point "$cf_f" "$cf_s" "$cf_v" "$m" "$nn" "$k" "$t" "$rep"
        done
      done
    done
    continue
  fi
  for stage in $STAGES; do
    for variant in $VARIANTS; do
      for size in "${SIZES[@]}"; do
        read -r m nn k <<< "$size"
        for t in "${threads_list[@]}"; do
          for f in $FLOWS; do
            run_point "$f" "$stage" "$variant" "$m" "$nn" "$k" "$t" "$rep"
          done
        done
      done
    done
  done
done

write_campaign_json "$(date '+%Y-%m-%dT%H:%M:%S%z')"
echo
echo "campaign $name done; exit codes (0 OK, 1 VERIFY_FAIL, 3 ERROR, 4 UNSUPPORTED, 124 timeout):"
for c in $(printf '%s\n' "${!COUNT[@]}" | sort -n); do echo "  $c: ${COUNT[$c]}"; done
