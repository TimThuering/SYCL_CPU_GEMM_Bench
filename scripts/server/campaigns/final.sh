# Final campaigns (paper numbers, SG2044, software stack llvm22): per stage the base configuration of every flow and
# the configurations that equalized it (S1 / S2 fixes, S3 intermediate steps and final tile). N=1000 unpadded,
# 64 threads, 5 processes per configuration; warm-up / timed iterations per stage (>= ~1 s of warm-up, S3 long enough
# for the Native CPU start phase, F-S3-32; S1 40 timed iterations: Native CPU alternates between two levels, F-S1-09).
# Results are sorted into data/final/ (tag "final").
# Options (environment):
#   PART    s1 | s2 | s2slow | s3 | s3native   (s2slow: the two PoCL interchange base runs at ~15 s per iteration,
#           F-S2-01, with few iterations; s2 has all other S2 configurations; s3native: scalar S3 tile with column
#           work-groups for the twin, the AdaptiveCpp flows and the Vecz flow, which cannot build the vector tile)
#   CHECK=1 check run before the final campaign: same configurations and iterations, 1 process, tag "check"
#           (data/dev/check/); compared with the LLVM-21 data by analysis/llvm22_check.py
# All parts on one node (--nodelist), the same node as the check runs:
#   sbatch -p peak --nodelist=mc-peak-1 --time=02:00:00 --export=ALL,PART=s1 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/final.sh
#   (likewise PART=s2, s2slow, s3; CHECK=1 for the check run, --time=00:30:00 is enough then)
#
# Runtime estimate (llvm22 check): S1 20 x ~5-12 s, S2 13 x ~5-15 s + 2 x ~2 min (one work-group, ~1.7 s per
# iteration), S2 slow 2 x ~2 min, S3 37 x ~5-25 s per process (incl. JIT and the host verification), i.e. ~15 min for
# the check, ~1.5 h for all parts with REPS=5 (S2 ~30 min, S3 ~25-40 min). S3 needs a build with the vec4n_j /
# vec4n_ext_j variants.
PART=${PART:-}
case $PART in
  s1)
    CONFIGS=("omp_twin naive base" "acpp_omp_accel naive base" "acpp_omp_libonly naive base" "acpp_generic naive base"
             "acpp_pocl naive base" "opencl_pocl naive base" "dpcpp_pocl naive base"
             "dpcpp_native naive base" "dpcpp_native_novecz naive base")
    # fix on every flow with work-groups: explicit work-group size (acpp_pocl: no bounds check -> PoCL loop swap;
    # dpcpp_native: Vecz runs; dpcpp_native_novecz: control without Vecz; other flows: expected neutral)
    for f in acpp_omp_accel acpp_omp_libonly acpp_generic acpp_pocl opencl_pocl dpcpp_pocl dpcpp_native \
             dpcpp_native_novecz; do
      CONFIGS+=("$f naive explicit_wg")
    done
    # mechanism controls: PoCL without the loop swap (back to the loop-based level), loop swap without vectorization
    CONFIGS+=("opencl_pocl_noswap naive base" "acpp_pocl_noswap naive explicit_wg" "opencl_pocl_novec naive base")
    GEMM_ARGS=(--warmup 10 --reps 40) ;;
  s2)
    CONFIGS=("omp_twin interchange base" "acpp_omp_accel interchange base" "acpp_omp_libonly interchange base"
             "acpp_generic interchange base" "acpp_pocl interchange base"
             "dpcpp_native interchange base" "dpcpp_native_novecz interchange base"
             # fix of the three PoCL paths: no loop swap + explicit work-group size (F-S2-01)
             "acpp_pocl_noswap interchange explicit_wg" "opencl_pocl_noswap interchange explicit_wg"
             "dpcpp_pocl_noswap interchange explicit_wg"
             # intermediate steps of the PoCL fix, one mechanism at a time: explicit work-group size with the loop
             # swap (acpp_pocl: no bounds check, so the swap happens, F-S2-02), and no loop swap with PoCL's own
             # single work-group (one thread, ~1.7 s per iteration)
             "acpp_pocl interchange explicit_wg" "opencl_pocl interchange explicit_wg"
             "dpcpp_pocl interchange explicit_wg"
             "opencl_pocl_noswap interchange base" "dpcpp_pocl_noswap interchange base")
    GEMM_ARGS=(--warmup 20 --reps 40) ;;
  s2slow)
    CONFIGS=("opencl_pocl interchange base" "dpcpp_pocl interchange base")
    GEMM_ARGS=(--warmup 1 --reps 3) ;;
  s3)
    # per flow: base -> width-4 vector tile in the language's standard type (vec4n_j) -> column work-groups (cols_)
    # -> flow-specific fix (vector extension for AdaptiveCpp and the twin, -ffp-contract=fast for DPC++); every tile
    # with and without the column work-groups. dpcpp_native (Vecz) has no vector tile (device ISA without V): base only.
    CONFIGS=("omp_twin regblock base" "omp_twin regblock vec4n_ext_j" "omp_twin regblock cols_vec4n_ext_j")
    for f in acpp_omp_accel acpp_omp_libonly acpp_generic acpp_pocl; do
      CONFIGS+=("$f regblock base" "$f regblock vec4n_j" "$f regblock cols_vec4n_j"
                "$f regblock vec4n_ext_j" "$f regblock cols_vec4n_ext_j")
    done
    CONFIGS+=("opencl_pocl regblock base" "opencl_pocl regblock vec4n_j" "opencl_pocl regblock cols_vec4n_j")
    for f in dpcpp_pocl dpcpp_native_novecz; do
      CONFIGS+=("$f regblock base" "$f regblock vec4n_j" "$f regblock cols_vec4n_j"
                "${f}_fma regblock vec4n_j" "${f}_fma regblock cols_vec4n_j")
    done
    CONFIGS+=("dpcpp_native regblock base")
    GEMM_ARGS=(--warmup 50 --reps 50) ;;
  s3native)
    # scalar base tile with the final traversal (column work-groups): the step between base and the vector tile for
    # the twin, the AdaptiveCpp flows and dpcpp_native (Vecz, device ISA without V: no vector tile); plus the Vecz
    # flow's best scalar tile
    CONFIGS=("dpcpp_native regblock cols_t4x8" "omp_twin regblock cols_t4x8"
             "dpcpp_native regblock fc_cols_novk_unroll_t4x8")
    for f in acpp_omp_accel acpp_omp_libonly acpp_generic acpp_pocl; do
      CONFIGS+=("$f regblock cols_t4x8")
    done
    GEMM_ARGS=(--warmup 50 --reps 50) ;;
  *) echo "final.sh: PART must be s1, s2, s2slow, s3 or s3native (got '$PART')" >&2; exit 1 ;;
esac
# Same arena placement in every flow: page-aligned, also with PoCL's 128-byte aligned allocations (F-S3-51); a run
# whose placement is not honored aborts
GEMM_ARGS+=(--arena-offset 0 --require-alignment)
STACK=llvm22
SIZES=("1000 1000 1000")
THREADS="node"
if [ "${CHECK:-0}" = 1 ]; then
  CAMPAIGN_TAG=check; REPS=1
else
  CAMPAIGN_TAG=final; REPS=5
fi
CAMPAIGN_NAME=$PART
# slowest run: PoCL interchange base, ~5 iterations of ~15 s plus the cold iteration
RUN_TIMEOUT=900
