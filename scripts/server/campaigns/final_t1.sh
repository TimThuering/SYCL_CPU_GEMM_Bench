# Final single-core campaigns (paper numbers, SG2044, software stack llvm22): the base and the final configuration of
# every flow in S1, S2 and S3 at one thread (taskset to core 0 plus the flow's own thread setting, flows.sh), N=1000
# unpadded, 5 processes per configuration (3 were too few for the per-process levels of PoCL S1, F-S1-13). Counterpart
# of the 64-thread finals (final.sh); the configurations are the first and the last step of each flow in the paper
# figures. At one thread there are no thread start phases or work-group count effects, so few iterations are enough
# (iterations take seconds, not milliseconds).
# Results are sorted into data/final/ (tag "final").
# Options (environment):
#   PART    s1 | s2 | s2slow | s3   (s2slow: the two PoCL interchange base runs, one work-group, ~16 s per iteration)
#   PILOT=1 all four parts in one campaign, 1 process, cold + 1 timed iteration, tag "check": checks the thread limit
#           (result JSON: host.affinity, device.max_compute_units, os_threads) and the iteration times of every
#           configuration before the long runs
#   sbatch -p peak --nodelist=mc-peak-1 --time=04:00:00 --export=ALL,PART=s1 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/final_t1.sh
#   sbatch -p peak --nodelist=mc-peak-1 --time=01:00:00 --export=ALL,PILOT=1 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/final_t1.sh
#
# Runtime (llvm22, measured with 3 processes on 2026-12-21 / 22: S1 28 min, S2 10, S2 slow 8, S3 29): ~2 h for all parts
# with REPS=5, ~15 min for the pilot.
s1=("omp_twin naive base" "acpp_omp_accel naive base" "acpp_omp_libonly naive base" "acpp_generic naive base"
    "acpp_pocl naive base" "opencl_pocl naive base" "dpcpp_pocl naive base"
    "dpcpp_native naive base" "dpcpp_native_novecz naive base"
    "acpp_pocl naive explicit_wg" "dpcpp_native naive explicit_wg")
s2=("omp_twin interchange base" "acpp_omp_accel interchange base" "acpp_omp_libonly interchange base"
    "acpp_generic interchange base" "acpp_pocl interchange base"
    "dpcpp_native interchange base" "dpcpp_native_novecz interchange base"
    "acpp_pocl_noswap interchange explicit_wg" "opencl_pocl_noswap interchange explicit_wg"
    "dpcpp_pocl_noswap interchange explicit_wg")
s2slow=("opencl_pocl interchange base" "dpcpp_pocl interchange base")
s3=()
for f in omp_twin acpp_omp_accel acpp_omp_libonly acpp_generic acpp_pocl opencl_pocl dpcpp_pocl dpcpp_native \
         dpcpp_native_novecz; do
  s3+=("$f regblock base")
done
s3+=("omp_twin regblock cols_vec4n_ext_j" "acpp_omp_accel regblock cols_vec4n_ext_j"
     "acpp_omp_libonly regblock cols_vec4n_ext_j" "acpp_generic regblock cols_vec4n_ext_j"
     "acpp_pocl regblock cols_vec4n_ext_j" "opencl_pocl regblock vec4n_j" "dpcpp_pocl_fma regblock vec4n_j"
     "dpcpp_native_novecz_fma regblock cols_vec4n_j" "dpcpp_native regblock cols_t4x8")
# Vecz flow: both candidates for its last S3 step (scalar tile; equal in steady state at 64 threads, F-S3-49)
s3+=("dpcpp_native regblock fc_cols_novk_unroll_t4x8")
if [ "${PILOT:-0}" = 1 ]; then
  CONFIGS=("${s1[@]}" "${s2[@]}" "${s2slow[@]}" "${s3[@]}")
  GEMM_ARGS=(--warmup 0 --reps 1)
  CAMPAIGN_TAG=check; CAMPAIGN_NAME=t1pilot; REPS=1
else
  PART=${PART:-}
  case $PART in
    s1)     CONFIGS=("${s1[@]}");     GEMM_ARGS=(--warmup 1 --reps 3) ;;
    s2)     CONFIGS=("${s2[@]}");     GEMM_ARGS=(--warmup 2 --reps 5) ;;
    s2slow) CONFIGS=("${s2slow[@]}"); GEMM_ARGS=(--warmup 1 --reps 3) ;;
    s3)     CONFIGS=("${s3[@]}");     GEMM_ARGS=(--warmup 2 --reps 5) ;;
    *) echo "final_t1.sh: PART must be s1, s2, s2slow or s3, or PILOT=1 (got '$PART')" >&2; exit 1 ;;
  esac
  CAMPAIGN_TAG=final; CAMPAIGN_NAME=t1$PART; REPS=5
fi
# Same arena placement in every flow: page-aligned, also with PoCL's 128-byte aligned allocations (F-S3-51; at one
# core worth ~2.5 % in S3); a run whose placement is not honored aborts
GEMM_ARGS+=(--arena-offset 0 --require-alignment)
STACK=llvm22
SIZES=("1000 1000 1000")
THREADS="1"
# slowest run: PoCL interchange base at one thread, cold + 4 iterations of ~16 s
RUN_TIMEOUT=900
