# Size sweep (first look, not final numbers): the best configuration of every flow so far (SG2044, S1 / S2 / S3) at other
# matrix sizes N = 500, 1000, 2000, 4000, 8000 (square), 64 threads. Question: do the results converge / do new effects
# appear at other sizes? One campaign per stage and size (repetitions and padding depend on the size):
#   N            500      1000    2000    4000            8000
#   --ld-pad     4        0       8       8               8        (odd number of 64-byte lines per row: 63, 125, 251, 501, 1001)
#   processes    2        2       2       1               1
#   iterations   cold + 2 warmup + 5 timed  (N <= 2000); cold + 3 timed (4000); cold + 2 timed (8000)
#   verification yes (all sizes up to 4000); N=8000: --no-verify (single-threaded host reference ~1e12 flops)
# STAGE (naive | interchange | regblock) and N from the environment, e.g.
#   for st in naive interchange regblock; do for n in 500 1000 2000 4000 8000; do
#     sbatch -p peak --time=06:00:00 --export=ALL,STAGE=$st,N=$n src/scripts/server/campaign.sbatch src/scripts/server/campaigns/sizes.sh
#   done; done
STAGE=${STAGE:-regblock}
N=${N:-1000}
case $N in
  500)  PAD=4; REPS=2; GEMM_ARGS=(--warmup 2 --reps 5) ;;
  1000) PAD=0; REPS=2; GEMM_ARGS=(--warmup 2 --reps 5) ;;
  2000) PAD=8; REPS=2; GEMM_ARGS=(--warmup 2 --reps 5) ;;
  4000) PAD=8; REPS=1; GEMM_ARGS=(--warmup 0 --reps 3) ;;
  8000) PAD=8; REPS=1; GEMM_ARGS=(--warmup 0 --reps 2 --no-verify) ;;
  *) echo "sizes.sh: N must be 500, 1000, 2000, 4000 or 8000" >&2; exit 1 ;;
esac
GEMM_ARGS+=(--ld-pad "$PAD")
# best configuration per flow (see GEMM_Benchmark_Analysis/plots/2026-12-05_stage_progress/progress.md)
case $STAGE in
  naive)
    CONFIGS=("omp_twin naive base" "acpp_omp_accel naive base" "acpp_omp_libonly naive base" "acpp_generic naive base"
             "acpp_pocl naive explicit_wg" "dpcpp_native naive explicit_wg" "dpcpp_native_novecz naive base"
             "dpcpp_pocl naive base" "opencl_pocl naive base") ;;
  interchange)
    CONFIGS=("omp_twin interchange base" "acpp_omp_accel interchange base" "acpp_omp_libonly interchange base"
             "acpp_generic interchange base" "acpp_pocl_noswap interchange explicit_wg" "dpcpp_native interchange base"
             "dpcpp_native_novecz interchange base" "dpcpp_pocl_noswap_wg16 interchange base"
             "opencl_pocl_noswap_wg16 interchange base") ;;
  regblock)
    CONFIGS=("omp_twin regblock cols_vec4n_ext_j" "acpp_omp_accel regblock cols_vec4n_ext_j"
             "acpp_omp_libonly regblock cols_vec4n_ext_j" "acpp_generic regblock cols_vec4n_ext_j"
             "acpp_pocl regblock cols_vec4n_ext_j" "dpcpp_native regblock cols_novk_unroll_t4x8"
             "dpcpp_native_novecz regblock cols_vec4n_j" "dpcpp_pocl_fma regblock cols_vec4n_j" "opencl_pocl regblock cols_vec4n_j") ;;
  *) echo "sizes.sh: STAGE must be naive, interchange or regblock" >&2; exit 1 ;;
esac
CAMPAIGN_TAG=sizes
CAMPAIGN_NAME=${STAGE}-n${N}
STAGES=$STAGE
SIZES=("$N $N $N")
THREADS="node"
RUN_TIMEOUT=3600
