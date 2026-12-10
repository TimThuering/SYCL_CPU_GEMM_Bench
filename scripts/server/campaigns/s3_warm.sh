# x86 warm-up check (S3_generic): at N=1000 the OpenMP-based flows get faster over the timed iterations (16 threads:
# ~270 -> ~580 GF/s within 10 iterations of a few ms), acpp_generic starts at the end level (its cold iteration includes
# ~150 ms of JIT compilation). With 2 warm-up iterations the measurement window is shorter than this ramp. Same best
# configurations as sizes.sh (S2 and S3), only more warm-up iterations (one change). N from the environment
# (1000 unpadded, 500 --ld-pad 4 as in sizes.sh); N=2000 as control where no ramp was seen.
#   for n in 500 1000 2000; do sbatch --time=02:00:00 --export=ALL,N=$n src/scripts/server/nas_campaign.sbatch src/scripts/server/campaigns/s3_warm.sh; done
N=${N:-1000}
case $N in
  500)  PAD=4 ;;
  1000) PAD=0 ;;
  2000) PAD=8 ;;
  *) echo "s3_warm.sh: N must be 500, 1000 or 2000" >&2; exit 1 ;;
esac
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=warm-n${N}
CONFIGS=("omp_twin regblock cols_vec4n_ext_j" "acpp_omp_accel regblock cols_vec4n_ext_j"
         "acpp_omp_libonly regblock cols_vec4n_ext_j" "acpp_generic regblock cols_vec4n_ext_j"
         "acpp_pocl regblock cols_vec4n_ext_j" "dpcpp_native regblock cols_novk_unroll_t4x8"
         "dpcpp_native_novecz regblock cols_vec4n_j" "dpcpp_pocl_fma regblock cols_vec4n_j" "opencl_pocl regblock cols_vec4n_j"
         "omp_twin interchange base" "acpp_omp_accel interchange base" "acpp_generic interchange base"
         "acpp_pocl_noswap interchange explicit_wg" "dpcpp_native_novecz interchange base"
         "dpcpp_pocl_noswap_wg16 interchange base" "opencl_pocl_noswap_wg16 interchange base")
SIZES=("$N $N $N")
THREADS="16 node"
REPS=3
GEMM_ARGS=(--warmup 200 --reps 30 --ld-pad "$PAD")
RUN_TIMEOUT=1800
