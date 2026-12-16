# S3, sycl::marray instead of sycl::vec (llvm22 stack): cols_marray4n_j is cols_vec4n_j with sycl::marray<double, 4>
# (SYCL 2020 math array, a candidate successor of sycl::vec) and nothing else changed. Both implementations store marray as
# an element array with element-wise operator loops (as AdaptiveCpp's sycl::vec, which is scalarized: cols_vec4n_j 88-93
# GF/s in the ACpp OpenMP flows). Expectation: marray reaches the vec4n level only where LLVM's SLP vectorizer rebuilds the
# 4-wide vectors; DPC++ (sycl::vec = native vector type) may lose its 176-181. All SYCL flows with the vector variants
# (dpcpp_native: built without them). N=1000, 64 threads, S3 iteration counts of final.sh, 3 processes.
# CACHE=1: the same configurations once with kept JIT caches (code inspection of acpp_generic, acpp_pocl, dpcpp_pocl*;
# the AOT binaries are archived by every campaign), not for measurements.
#   sbatch -p peak --nodelist=mc-peak-1 --time=00:45:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_marray.sh
#   sbatch -p peak --nodelist=mc-peak-1 --time=00:20:00 --export=ALL,CACHE=1 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_marray.sh
CAMPAIGN_TAG=S3
STACK=llvm22
CONFIGS=()
for f in acpp_omp_accel acpp_omp_libonly acpp_generic acpp_pocl dpcpp_pocl dpcpp_pocl_fma dpcpp_native_novecz \
         dpcpp_native_novecz_fma; do
  CONFIGS+=("$f regblock cols_vec4n_j" "$f regblock cols_marray4n_j")
done
SIZES=("1000 1000 1000")
THREADS="node"
RUN_TIMEOUT=600
if [ "${CACHE:-0}" = 1 ]; then
  CAMPAIGN_NAME=marraycache
  REPS=1
  GEMM_ARGS=(--warmup 1 --reps 2)
  KEEP_CACHES=1
else
  CAMPAIGN_NAME=marray
  REPS=3
  GEMM_ARGS=(--warmup 50 --reps 50)
fi
