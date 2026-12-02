# S3: unroll_t4x8 (opencl_pocl's best variant, 93.6 GF/s at N=1000) on all flows with row padding, so N=1024 is
# measured without the cache-set conflicts; t4x8 and rows_vec_j as references in the same campaign.
#   sbatch -p peak --time=02:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_unrollpad.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=unrollpad
STAGES="regblock"
VARIANTS="t4x8 unroll_t4x8 unroll_t8x4 rows_vec_j"
SIZES=("1000 1000 1000" "1024 1024 1024")
THREADS="node"
REPS=3
GEMM_ARGS=(--warmup 2 --reps 10 --ld-pad 8)
FLOWS="omp_twin acpp_omp_accel acpp_omp_libonly acpp_generic acpp_pocl dpcpp_native dpcpp_native_novecz dpcpp_pocl
       opencl_pocl"
RUN_TIMEOUT=600
