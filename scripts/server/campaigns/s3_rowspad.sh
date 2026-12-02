# S3 Phase B: traversal (rows_*) at N=1024 with row padding (no cache-set conflicts), where the tile variants reached
# 46 (unpadded) and up to 82 GF/s (padded, static chunks in sync). Does rows_vec_j bring every flow there?
#   sbatch -p peak --time=02:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_rowspad.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=rowspad
STAGES="regblock"
VARIANTS="t4x8 rows_t4x8 vec_j rows_vec_j"
SIZES=("1000 1000 1000" "1024 1024 1024")
THREADS="node"
REPS=3
GEMM_ARGS=(--warmup 2 --reps 10 --ld-pad 8)
FLOWS="omp_twin acpp_omp_accel acpp_omp_libonly acpp_generic acpp_pocl dpcpp_native dpcpp_native_novecz dpcpp_pocl
       opencl_pocl"
RUN_TIMEOUT=600
