# S3 measurement: regblock base kernel and its tile-size / vector variants on all flows, plus the PoCL flows without
# loop swap (does PoCL's swap move the accumulators of every work-item into its context memory, as in S1 / S2?).
# Needs a build with the regblock variants (else UNSUPPORTED). dpcpp_native is built without the vec_j* variants.
#   sbatch -p peak --time=04:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_tiles.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=tiles
STAGES="regblock"
VARIANTS="base t4x8 t4x4 t2x8 t4x6 t8x4 t6x8 vec_j vec_j_t6x8"
SIZES=("1000 1000 1000" "1024 1024 1024")
THREADS="node"
REPS=3
GEMM_ARGS=(--warmup 2 --reps 10)
FLOWS="omp_twin acpp_omp_accel acpp_omp_libonly acpp_generic acpp_pocl dpcpp_native dpcpp_native_novecz dpcpp_pocl
       opencl_pocl opencl_pocl_noswap dpcpp_pocl_noswap acpp_pocl_noswap"
RUN_TIMEOUT=600
