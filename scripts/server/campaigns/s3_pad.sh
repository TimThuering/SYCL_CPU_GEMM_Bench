# S3 analysis A3, cache-set conflicts of the B column strip (stride ldb = 8000 / 8192 bytes): all flows with row
# padding (--ld-pad 8: ldb = 1008 / 1032 doubles) for the base kernel and the best variants. Compare with
# 2026-12-01_S3_tiles (no padding).
#   sbatch -p peak --time=02:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_pad.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=pad
STAGES="regblock"
VARIANTS="base vec_j t8x4 t6x8"
SIZES=("1000 1000 1000" "1024 1024 1024")
THREADS="node"
REPS=3
GEMM_ARGS=(--warmup 2 --reps 10 --ld-pad 8)
FLOWS="omp_twin acpp_omp_accel acpp_generic acpp_pocl dpcpp_native dpcpp_native_novecz dpcpp_pocl opencl_pocl"
RUN_TIMEOUT=600
