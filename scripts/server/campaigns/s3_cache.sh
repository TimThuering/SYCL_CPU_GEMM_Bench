# S3 analysis, code inspection only (timings not used): kept PoCL / ACpp caches of regblock and its variants
# (work-group sizes, hot loops, spills of the JIT flows), as s1_cache.sh.
#   sbatch -p peak --time=01:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_cache.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=cache
STAGES="regblock"
VARIANTS="base t4x8 t4x4 t2x8 vec_j vec_j_t6x8"
SIZES=("1000 1000 1000" "1024 1024 1024")
THREADS="node"
REPS=1
GEMM_ARGS=(--warmup 0 --reps 1)
FLOWS="opencl_pocl opencl_pocl_noswap dpcpp_pocl acpp_pocl acpp_pocl_noswap acpp_generic"
KEEP_CACHES=1
RUN_TIMEOUT=1200
