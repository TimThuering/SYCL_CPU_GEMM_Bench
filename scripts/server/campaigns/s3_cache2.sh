# S3 analysis, code inspection only (timings not used): kept PoCL / ACpp caches of the Phase B variants on the JIT
# flows, to explain opencl_pocl unroll_t4x8 (93.6 GF/s, scalar source), the DPC++ path (unroll only partly effective)
# and acpp_pocl's cap at ~65 (rows_vec_j = vec_j).
#   sbatch -p peak --time=01:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_cache2.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=cache2
STAGES="regblock"
VARIANTS="t4x8 unroll_t4x8 unroll_t8x4 vec_j unroll_vec_j rows_vec_j"
SIZES=("1000 1000 1000")
THREADS="node"
REPS=1
GEMM_ARGS=(--warmup 0 --reps 1)
FLOWS="opencl_pocl dpcpp_pocl acpp_pocl acpp_generic"
KEEP_CACHES=1
RUN_TIMEOUT=600
