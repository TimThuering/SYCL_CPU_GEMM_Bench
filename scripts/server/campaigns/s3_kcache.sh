# S3, work package K: generated code of the vector-extension tile in the AdaptiveCpp paths (caches kept, single runs).
#   sbatch -p peak --time=00:30:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_kcache.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=kcache
STAGES="regblock"
VARIANTS="cols_vec4n_j cols_vec4n_ext_j"
SIZES=("1000 1000 1000")
THREADS="node"
REPS=1
GEMM_ARGS=(--warmup 0 --reps 1)
FLOWS="acpp_pocl acpp_generic"
KEEP_CACHES=1
RUN_TIMEOUT=600
