# S3 diagnostics: acpp_pocl's cap at ~65 GF/s (same vec_j loop as the twin, rows handed out dynamically): thread
# count (16 / 32 / 64) and PoCL's thread pinning (acpp_pocl_noaff: POCL_AFFINITY=0). N=1000, no padding.
#   sbatch -p peak --time=01:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_aff.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=aff
STAGES="regblock"
VARIANTS="vec_j rows_vec_j"
SIZES=("1000 1000 1000")
THREADS="16 32 64"
REPS=3
GEMM_ARGS=(--warmup 2 --reps 10)
FLOWS="acpp_pocl acpp_pocl_noaff"
RUN_TIMEOUT=600
