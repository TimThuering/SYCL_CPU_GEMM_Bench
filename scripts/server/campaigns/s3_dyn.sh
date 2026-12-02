# S3 diagnostic: static vs dynamic hand-out of the block rows. omp_twin rows_vec_j (static, ~80 GF/s) vs rows_dyn_vec_j
# (dynamic, one row at a time, like PoCL's work-groups); acpp_pocl rows_vec_j (~65) as reference. If the dynamic twin
# drops to ~65, the distribution explains acpp_pocl's cap. Needs omp_twin built with rows_dyn_vec_j.
#   sbatch -p peak --time=01:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_dyn.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=dyn
STAGES="regblock"
VARIANTS="rows_vec_j rows_dyn_vec_j"
SIZES=("1000 1000 1000")
THREADS="node"
REPS=5
GEMM_ARGS=(--warmup 2 --reps 10)
FLOWS="omp_twin acpp_pocl"
RUN_TIMEOUT=600
