# S3 diagnostics: why is dynamic faster than static in the twin (rows_dyn_vec_j 96 vs rows_vec_j 79)?
# schedule(static, 1) = neighbouring rows at the same time without balancing; schedule(dynamic, 4) = balancing in
# blocks of 4 rows (twin-only variants). N=1000, no padding (as S3_dyn), REPS=5.
#   sbatch -p peak --time=01:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_sched.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=sched
STAGES="regblock"
VARIANTS="rows_vec_j rows_dyn_vec_j rows_s1_vec_j rows_dyn4_vec_j"
SIZES=("1000 1000 1000")
THREADS="node"
REPS=5
GEMM_ARGS=(--warmup 2 --reps 10)
FLOWS="omp_twin"
RUN_TIMEOUT=600
