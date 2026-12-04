# S3, work package H3: acpp_generic vs. acpp_omp_accel (identical hot loop, generic 8 % faster in cols_novk_unroll_t4x8,
# slightly slower in vec_j). acpp_generic_adapt0 = ACPP_ADAPTIVITY_LEVEL=0 (no run-time specialization of the JIT);
# 1 thread separates the per-core code from the distribution over threads. Same padding as S3_g (--ld-pad 8).
#   sbatch -p peak --time=01:30:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_adapt.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=adapt
STAGES="regblock"
VARIANTS="cols_novk_unroll_t4x8 vec_j"
SIZES=("1000 1000 1000" "1024 1024 1024")
THREADS="1 node"
REPS=3
GEMM_ARGS=(--warmup 2 --reps 10 --ld-pad 8)
FLOWS="acpp_omp_accel acpp_generic acpp_generic_adapt0"
RUN_TIMEOUT=900
