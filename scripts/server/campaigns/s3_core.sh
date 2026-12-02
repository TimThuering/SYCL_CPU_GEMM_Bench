# S3 analysis A2, cost per core without / with sharing: 1 thread, 4 threads (the first 4 cores: one 4-core cluster
# sharing an L2, if the core numbering follows the clusters) and 16 threads, for the scalar 4 x 8 tile, t8x4 and
# vec_j, with the 64-thread runs as reference in the same campaign (self-contained, any node).
#   sbatch -p peak --time=02:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_core.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=core
STAGES="regblock"
VARIANTS="t4x8 t8x4 vec_j"
SIZES=("1000 1000 1000" "1024 1024 1024")
THREADS="1 4 16 64"
REPS=3
GEMM_ARGS=(--warmup 1 --reps 5)
FLOWS="omp_twin acpp_pocl"
RUN_TIMEOUT=900
