# S3 analysis A1, thread mapping: identical vec_j machine code runs at 39 GF/s (omp_twin, ACpp OpenMP: static
# collapse(2) chunks) vs 66 GF/s (acpp_pocl: one block row per work-group, in order) at N=1000. With 50 threads the
# static chunks are exactly 5 block rows (625 tiles of 4 x 8), so the threads walk the same B strips in sync;
# 48 / 52 threads are the out-of-sync neighbours.
#   sbatch -p peak --time=02:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_threads.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=threads
STAGES="regblock"
VARIANTS="base vec_j t8x4"
SIZES=("1000 1000 1000")
THREADS="48 50 52 64"
REPS=3
GEMM_ARGS=(--warmup 2 --reps 10)
FLOWS="omp_twin acpp_omp_accel acpp_pocl"
RUN_TIMEOUT=600
