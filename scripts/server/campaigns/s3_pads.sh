# S3, work package H1: row padding vs. the column walk. Hypothesis (F-S3-17): a column walk keeps the B strip
# (k x 64 B) in L1, consecutive k rows are lda x 8 bytes apart; an odd number of cache lines per row uses all cache
# sets, an even number only part of them (126 lines: half; 128: the N=1024 collapse). Row stride in lines per pad:
#   N=1000: pad 0 -> 125, 8 -> 126, 16 -> 127, 24 -> 128      N=1024: pad 0 -> 128, 8 -> 129, 16 -> 130, 24 -> 131
# Prediction: odd good (N=1000 pad 0 / 16, N=1024 pad 8 / 24), 126 / 130 worse, 128 collapse.
# One campaign per pad (padding is a gemm_bench option of the whole campaign), PAD from the environment:
#   for p in 0 8 16 24; do sbatch -p peak --time=01:00:00 --export=ALL,PAD=$p src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_pads.sh; done
PAD=${PAD:-8}
case $PAD in 0|8|16|24) ;; *) echo "s3_pads.sh: PAD must be 0, 8, 16 or 24" >&2; exit 1 ;; esac
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=pad$PAD
STAGES="regblock"
VARIANTS="cols_unroll_t4x8 cols_novk_unroll_t4x8"
SIZES=("1000 1000 1000" "1024 1024 1024")
THREADS="node"
REPS=3
GEMM_ARGS=(--warmup 2 --reps 10 --ld-pad "$PAD")
FLOWS="omp_twin acpp_omp_accel acpp_generic opencl_pocl"
RUN_TIMEOUT=600
