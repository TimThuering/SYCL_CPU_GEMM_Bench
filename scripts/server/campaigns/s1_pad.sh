# S1 analysis, measurement: is the N=1024 drop of the column-walking flows caused by the power-of-two leading
# dimension (cache set conflicts)? Same kernels, rows padded by 8 elements (lda = ldb = ldc = 1032; recorded as
# config.ld_pad). Compare with N=1024 without padding (s1_diag.sh / overview).
#   sbatch -p peak --time=04:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s1_pad.sh
CAMPAIGN_TAG=S1
CAMPAIGN_NAME=pad
STAGES="naive"
SIZES=("1024 1024 1024")
THREADS="node"
REPS=3
GEMM_ARGS=(--warmup 2 --reps 10 --ld-pad 8)
RUN_TIMEOUT=1200
