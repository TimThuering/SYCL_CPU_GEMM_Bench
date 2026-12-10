# S3, Native CPU follow-up (after S3_native): dpcpp_native_novecz_fma cols_vec4n_j has the same per-core loop as the
# other width-4 tiles (21 instructions, 8 vector FMAs), but its timed iterations jump between discrete levels
# (~96 / ~129 / ~176 GF/s). Question: is it the unpinned thread pool (two threads on one core)?
#   _h63: one worker less (core left for the submitting thread); omp_twin_nobind: the twin with unpinned threads as
#   reference (same tile as the extension variant). 64 threads, N=1000 unpadded, 5 processes, more timed iterations.
#   sbatch -p peak --time=01:30:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_native2.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=native2
CONFIGS=("dpcpp_native_novecz_fma regblock cols_vec4n_j" "dpcpp_native_novecz_fma_h63 regblock cols_vec4n_j"
         "dpcpp_native regblock fc_cols_novk_unroll_t4x8" "dpcpp_native_h63 regblock fc_cols_novk_unroll_t4x8"
         "omp_twin regblock cols_vec4n_ext_j" "omp_twin_nobind regblock cols_vec4n_ext_j")
SIZES=("1000 1000 1000")
THREADS="node"
REPS=5
GEMM_ARGS=(--warmup 5 --reps 30)
RUN_TIMEOUT=600
