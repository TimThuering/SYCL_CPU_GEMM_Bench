# S3, code inspection only (timings not used): kept PoCL / ACpp caches of the column variants and of unroll_t4x8 at
# both N (work-group shapes, hot loops; incl. the N=1024 kernels missing so far), and of the DPC++ path with FP
# contraction.
#   sbatch -p peak --time=01:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_cache3.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=cache3
STAGES="regblock"
VARIANTS="unroll_t4x8 cols_unroll_t4x8 novk_unroll_t4x8 cols_novk_unroll_t4x8 cols_vec_j"
SIZES=("1000 1000 1000" "1024 1024 1024")
THREADS="node"
REPS=1
GEMM_ARGS=(--warmup 0 --reps 1 --ld-pad 8)
FLOWS="opencl_pocl dpcpp_pocl dpcpp_pocl_fma acpp_pocl acpp_generic"
KEEP_CACHES=1
RUN_TIMEOUT=600
