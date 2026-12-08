# S3, work package J: generated code (caches and PoCL's intermediate files kept; one run each, not for timing):
# named vector tiles and fc_nobr_ in the PoCL paths, PoCL's cbs method, and PoCL's vectorizer remarks for the scalar
# tile (opencl_pocl_remarks: POCL_VECTORIZER_REMARKS=1, remarks in stderr.log).
#   sbatch -p peak --time=01:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_jcache.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=jcache
STAGES="regblock"
VARIANTS="cols_novk_unroll_t4x8 fc_cols_novk_unroll_t4x8 fc_nobr_cols_novk_unroll_t4x8 cols_vecn_j cols_vec4n_j"
SIZES=("1000 1000 1000")
THREADS="node"
REPS=1
GEMM_ARGS=(--warmup 0 --reps 1)
FLOWS="opencl_pocl opencl_pocl_cbs opencl_pocl_remarks acpp_pocl dpcpp_pocl_fma"
KEEP_CACHES=1
RUN_TIMEOUT=600
