# S3, work packages I2 / I3: generated code of the PoCL paths (caches and PoCL's intermediate files kept; one run each,
# not for timing): where the contraction pragma / -cl-unsafe-math-optimizations end up, the B row in dpcpp_pocl with and
# without early optimizations, acpp_pocl without PoCL vectorization.
#   sbatch -p peak --time=01:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_icache.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=icache
STAGES="regblock"
VARIANTS="cols_novk_unroll_t4x8 fc_cols_novk_unroll_t4x8 ufc_cols_novk_unroll_t4x8 nobr_cols_novk_unroll_t4x8
          cols_unroll_vec_j"
SIZES=("1000 1000 1000")
THREADS="node"
REPS=1
GEMM_ARGS=(--warmup 0 --reps 1)
FLOWS="opencl_pocl acpp_pocl acpp_pocl_novec dpcpp_pocl dpcpp_pocl_novec dpcpp_pocl_noearly"
KEEP_CACHES=1
RUN_TIMEOUT=600
