# S1/S2 analysis, code inspection only (timings not used): kept PoCL / ACpp caches of the new combinations
# (variant explicit_wg, _wg16, _cbs, acpp_pocl_noswap) for disassembly and work-group sizes, as s1_cache.sh.
#   sbatch -p peak --time=02:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s2_cache.sh
CAMPAIGN_TAG=S2
CAMPAIGN_NAME=cache
STAGES="naive interchange"
VARIANTS="base explicit_wg"
SIZES=("1000 1000 1000" "1024 1024 1024")
THREADS="node"
REPS=1
GEMM_ARGS=(--warmup 0 --reps 1)
FLOWS="acpp_pocl acpp_pocl_noswap opencl_pocl opencl_pocl_noswap opencl_pocl_wg16 opencl_pocl_noswap_wg16
       opencl_pocl_cbs dpcpp_pocl_cbs"
KEEP_CACHES=1
RUN_TIMEOUT=1200
