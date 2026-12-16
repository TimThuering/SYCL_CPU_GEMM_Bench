# Code check on the llvm22 stack, S1: kept PoCL / ACpp JIT caches of the S1 controls without the PoCL loop swap and of
# the remaining S1 PoCL configurations (check_cache.sh kept only the swapped ones: opencl_pocl / dpcpp_pocl base,
# acpp_pocl explicit_wg). Not for measurements (few iterations).
#   acpp_pocl base: no swap because of ACpp's bounds check (F-S1-02), scalar column loop?
#   opencl_pocl_noswap base, dpcpp_pocl_noswap base, acpp_pocl_noswap explicit_wg: without the swap the same column loop
#   as omp_twin (F-S1-01), in all three PoCL flows?
#   opencl_pocl_novec base: swapped work-item loop without vectorization?
#   dpcpp_pocl explicit_wg: swapped loop as dpcpp_pocl base?
#   opencl_pocl base again: kernel .so byte-identical (md5) to the one of 2026-12-15_check_cache, i.e. PoCL's code is
#   reproducible across runs, so the kept caches show the code of the measured runs?
#   sbatch -p peak --nodelist=mc-peak-1 --time=00:20:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/check_s1cache.sh
CAMPAIGN_TAG=check
CAMPAIGN_NAME=s1cache
STACK=llvm22
CONFIGS=("acpp_pocl naive base" "opencl_pocl_noswap naive base" "dpcpp_pocl_noswap naive base"
         "acpp_pocl_noswap naive explicit_wg" "opencl_pocl_novec naive base" "dpcpp_pocl naive explicit_wg"
         "opencl_pocl naive base")
SIZES=("1000 1000 1000")
THREADS="node"
REPS=1
GEMM_ARGS=(--warmup 1 --reps 2)
KEEP_CACHES=1
RUN_TIMEOUT=600
