# Code check on the llvm22 stack (before the final campaigns): kept JIT / kernel caches of the JIT flows, for the
# configurations whose generated code the analysis relies on. Not for measurements (few iterations).
#   S3 final tiles: the width-4 RVV loop (21-23 instructions, 8 vfmacc.vf, LMUL 2) in PoCL and the ACpp JIT?
#   S3 base acpp_generic: k loop still vectorized (strided loads, ordered reductions, F-S3-01)?
#   S1 / S2 PoCL: work-group shapes, loop swap (S1 default) and no swap (S2 _noswap) as before; RVV in the kernels?
# The AOT flows need no caches: their binaries are copied to artifacts/<campaign>/bin/ by every campaign.
#   sbatch -p peak --nodelist=mc-peak-1 --time=00:30:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/check_cache.sh
CAMPAIGN_TAG=check
CAMPAIGN_NAME=cache
STACK=llvm22
CONFIGS=("acpp_generic regblock cols_vec4n_ext_j" "acpp_pocl regblock cols_vec4n_ext_j"
         "opencl_pocl regblock cols_vec4n_j" "dpcpp_pocl_fma regblock cols_vec4n_j"
         "acpp_generic regblock base"
         "opencl_pocl naive base" "dpcpp_pocl naive base" "acpp_pocl naive explicit_wg"
         "opencl_pocl_noswap interchange explicit_wg" "dpcpp_pocl_noswap interchange explicit_wg"
         "acpp_pocl_noswap interchange explicit_wg")
SIZES=("1000 1000 1000")
THREADS="node"
REPS=1
GEMM_ARGS=(--warmup 1 --reps 2)
KEEP_CACHES=1
RUN_TIMEOUT=600
