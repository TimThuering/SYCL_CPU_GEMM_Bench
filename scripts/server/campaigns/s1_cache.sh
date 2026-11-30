# S1/S2 analysis, code inspection only (timings not used): keeps the JIT / kernel caches of the PoCL and ACpp JIT
# flows (incl. PoCL's intermediate files) in $GB_ROOT/caches/<campaign>/, to disassemble the generated kernels and
# to read the work-group sizes PoCL chose. One cold + one timed iteration per run, just to compile and launch.
#   sbatch -p peak --time=02:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s1_cache.sh
CAMPAIGN_TAG=S1
CAMPAIGN_NAME=cache
STAGES="naive interchange"
SIZES=("1000 1000 1000" "1024 1024 1024")
THREADS="node"
REPS=1
GEMM_ARGS=(--warmup 0 --reps 1)
FLOWS="opencl_pocl dpcpp_pocl acpp_pocl acpp_generic opencl_pocl_novec opencl_pocl_noswap"
KEEP_CACHES=1
RUN_TIMEOUT=1200
