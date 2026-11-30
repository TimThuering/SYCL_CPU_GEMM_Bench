# S1 analysis, measurement: explicit work-group size (variant explicit_wg) and PoCL's cbs work-group method on naive.
#   explicit_wg on acpp_pocl: nd_range launch without AdaptiveCpp's bounds check -> does PoCL switch the loops now?
#   (acpp_pocl_noswap as control); _cbs: other PoCL work-group method; opencl_pocl_wg16: smaller work-groups.
#   sbatch -p peak --time=04:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s1_extra.sh
CAMPAIGN_TAG=S1
CAMPAIGN_NAME=extra
STAGES="naive"
VARIANTS="base explicit_wg"
SIZES=("1000 1000 1000" "1024 1024 1024")
THREADS="node"
REPS=3
GEMM_ARGS=(--warmup 2 --reps 10)
FLOWS="omp_twin acpp_omp_accel acpp_generic acpp_pocl acpp_pocl_noswap dpcpp_native dpcpp_pocl opencl_pocl
       opencl_pocl_cbs dpcpp_pocl_cbs opencl_pocl_wg16"
RUN_TIMEOUT=1200
