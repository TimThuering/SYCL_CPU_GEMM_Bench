# S1 analysis, measurement: where does the PoCL advantage in naive come from (F-S1-01)?
# PoCL with / without vectorization (_novec) and with / without loop swap (_noswap), against the other flows.
#   sbatch -p peak --time=04:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s1_diag.sh
CAMPAIGN_TAG=S1
CAMPAIGN_NAME=diag
STAGES="naive"
SIZES=("1000 1000 1000" "1024 1024 1024")
THREADS="node"
REPS=3
GEMM_ARGS=(--warmup 2 --reps 10)
FLOWS="omp_twin acpp_omp_accel acpp_generic acpp_pocl dpcpp_native dpcpp_pocl opencl_pocl
       opencl_pocl_novec opencl_pocl_noswap dpcpp_pocl_novec dpcpp_pocl_noswap"
RUN_TIMEOUT=1200
