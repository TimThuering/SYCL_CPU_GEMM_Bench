# S2 analysis, measurement: PoCL's loop switch (_noswap) and single work-group (_wg16 or variant explicit_wg) on
# interchange, separately and combined, against the OpenMP flows. The PoCL defaults (opencl_pocl, dpcpp_pocl)
# take ~15 s / ~52 s per iteration with the base variant (about 1.5 h of the campaign).
#   sbatch -p peak --time=08:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s2_diag.sh
CAMPAIGN_TAG=S2
CAMPAIGN_NAME=diag
STAGES="interchange"
VARIANTS="base explicit_wg"
SIZES=("1000 1000 1000" "1024 1024 1024")
THREADS="node"
REPS=3
GEMM_ARGS=(--warmup 2 --reps 10)
FLOWS="omp_twin acpp_omp_accel acpp_generic acpp_pocl acpp_pocl_noswap dpcpp_native
       opencl_pocl opencl_pocl_noswap opencl_pocl_wg16 opencl_pocl_noswap_wg16 opencl_pocl_cbs
       dpcpp_pocl dpcpp_pocl_noswap dpcpp_pocl_wg16 dpcpp_pocl_noswap_wg16 dpcpp_pocl_cbs"
RUN_TIMEOUT=1800
