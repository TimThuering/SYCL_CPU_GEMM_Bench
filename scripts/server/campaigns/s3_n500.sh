# S3 at N=500 (size sweep): the PoCL paths drop to 32-36 GF/s on SG2044 (172 at N=1000), stable over all iterations;
# on x86 PoCL 84-89 and omp_twin 195 vs ACpp OpenMP 396. 500 = 62 full tile columns + one of 4 (border path).
# 496 (62 columns, no border) and 504 (63 full columns) separate the border column from the number of work-groups;
# 1 thread separates the per-core code from the distribution. No padding (one change: N).
#   peak: sbatch -p peak --time=01:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_n500.sh
#   x86:  sbatch --time=01:00:00 src/scripts/server/nas_campaign.sbatch src/scripts/server/campaigns/s3_n500.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=n500
CONFIGS=("opencl_pocl regblock cols_vec4n_j" "dpcpp_pocl_fma regblock cols_vec4n_j" "acpp_pocl regblock cols_vec4n_ext_j"
         "omp_twin regblock cols_vec4n_ext_j" "acpp_omp_accel regblock cols_vec4n_ext_j"
         "opencl_pocl regblock cols_novk_unroll_t4x8" "omp_twin regblock fc_cols_novk_unroll_t4x8")
SIZES=("496 496 496" "500 500 500" "504 504 504")
THREADS="1 node"
REPS=3
GEMM_ARGS=(--warmup 5 --reps 20)
RUN_TIMEOUT=600
