# S3, goals G1-G3: the same column traversal in every implementation (cols_*: work-groups of one whole tile column;
# OpenMP twin: static loop over the block columns), the scalar tile without k-vectorization (novk_*), and the DPC++
# PoCL path with FP contraction (dpcpp_pocl_fma). References t4x8, unroll_t4x8, vec_j in the same campaign. Padded
# (--ld-pad 8), so N=1024 has no cache-set conflicts; at N=1000 padding changes nothing (S3_pad).
#   sbatch -p peak --time=03:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_g.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=g
STAGES="regblock"
VARIANTS="t4x8 cols_t4x8 unroll_t4x8 cols_unroll_t4x8 novk_unroll_t4x8 cols_novk_unroll_t4x8 vec_j cols_vec_j"
SIZES=("1000 1000 1000" "1024 1024 1024")
THREADS="node"
REPS=3
GEMM_ARGS=(--warmup 2 --reps 10 --ld-pad 8)
FLOWS="omp_twin acpp_omp_accel acpp_omp_libonly acpp_generic acpp_pocl dpcpp_native dpcpp_native_novecz dpcpp_pocl
       dpcpp_pocl_fma opencl_pocl"
RUN_TIMEOUT=600
