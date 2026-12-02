# S3 Phase B: tile traversal (rows_*: one block row per work-item, the same order in every implementation) and
# #pragma unroll (unroll_*: accumulators in registers in PoCL's own path), against their references t4x8 / t8x4 /
# vec_j (one change each). All base flows, no padding (compare with 2026-12-01_S3_tiles; references re-measured).
#   sbatch -p peak --time=03:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_phaseb.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=phaseb
STAGES="regblock"
VARIANTS="t4x8 rows_t4x8 unroll_t4x8 t8x4 unroll_t8x4 vec_j rows_vec_j unroll_vec_j"
SIZES=("1000 1000 1000" "1024 1024 1024")
THREADS="node"
REPS=3
GEMM_ARGS=(--warmup 2 --reps 10)
FLOWS="omp_twin acpp_omp_accel acpp_omp_libonly acpp_generic acpp_pocl dpcpp_native dpcpp_native_novecz dpcpp_pocl
       opencl_pocl"
RUN_TIMEOUT=600
