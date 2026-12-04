# S3 diagnostics: compute ceiling of the tile codes with all data in cache (N=128: 384 KB, N=256: 1.5 MB, fits L2 /
# L3), 1 thread and the whole node: is the scalar tile (unroll_t4x8) really faster than the vector tile (vec_j) when
# memory plays no role? Many iterations (small problems). Note: cols_unroll_t4x8 has only 16 / 32 work-groups (block
# columns) at N=128 / 256, i.e. it cannot use all 64 threads; compare it at 1 thread.
#   sbatch -p peak --time=02:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_peak.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=peak
STAGES="regblock"
VARIANTS="t4x8 unroll_t4x8 vec_j cols_unroll_t4x8"
SIZES=("128 128 128" "256 256 256")
THREADS="1 node"
REPS=3
GEMM_ARGS=(--warmup 5 --reps 50)
FLOWS="omp_twin acpp_omp_accel acpp_pocl dpcpp_pocl opencl_pocl"
RUN_TIMEOUT=600
