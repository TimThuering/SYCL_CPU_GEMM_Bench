# S3 Phase B: transparent huge pages (environment only: GLIBC_TUNABLES=glibc.malloc.hugetlb=1, derived flows *_thp)
# for the strided B accesses (TLB). Each flow with and without THP in the same campaign, same node.
#   sbatch -p peak --time=02:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_thp.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=thp
STAGES="regblock"
VARIANTS="t4x8 t8x4 vec_j rows_vec_j"
SIZES=("1000 1000 1000" "1024 1024 1024")
THREADS="node"
REPS=3
GEMM_ARGS=(--warmup 2 --reps 10)
FLOWS="omp_twin omp_twin_thp acpp_omp_accel acpp_omp_accel_thp acpp_pocl acpp_pocl_thp dpcpp_native dpcpp_native_thp
       dpcpp_pocl dpcpp_pocl_thp opencl_pocl opencl_pocl_thp"
RUN_TIMEOUT=600
