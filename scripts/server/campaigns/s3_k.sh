# S3, work package K: the width-4 named vector tile with a native vector type where sycl::vec is not one.
#   cols_vec4n_ext_j  the tile in the compiler's vector extension (vector_size): AdaptiveCpp-specific workaround (its
#                     sycl::vec is an element array, scalarized) and the OpenMP twin (no vector type in standard C++ /
#                     OpenMP; #pragma omp simd variants did not keep the tile in registers in a local test)
# References in the same campaign: cols_novk_unroll_t4x8 (scalar control), fc_cols_novk_unroll_t4x8 (twin's best),
# cols_vec4n_j (standard: sycl::vec / OpenCL double4; dpcpp_pocl_fma and opencl_pocl at ~170).
# N and PAD from the environment:
#   sbatch -p peak --time=01:30:00 --export=ALL,N=1000,PAD=0 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_k.sh
#   sbatch -p peak --time=01:30:00 --export=ALL,N=1024,PAD=8 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_k.sh
N=${N:-1000}
PAD=${PAD:-0}
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=k-n${N}p${PAD}
STAGES="regblock"
VARIANTS="cols_novk_unroll_t4x8 fc_cols_novk_unroll_t4x8 cols_vec4n_j cols_vec4n_ext_j"
SIZES=("$N $N $N")
THREADS="node"
REPS=3
GEMM_ARGS=(--warmup 2 --reps 10 --ld-pad "$PAD")
FLOWS="omp_twin acpp_omp_accel acpp_omp_libonly acpp_generic acpp_pocl acpp_pocl_novec dpcpp_pocl_fma opencl_pocl"
RUN_TIMEOUT=600
