# S3, work package J: equal performance across the flows. Against cols_novk_unroll_t4x8 (control), one change each:
#   fc_ (fast contraction), nobr_ (no b_r array), fc_nobr_ (both: one tile code for all flows),
#   cols_vecn_j (accumulators as named vector variables: OpenCL double8, SYCL sycl::vec<double, 8>; compare
#   cols_unroll_vec_j = the same with an accumulator array), cols_vec4n_j (named vectors of width 4).
# Flows: all, plus the PoCL variants without vectorization (_novec), PoCL's cbs work-group method (opencl_pocl_cbs),
# dpcpp_pocl_fma (FP contraction in the DPC++ SPIR-V path). Native CPU flows built with the I-07 fix (host and device
# -march). N and PAD from the environment (odd number of cache lines per row):
#   sbatch -p peak --time=02:30:00 --export=ALL,N=1000,PAD=0 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_j.sh
#   sbatch -p peak --time=02:30:00 --export=ALL,N=1024,PAD=8 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_j.sh
N=${N:-1000}
PAD=${PAD:-0}
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=j-n${N}p${PAD}
STAGES="regblock"
VARIANTS="cols_novk_unroll_t4x8 fc_cols_novk_unroll_t4x8 nobr_cols_novk_unroll_t4x8 fc_nobr_cols_novk_unroll_t4x8
          cols_unroll_vec_j cols_vecn_j cols_vec4n_j"
SIZES=("$N $N $N")
THREADS="node"
REPS=3
GEMM_ARGS=(--warmup 2 --reps 10 --ld-pad "$PAD")
FLOWS="omp_twin acpp_omp_accel acpp_omp_libonly acpp_generic acpp_pocl acpp_pocl_novec dpcpp_native dpcpp_native_novecz
       dpcpp_pocl dpcpp_pocl_novec dpcpp_pocl_fma dpcpp_pocl_fma_novec opencl_pocl opencl_pocl_cbs"
RUN_TIMEOUT=600
