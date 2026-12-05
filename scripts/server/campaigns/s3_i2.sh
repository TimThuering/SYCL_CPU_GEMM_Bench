# S3, work packages I2 / I3: the PoCL paths. One change per comparison against cols_novk_unroll_t4x8 (control):
#   fc_    #pragma clang fp contract(fast) in the tile (had no effect in opencl_pocl in S3_fc)
#   ufc_   OpenCL build option -cl-unsafe-math-optimizations (PoCL then sets fast contraction itself; also allows other
#          unsafe FP transformations; OpenCL only)
#   nobr_  tile without the b_r array (dpcpp_pocl keeps the B row in memory)
#   cols_unroll_vec_j  explicit vector tile with the column walk (compare cols_vec_j)
# Flows: the PoCL paths, their variants without PoCL vectorization (_novec), DPC++ without early optimizations
# (dpcpp_pocl_noearly), and omp_twin / acpp_generic as references.
#   sbatch -p peak --time=02:00:00 --export=ALL,N=1000,PAD=0 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_i2.sh
#   sbatch -p peak --time=02:00:00 --export=ALL,N=1024,PAD=8 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_i2.sh
N=${N:-1000}
PAD=${PAD:-0}
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=i2-n${N}p${PAD}
STAGES="regblock"
VARIANTS="cols_novk_unroll_t4x8 fc_cols_novk_unroll_t4x8 ufc_cols_novk_unroll_t4x8 nobr_cols_novk_unroll_t4x8
          cols_vec_j cols_unroll_vec_j"
SIZES=("$N $N $N")
THREADS="node"
REPS=3
GEMM_ARGS=(--warmup 2 --reps 10 --ld-pad "$PAD")
FLOWS="opencl_pocl opencl_pocl_novec acpp_pocl acpp_pocl_novec dpcpp_pocl dpcpp_pocl_novec dpcpp_pocl_noearly
       omp_twin acpp_generic"
RUN_TIMEOUT=600
