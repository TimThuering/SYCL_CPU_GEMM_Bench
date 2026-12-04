# S3, work package H2: fast floating-point contraction. The acpp driver compiles with -ffp-contract=fast (default at
# -O2 and above); clang's default for C++ / OpenCL C ("on", fmuladd) keeps the tile from being SLP-vectorized
# (twin / opencl: 88 / 77 instructions per k step with spills vs. 36 in ACpp). fc_cols_novk_unroll_t4x8 adds
# #pragma clang fp contract(fast) to the tile; one change vs. cols_novk_unroll_t4x8 (control, same campaign).
# N and PAD from the environment (padding with an odd number of cache lines per row, see s3_pads.sh):
#   sbatch -p peak --time=01:30:00 --export=ALL,N=1000,PAD=0 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_fc.sh
#   sbatch -p peak --time=01:30:00 --export=ALL,N=1024,PAD=8 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_fc.sh
N=${N:-1000}
PAD=${PAD:-0}
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=fc-n${N}p${PAD}
STAGES="regblock"
VARIANTS="cols_novk_unroll_t4x8 fc_cols_novk_unroll_t4x8"
SIZES=("$N $N $N")
THREADS="node"
REPS=3
GEMM_ARGS=(--warmup 2 --reps 10 --ld-pad "$PAD")
FLOWS="omp_twin acpp_omp_accel acpp_omp_libonly acpp_generic acpp_pocl dpcpp_native dpcpp_native_novecz dpcpp_pocl
       dpcpp_pocl_fma opencl_pocl"
RUN_TIMEOUT=600
