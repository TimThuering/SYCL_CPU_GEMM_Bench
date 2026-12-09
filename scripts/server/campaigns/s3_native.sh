# S3, work package L: the Native CPU flows (the last flows below the S3 level). One change per comparison:
#   flows: dpcpp_native (Vecz, scalar device ISA), dpcpp_native_vec (same, with the vector variants built; experimental),
#          dpcpp_native_novecz (no Vecz, vector ISA since the I-07 fix), _fma (+ -ffp-contract=fast: its vector code has
#          separate fmul + fadd), _nolv (+ -fno-vectorize: no k-vectorization of scalar register tiles)
#   variants: scalar tile (cols_novk, fc_cols_novk, nobr_cols_novk), named sycl::vec tiles (cols_vec4n_j, cols_vecn_j);
#             omp_twin with cols_vec4n_ext_j / fc_cols_novk as reference
# 5 processes per point (the Native CPU thread pool is not pinned: large spread). N and PAD from the environment:
#   sbatch -p peak --time=02:30:00 --export=ALL,N=1000,PAD=0 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_native.sh
#   sbatch -p peak --time=02:30:00 --export=ALL,N=1024,PAD=8 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_native.sh
N=${N:-1000}
PAD=${PAD:-0}
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=native-n${N}p${PAD}
STAGES="regblock"
VARIANTS="cols_novk_unroll_t4x8 fc_cols_novk_unroll_t4x8 nobr_cols_novk_unroll_t4x8 cols_vec4n_j cols_vecn_j
          cols_vec4n_ext_j"
SIZES=("$N $N $N")
THREADS="node"
REPS=5
GEMM_ARGS=(--warmup 2 --reps 10 --ld-pad "$PAD")
FLOWS="dpcpp_native dpcpp_native_vec dpcpp_native_novecz dpcpp_native_novecz_fma dpcpp_native_novecz_nolv omp_twin"
RUN_TIMEOUT=600
