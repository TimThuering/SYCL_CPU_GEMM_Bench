# S3, work package K: vector width in cache (1 thread, data in L1 / L2): named width 8 (4 accumulators, LMUL 4) vs width 4
# (8 accumulators, LMUL 2), in the paths that keep both as vectors. Question: why width 8 is 3.5x slower at 64 threads
# (hypothesis: 4 dependent accumulator chains cannot hide the FMA latency).
#   sbatch -p peak --time=01:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_kpeak.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=kpeak
STAGES="regblock"
VARIANTS="cols_vecn_j cols_vec4n_j cols_vec4n_ext_j cols_novk_unroll_t4x8"
SIZES=("128 128 128" "256 256 256")
THREADS="1"
REPS=3
GEMM_ARGS=(--warmup 5 --reps 50)
FLOWS="opencl_pocl dpcpp_pocl_fma acpp_omp_accel omp_twin"
RUN_TIMEOUT=600
