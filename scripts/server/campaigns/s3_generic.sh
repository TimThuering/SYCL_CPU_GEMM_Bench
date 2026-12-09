# S3 diagnostics: acpp_generic vs acpp_omp_accel / omp_twin. The hot k loop is identical machine code in all three
# (cols_vec4n_ext_j: 18 instructions, 8 ymm FMAs), but acpp_generic is ~1.45x faster at N=1000 on x86 and equal at
# N=2000. Separates the per-core code (1 thread), the distribution over threads (16 / 64 threads, schedules of the twin)
# and the JIT specialization (ACPP_ADAPTIVITY_LEVEL=0). N=2000 is the control where the lead is gone.
# fc_cols_*_novk_unroll_t4x8 with s1 / dyn / guided exist only in omp_twin (UNSUPPORTED elsewhere).
#   sbatch --time=02:00:00 src/scripts/server/nas_campaign.sbatch src/scripts/server/campaigns/s3_generic.sh
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=generic
STAGES="regblock"
VARIANTS="cols_vec4n_ext_j fc_cols_novk_unroll_t4x8 fc_cols_s1_novk_unroll_t4x8 fc_cols_dyn_novk_unroll_t4x8
          fc_cols_guided_novk_unroll_t4x8"
SIZES=("1000 1000 1000" "2000 2000 2000")
THREADS="1 16 node"
REPS=3
GEMM_ARGS=(--warmup 2 --reps 10)
FLOWS="omp_twin acpp_omp_accel acpp_generic acpp_generic_adapt0"
RUN_TIMEOUT=900
