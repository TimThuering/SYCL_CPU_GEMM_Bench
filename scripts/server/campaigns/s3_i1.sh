# S3, work package I1: omp_twin vs. acpp_generic. All three OpenMP-based paths hand out the 125 / 128 column work-groups
# with a static schedule; generic is 5-7 % faster at 64 threads with identical per-core speed. Other schedules over the
# block columns for the twin (fast contraction as in ACpp): static,1 / dynamic,1 / guided vs. static (control);
# acpp_generic as reference (the twin-only variants end as UNSUPPORTED there). 5 processes (small differences).
# N and PAD from the environment (odd number of cache lines per row):
#   sbatch -p peak --time=01:00:00 --export=ALL,N=1000,PAD=0 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_i1.sh
#   sbatch -p peak --time=01:00:00 --export=ALL,N=1024,PAD=8 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s3_i1.sh
N=${N:-1000}
PAD=${PAD:-0}
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=i1-n${N}p${PAD}
STAGES="regblock"
VARIANTS="fc_cols_novk_unroll_t4x8 fc_cols_s1_novk_unroll_t4x8 fc_cols_dyn_novk_unroll_t4x8 fc_cols_guided_novk_unroll_t4x8"
SIZES=("$N $N $N")
THREADS="node"
REPS=5
GEMM_ARGS=(--warmup 2 --reps 10 --ld-pad "$PAD")
FLOWS="omp_twin acpp_generic"
RUN_TIMEOUT=600
