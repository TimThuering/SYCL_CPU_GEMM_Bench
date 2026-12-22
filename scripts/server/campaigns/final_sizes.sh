# Final size campaigns (paper numbers, SG2044, software stack llvm22): the final S3 configuration of every flow (the
# last step of each flow in the S3 figure) at N = 2000, 4000, 8000, 64 threads, 3 processes per configuration; plus the
# two PoCL flows with explicit column work-groups (their final runs without, because PoCL's own local size is a column
# walk at N=1000; at other N it may not be). N=1000: the 64-thread finals (final.sh PART=s3 / s3native).
# Leading dimension padded by 8 doubles: a row spans an odd number of 64-byte cache lines (251 / 501 / 1001; F-S3-17).
# Iterations per size: warm-up >= the time of the N=1000 finals, timed iterations as the iteration time allows.
# No verification at N=4000 / 8000 (single-threaded host reference: ~2 min / ~20 min per run).
# Results are sorted into data/final/ (tag "final").
# Options (environment):
#   PART    n2000 | n4000 | n8000
#   sbatch -p peak --nodelist=mc-peak-1 --time=04:00:00 --export=ALL,PART=n8000 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/final_sizes.sh
#
# Runtime estimate (iteration times of the 2026-12-09 size sweep): N=2000 ~0.14 s per iteration (Vecz flow ~0.27 s)
# -> ~12 min; N=4000 ~2.4 s (~4.1 s) -> ~25 min; N=8000 ~39 s (~77 s) -> ~2.1 h.
PART=${PART:-}
case $PART in
  n2000) N=2000; GEMM_ARGS=(--warmup 20 --reps 20) ;;
  n4000) N=4000; GEMM_ARGS=(--warmup 3 --reps 10 --no-verify) ;;
  n8000) N=8000; GEMM_ARGS=(--warmup 1 --reps 3 --no-verify) ;;
  *) echo "final_sizes.sh: PART must be n2000, n4000 or n8000 (got '$PART')" >&2; exit 1 ;;
esac
GEMM_ARGS+=(--ld-pad 8)
# Same arena placement in every flow: page-aligned, also with PoCL's 128-byte aligned allocations (F-S3-51); a run
# whose placement is not honored aborts
GEMM_ARGS+=(--arena-offset 0 --require-alignment)
CONFIGS=("omp_twin regblock cols_vec4n_ext_j" "acpp_omp_accel regblock cols_vec4n_ext_j"
         "acpp_omp_libonly regblock cols_vec4n_ext_j" "acpp_generic regblock cols_vec4n_ext_j"
         "acpp_pocl regblock cols_vec4n_ext_j" "opencl_pocl regblock vec4n_j" "dpcpp_pocl_fma regblock vec4n_j"
         "dpcpp_native_novecz_fma regblock cols_vec4n_j" "dpcpp_native regblock cols_t4x8"
         # PoCL with explicit column work-groups
         "opencl_pocl regblock cols_vec4n_j" "dpcpp_pocl_fma regblock cols_vec4n_j")
STACK=llvm22
SIZES=("$N $N $N")
THREADS="node"
CAMPAIGN_TAG=final; CAMPAIGN_NAME=s3$PART; REPS=3
# slowest run: dpcpp_native cols_t4x8 at N=8000, cold + 4 iterations of ~77 s
RUN_TIMEOUT=1800
