# Check of the SYCL init for the Vecz flow (BENCH_NATIVE_CPU_VECZ, src/backend_sycl/arena.cpp) at one core: the
# single-core rates of dpcpp_native depend on whether the init leaves A / B in the L3 (F-S3-46, F-S3-48).
# Expected with the init of af0cf96 (ascending stores): S1 explicit_wg ~0.22, S2 base ~1.14, S3 base ~0.27 GF/s;
# with A / B in the L3 (2b9d6ef build): 0.34 / 1.31 / 0.46. Controls without a change in the init: omp_twin S2 ~1.06,
# dpcpp_native_novecz S2 ~1.07, acpp_omp_libonly S2 ~1.06. Few iterations, not for final numbers.
# Results are sorted into data/dev/check/ (tag "check").
#   sbatch -p peak --nodelist=mc-peak-1 --time=00:30:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/check_veczinit.sh
# Runtime: ~10 min (S1 / S3 at one core ~4-9 s per iteration).
CAMPAIGN_TAG=check
CAMPAIGN_NAME=veczinit
STACK=llvm22
CONFIGS=("dpcpp_native naive explicit_wg" "dpcpp_native interchange base" "dpcpp_native regblock base"
         "omp_twin interchange base" "dpcpp_native_novecz interchange base" "acpp_omp_libonly interchange base")
SIZES=("1000 1000 1000")
THREADS="1"
REPS=2
GEMM_ARGS=(--warmup 1 --reps 3)
RUN_TIMEOUT=300
