# Work package J: the Native CPU flows after the build fix (I-07: host and device -march) in S1 and S2, with the
# variants that were best for them (explicit work-group size) and the base kernels; omp_twin as reference.
# Compare with 2026-11-29_overview_all (base) and the S1 / S2 campaigns. No padding (as there).
#   sbatch -p peak --time=01:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s12_native.sh
CAMPAIGN_TAG=nativefix
CAMPAIGN_NAME=s12
STAGES="naive interchange"
VARIANTS="base explicit_wg"
SIZES=("1000 1000 1000" "1024 1024 1024")
THREADS="node"
REPS=3
GEMM_ARGS=(--warmup 2 --reps 10)
FLOWS="dpcpp_native dpcpp_native_novecz omp_twin"
RUN_TIMEOUT=900
