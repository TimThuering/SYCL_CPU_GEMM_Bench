# S2 analysis, measurement: are dpcpp_native's slower, variable interchange runtimes caused by unpinned threads?
# omp_twin pinned vs unpinned (omp_twin_nobind) vs dpcpp_native (not pinnable); acpp_omp_accel as second pinned flow.
# Half the node (32 threads) in addition: with free cores, unpinned threads should collide less.
# 20 timed iterations per process for the per-iteration time distribution.
#   sbatch -p peak --time=01:00:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/s2_pin.sh
CAMPAIGN_TAG=S2
CAMPAIGN_NAME=pin
STAGES="interchange"
SIZES=("1000 1000 1000" "1024 1024 1024")
THREADS="32 node"
REPS=5
GEMM_ARGS=(--warmup 2 --reps 20)
FLOWS="omp_twin omp_twin_nobind acpp_omp_accel dpcpp_native"
RUN_TIMEOUT=600
