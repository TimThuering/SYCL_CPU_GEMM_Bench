# Final campaign for one stage (paper numbers): all flows, N = 1000 and 1024, the whole node, 5 processes
# per point (REPS=5: process-level variation of allocation, thread placement, JIT result), each with
# 2 warmup + 10 timed iterations. Results are sorted into data/final/ (tag "final").
# Options (environment): STAGE, NAME (suffix of the campaign name), CAMPAIGN_VARIANTS (default base),
# CAMPAIGN_FLOWS (default: all flows of the machine profile).
#   sbatch -p peak --time=12:00:00 --export=ALL,STAGE=naive src/scripts/server/campaign.sbatch src/scripts/server/campaigns/stage_final.sh
#
# Runtime estimate from 2026-11-29_overview_all (peak, REPS=1): all four stages took 40 min, i.e. ~3.5 h for all
# stages with REPS=5; per stage mostly well below 1 h, except S2 (PoCL interchange: ~3 / 11 min per run at
# N=1000 / 1024 -> ~2.5 h for the 20 PoCL runs). Worst case per run: RUN_TIMEOUT.
STAGE=${STAGE:-naive}
case $STAGE in
  naive|interchange|regblock|packed) ;;
  *) echo "stage_final.sh: unknown STAGE '$STAGE'" >&2; exit 1 ;;
esac
CAMPAIGN_TAG=final
CAMPAIGN_NAME=$STAGE${NAME:+-$NAME}
STAGES=$STAGE
VARIANTS=${CAMPAIGN_VARIANTS:-base}
FLOWS=${CAMPAIGN_FLOWS:-$FLOWS}
SIZES=("1000 1000 1000" "1024 1024 1024")
THREADS="node"
REPS=5
GEMM_ARGS=(--warmup 2 --reps 10)
# 30 min per run: ~2.6x the slowest run observed so far (PoCL interchange N=1024, 11.4 min)
RUN_TIMEOUT=1800
