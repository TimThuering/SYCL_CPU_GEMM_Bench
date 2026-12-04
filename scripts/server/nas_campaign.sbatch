#!/bin/bash -l
#SBATCH --job-name=gemm-campaign
#SBATCH --nodelist=ipvs-epyc1
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=08:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/%x_%j.out
# Runs a campaign on a machine with a scratch working copy (see nas.sh): copies the NAS sources to scratch, runs
# campaign.sh there and exports the campaign's results to <nas>/results/<campaign>/ at the end (and 5 min before the
# walltime, so a job killed by Slurm still leaves the finished runs on the NAS). Submit from the benchmark directory
# on the NAS, with the definition relative to it:
#   cd ~/scripts/SYCL_RISC_V_Project/GEMM_Benchmark
#   sbatch src/scripts/server/nas_campaign.sbatch src/scripts/server/campaigns/smoke.sh
# The binaries are the ones of the last nas_build.sbatch (as on the other machines, a campaign does not build).
set -uo pipefail
[ $# -eq 1 ] || { echo "usage: sbatch src/scripts/server/nas_campaign.sbatch src/scripts/server/campaigns/<name>.sh"; exit 2; }
def=$1
case $def in src/*) ;; *) echo "give the definition relative to the benchmark directory (src/...): $def"; exit 2 ;; esac
source "${SLURM_SUBMIT_DIR:?}/src/scripts/server/nas.sh" || exit 1
nas_init
nas_stage_in
cd "$NAS_SCRATCH" || nas_die "cannot enter $NAS_SCRATCH"
[ -f "$def" ] || nas_die "no definition $def"

export_all() {
  local c n=0
  for c in $(nas_job_campaigns); do nas_export_campaign "$c"; n=$((n + 1)); done
  [ "$n" -gt 0 ] || nas_log "no campaign of job $SLURM_JOB_ID to export"
}
trap 'nas_log "walltime in 5 min: exporting the results so far"; export_all' USR1

bash src/scripts/server/campaign.sh "$def" &
pid=$!
# wait returns early when the USR1 trap runs; keep waiting until the campaign has ended
while kill -0 "$pid" 2>/dev/null; do wait "$pid"; done
wait "$pid"; rc=$?
trap - USR1
export_all
exit $rc
