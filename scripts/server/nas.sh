# Helpers of the NAS batch scripts nas_build.sbatch, nas_campaign.sbatch, nas_export.sbatch (sourced).
#
# For machines whose working copy lies on server-local scratch that cannot be mounted locally (ipvs-epyc1).
# The NAS directory (= Slurm submit directory) is the exchange point with the local machine:
#   NAS      <nas>/src/                 sources, synced by scripts/local/sync_to_server.sh
#            <nas>/logs/                Slurm job logs, copies of the build logs
#            <nas>/results/<campaign>/  exported campaign results (read by scripts/local/pull_results.sh)
#            <nas>/artifacts|caches/<campaign>/  only on request (nas_export.sbatch --artifacts)
#   scratch  GB_ROOT of the machine profile: src/ (copy of the NAS src/ at every job start), build/, results/,
#            artifacts/, caches/, logs/ (build.sh, campaign.sh and run_one.sh work only here)
# The jobs take the node exclusively, so only one job at a time uses the scratch copy.
# Writes to the NAS: only copies into <nas>/logs, <nas>/results, <nas>/artifacts, <nas>/caches; nothing is deleted
# there. The only deleting copy is the mirror of the sources into <scratch>/src.

nas_die() { echo "error: $*" >&2; exit 1; }
nas_log() { echo "[$(date '+%H:%M:%S')] $*"; }

NAS_CAMPAIGN_RE='^[0-9]{4}-[0-9]{2}-[0-9]{2}_[A-Za-z0-9]+_[A-Za-z0-9-]+$'

# Machine, scratch root and NAS root; safety checks
nas_init() {
  [ -n "${SLURM_JOB_ID:-}" ] || nas_die "not inside a Slurm job (submit with sbatch)"
  case "$(hostname -s)" in
    ipvs-epyc1) NAS_MACHINE=epyc7742; NAS_SCRATCH=/data/scratch/sse/thueritm/SYCL_RISC_V_Project/GEMM_Benchmark ;;
    *) nas_die "no NAS setup for host $(hostname -s)" ;;
  esac
  NAS_ROOT=$(cd "${SLURM_SUBMIT_DIR:?}" && pwd)
  [ -f "$NAS_ROOT/src/scripts/server/nas.sh" ] ||
    nas_die "submit from the benchmark directory on the NAS (no src/scripts/server/nas.sh in $NAS_ROOT)"
  local parent; parent=$(dirname "$NAS_SCRATCH")
  [ -d "$parent" ] && [ -w "$parent" ] || nas_die "$parent missing or not writable"
  case "$(stat -f -c %T "$parent")" in
    nfs*|cifs|smb*|fuse*) nas_die "$parent is on a network file system, expected server-local scratch" ;;
  esac
  case "$NAS_ROOT/" in "$parent"/*) nas_die "the submit directory $NAS_ROOT lies on scratch, expected the NAS" ;; esac
  mkdir -p "$NAS_SCRATCH/logs" "$NAS_SCRATCH/results" || nas_die "cannot create $NAS_SCRATCH"
  NAS_RSYNC=0; command -v rsync >/dev/null 2>&1 && NAS_RSYNC=1
  nas_log "machine $NAS_MACHINE, NAS $NAS_ROOT, scratch $NAS_SCRATCH (copy with $([ $NAS_RSYNC = 1 ] && echo rsync || echo cp))"
}

# Copy <src dir> into <dest dir>, adding and updating files, never deleting; dest must be one of the NAS exchange
# directories
nas_copy_to_nas() {  # <src dir> <dest dir>
  local src=$1 dst=$2
  case "$dst/" in
    "$NAS_ROOT"/logs/*|"$NAS_ROOT"/results/?*/*|"$NAS_ROOT"/artifacts/?*/*|"$NAS_ROOT"/caches/?*/*) ;;
    *) nas_die "refusing to copy to $dst (not a NAS exchange directory)" ;;
  esac
  mkdir -p "$dst" || nas_die "cannot create $dst"
  if [ "$NAS_RSYNC" = 1 ]; then rsync -rlt -- "$src/" "$dst/"
  else cp -rp -- "$src/." "$dst/"; fi || nas_die "copy $src -> $dst failed"
}

# Mirror the NAS sources into <scratch>/src (the scratch copy then equals the NAS copy)
nas_stage_in() {
  local src=$NAS_ROOT/src dst=$NAS_SCRATCH/src
  [ -f "$src/SOURCE_VERSION" ] || nas_die "no $src/SOURCE_VERSION (sync the sources with sync_to_server.sh first)"
  [ "$dst" = "$NAS_SCRATCH/src" ] || nas_die "internal: unexpected destination $dst"
  if [ "$NAS_RSYNC" = 1 ]; then
    rsync -rlt --delete -- "$src/" "$dst/" || nas_die "staging $src -> $dst failed"
  else
    rm -rf -- "$dst" && cp -rp -- "$src" "$dst" || nas_die "staging $src -> $dst failed"
  fi
  nas_log "sources staged: $(tr '\n' ' ' < "$dst/SOURCE_VERSION")"
}

# Copy the build logs written since <marker file> to <nas>/logs/
nas_copy_build_logs() {  # <marker file>
  local f n=0
  while IFS= read -r f; do
    cp -p -- "$f" "$NAS_ROOT/logs/" || nas_die "copy $f -> $NAS_ROOT/logs/ failed"; n=$((n + 1))
  done < <(find "$NAS_SCRATCH/logs" -maxdepth 1 -name "build_${NAS_MACHINE}_*.log" -newer "$1")
  nas_log "copied $n build log(s) to logs/"
}

# Campaigns started by this job (campaign.json records the Slurm job id)
nas_job_campaigns() {
  local f
  for f in "$NAS_SCRATCH"/results/*/campaign.json; do
    [ -f "$f" ] && grep -q "\"slurm_job_id\": \"$SLURM_JOB_ID\"" "$f" && basename "$(dirname "$f")"
  done
}

# Export one campaign's results to the NAS; with "artifacts" also its binary snapshot and kept caches
nas_export_campaign() {  # <campaign> [artifacts]
  local c=$1 d
  [[ $c =~ $NAS_CAMPAIGN_RE ]] || nas_die "invalid campaign name '$c'"
  [ -d "$NAS_SCRATCH/results/$c" ] || nas_die "no campaign $c in $NAS_SCRATCH/results"
  nas_copy_to_nas "$NAS_SCRATCH/results/$c" "$NAS_ROOT/results/$c"
  nas_log "exported results/$c ($(du -sh "$NAS_SCRATCH/results/$c" | cut -f1))"
  if [ "${2:-}" = artifacts ]; then
    for d in artifacts caches; do
      [ -d "$NAS_SCRATCH/$d/$c" ] || continue
      nas_copy_to_nas "$NAS_SCRATCH/$d/$c" "$NAS_ROOT/$d/$c"
      nas_log "exported $d/$c ($(du -sh "$NAS_SCRATCH/$d/$c" | cut -f1))"
    done
  fi
}
