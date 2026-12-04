#!/usr/bin/env bash
# Copies campaign results from the server (through the sshfs mount) into the local analysis directory,
# sorted by the campaign tag (campaign name = <date>_<tag>_<name>):
#
#   S1 .. S4  -> $ANALYSIS_DIR/data/dev/S1_naive | S2_interchange | S3_regblock | S4_packed/<campaign>/
#   final     -> $ANALYSIS_DIR/data/final/<campaign>/
#   other     -> $ANALYSIS_DIR/data/dev/<tag>/<campaign>/     (e.g. smoke)
# A target with TARGET_DATA[<target>]=<name> in targets.local.sh (other machines, e.g. x86) is sorted the same way
# below $ANALYSIS_DIR/data/<name>/ and $ANALYSIS_DIR/artifacts/<name>/ instead, so its results never mix with the
# ones of the targets without it.
#
#   scripts/local/pull_results.sh <target> [--apply] [--full] [--artifacts campaign ...] [campaign ...]
#
#   (default)    dry run: lists what would be copied
#   --apply      copy
#   --full       walk every campaign again, also the finished ones that were pulled completely before
#   --artifacts  also copy the binary snapshot (server artifacts/<campaign>/: binaries, build configs, build logs)
#                and kept caches (server caches/<campaign>/, KEEP_CACHES=1) to $ANALYSIS_DIR/artifacts/<campaign>/
#                (bin/, logs/, caches/<flow>/<run>/); only for campaigns named on the command line
#   campaign     only these campaigns (default: all on the server)
#
# Finished campaigns are pulled once: after a complete, successful pull of a campaign whose campaign.json has an end
# time, a marker (.pull_complete, .pull_complete_artifacts) with the SHA-256 of the server's campaign.json is written
# into the local copy. Later pulls read only the server's campaign.json for such a campaign and skip it if it is
# unchanged (running campaigns are walked every time, new files are added). --full ignores the markers.
#
# Safety: the server is only read (rsync source, no write options); nothing is ever deleted (neither on the server nor
# locally); local files that are newer than the server's copy are never overwritten (--update); campaign names are
# checked against <date>_<tag>_<name>; every destination must lie inside $ANALYSIS_DIR.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

target=""; apply=0; artifacts=0; full=0; only=()
for a in "$@"; do
  case $a in
    --apply) apply=1 ;;
    --artifacts) artifacts=1 ;;
    --full) full=1 ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    -*) die "unknown option $a" ;;
    *) if [ -z "$target" ]; then target=$a; else only+=("$a"); fi ;;
  esac
done
[ -n "$target" ] || die "usage: $0 <target> [--apply] [--full] [--artifacts campaign ...] [campaign ...]"
[ "$artifacts" = 0 ] || [ ${#only[@]} -gt 0 ] ||
  die "--artifacts needs the campaign names (binaries and kept caches are large; name the campaigns to pull)"
resolve_target "$target"

results=$SERVER_DIR/results
[ -d "$results" ] || die "no results directory $results"
[ -n "${ANALYSIS_DIR:-}" ] || die "ANALYSIS_DIR not set in targets.local.sh"
[ -d "$ANALYSIS_DIR" ] || die "ANALYSIS_DIR $ANALYSIS_DIR does not exist"
analysis_root=$(realpath -e -- "$ANALYSIS_DIR")
[ "$analysis_root" != "/" ] && [ "$analysis_root" != "$(realpath -e -- "$HOME")" ] ||
  die "ANALYSIS_DIR must be a dedicated directory, not $analysis_root"

# Per-target data root (TARGET_DATA in targets.local.sh, optional): data/<name>/..., artifacts/<name>/...
data_name=""
if declare -p TARGET_DATA > /dev/null 2>&1; then data_name=${TARGET_DATA[$target]:-}; fi
[ -z "$data_name" ] || [[ $data_name =~ ^[A-Za-z0-9_-]+$ ]] || die "invalid TARGET_DATA[$target]='$data_name'"
data_rel=data${data_name:+/$data_name}
art_rel=artifacts${data_name:+/$data_name}
[ -z "$data_name" ] || echo "target $target: results -> $data_rel/, artifacts -> $art_rel/"

CAMPAIGN_RE='^[0-9]{4}-[0-9]{2}-[0-9]{2}_[A-Za-z0-9]+_[A-Za-z0-9-]+$'

subdir_for() {  # <campaign> -> data subdirectory
  local tag; tag=$(echo "$1" | cut -d_ -f2)
  case $tag in
    S1) echo dev/S1_naive ;;
    S2) echo dev/S2_interchange ;;
    S3) echo dev/S3_regblock ;;
    S4) echo dev/S4_packed ;;
    final) echo final ;;
    *) echo "dev/$tag" ;;
  esac
}

# Destination inside $ANALYSIS_DIR (resolved without following a not yet existing tail)
check_dest() {  # <path>
  local p; p=$(realpath -m -- "$1")
  case $p in "$analysis_root"/*) ;; *) die "destination $1 is outside $analysis_root" ;; esac
}

# SHA-256 of a campaign's campaign.json on the server (empty if missing); the only file read for skipped campaigns
server_state() {  # <campaign>
  local f=$results/$1/campaign.json
  if [ -f "$f" ]; then sha256sum < "$f" | cut -d' ' -f1; fi
}

finished() {  # <campaign>: the server's campaign.json has an end time (campaign.sh writes "end": null while running)
  grep -q '"end": "' "$results/$1/campaign.json" 2>/dev/null
}

is_complete() {  # <marker file> <state>: marker exists and matches the server's campaign.json
  [ "$full" = 0 ] && [ -n "$2" ] && [ -f "$1" ] && [ "$(head -n1 "$1")" = "$2" ]
}

# rsync from the server (read only) into a local directory; prints the number of new or changed files.
# Fails (and the script stops, without a marker) if rsync fails.
pull() {  # <source dir> <dest dir>
  local out rc
  check_dest "$2"
  [ "$apply" = 1 ] && mkdir -p -- "$2"
  out=$(mktemp)
  rc=0
  rsync -rlt --update --modify-window=1 "${dry[@]}" --out-format='%n' -- "$1/" "$2/" > "$out" || rc=$?
  if [ "$rc" != 0 ]; then rm -f "$out"; die "rsync failed (exit $rc): $1 -> $2"; fi
  grep -vc '/$' "$out" || true
  rm -f "$out"
}

mark() {  # <marker file> <state> [<local campaign.json>]: only after a successful --apply pull of a finished
  # campaign, and only if the local campaign.json is byte-identical to the server's (else a newer local copy was kept
  # by --update and the campaign is not marked: warning, walked again next time)
  [ "$apply" = 1 ] && [ -n "$2" ] || return 0
  check_dest "$1"
  if [ -n "${3:-}" ] && [ "$(sha256sum < "$3" 2>/dev/null | cut -d' ' -f1)" != "$2" ]; then
    echo "  warning: $3 differs from the server's campaign.json (local copy kept, campaign not marked complete)" >&2
    return 0
  fi
  printf '%s\n# SHA-256 of the server campaign.json at the last complete pull, %s\n' "$2" "$(date '+%F %T')" > "$1"
}

if [ ${#only[@]} -gt 0 ]; then
  campaigns=("${only[@]}")
else
  mapfile -t campaigns < <(find "$results" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort)
fi
[ ${#campaigns[@]} -gt 0 ] || { echo "no campaigns in $results"; exit 0; }
for c in "${campaigns[@]}"; do
  [[ $c =~ $CAMPAIGN_RE ]] || die "invalid campaign name '$c' (expected <date>_<tag>_<name>)"
  [ -d "$results/$c" ] || die "no campaign $c in $results"
done

dry=(--dry-run); [ "$apply" = 1 ] && dry=()
[ "$apply" = 0 ] && echo "dry run (use --apply to copy)"
skipped=0
for c in "${campaigns[@]}"; do
  state=""; if finished "$c"; then state=$(server_state "$c"); fi
  dest=$ANALYSIS_DIR/$data_rel/$(subdir_for "$c")/$c
  if is_complete "$dest/.pull_complete" "$state"; then
    skipped=$((skipped + 1))
  else
    n=$(pull "$results/$c" "$dest")
    status=running; [ -n "$state" ] && status=finished
    echo "  $c -> $data_rel/$(subdir_for "$c")/$c  ($n new or changed files, $status)"
    mark "$dest/.pull_complete" "$state" "$dest/campaign.json"
  fi

  if [ "$artifacts" = 1 ]; then
    adest=$ANALYSIS_DIR/$art_rel/$c
    if is_complete "$adest/.pull_complete_artifacts" "$state"; then
      echo "      $art_rel/$c: complete, skipped"
      continue
    fi
    for src in "$SERVER_DIR/artifacts/$c" "$SERVER_DIR/caches/$c"; do
      [ -d "$src" ] || continue
      sub=""; [[ $src == */caches/* ]] && sub=caches
      n=$(pull "$src" "$adest${sub:+/$sub}")
      echo "      + ${src#"$SERVER_DIR"/} -> $art_rel/$c${sub:+/$sub}  ($n new or changed files)"
    done
    if [ -d "$adest" ]; then mark "$adest/.pull_complete_artifacts" "$state"; fi
  fi
done
[ "$skipped" = 0 ] || echo "  ($skipped finished campaign(s) already complete locally, skipped; --full to walk them again)"
