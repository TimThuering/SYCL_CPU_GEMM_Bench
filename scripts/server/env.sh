# Common environment of the server scripts (sourced).
#
# Directory layout on the server (GB_ROOT = parent of the synced src/):
#   $GB_ROOT/src/       synced sources (scripts/local/sync_to_server.sh)
#   $GB_ROOT/build/<machine>/<flow>/   (third-party sources fetched by CMake FetchContent per build;
#                                       software stack llvm22: build/<machine>_llvm22/<flow>/)
#   $GB_ROOT/results/<campaign>/
#   $GB_ROOT/logs/

GB_SERVER_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GB_SRC=$(cd "$GB_SERVER_DIR/../.." && pwd)
GB_ROOT=$(cd "$GB_SRC/.." && pwd)
GB_BUILD_ROOT=$GB_ROOT/build
GB_RESULTS=$GB_ROOT/results
GB_LOGS=$GB_ROOT/logs

die() { echo "error: $*" >&2; exit 1; }
log() { echo "[$(date '+%H:%M:%S')] $*"; }

# Machine from the host name (GB_MACHINE overrides)
if [ -z "${GB_MACHINE:-}" ]; then
  case "$(hostname -s)" in
    mc-peak-*)  GB_MACHINE=peak ;;
    mc-blade-*) GB_MACHINE=blade ;;
    ipvs-epyc1) GB_MACHINE=epyc7742 ;;
    *) die "unknown host $(hostname -s): run on a compute node, or set GB_MACHINE" ;;
  esac
fi
[ -f "$GB_SERVER_DIR/machines/$GB_MACHINE.sh" ] || die "no machine profile machines/$GB_MACHINE.sh"

# Software stack = the module set of all flows (flows.sh, flow_modules):
#   llvm21 (default)  LLVM 21.1.8, AdaptiveCpp 88ae0ef, PoCL 7.2 on LLVM 21
#   llvm22            LLVM 22.1.8, AdaptiveCpp f93989d, PoCL 7.2 on LLVM 22 (DPC++ 7.1.0 in both)
# Selected with GB_STACK=<stack> in the environment or STACK=<stack> in a campaign definition (campaign.sh).
# Each stack builds into its own directory and writes its own build logs: GB_BUILD_TAG = <machine> | <machine>_llvm22.
GB_STACK_FROM_ENV=${GB_STACK:-}
gb_set_stack() {  # <stack>
  case $1 in
    llvm21) GB_BUILD_TAG=$GB_MACHINE ;;
    llvm22) GB_BUILD_TAG=${GB_MACHINE}_llvm22 ;;
    *) die "unknown software stack '$1' (llvm21 | llvm22)" ;;
  esac
  export GB_STACK=$1
  GB_BUILD=$GB_BUILD_ROOT/$GB_BUILD_TAG
}
gb_set_stack "${GB_STACK:-llvm21}"

# Environment modules
if ! type module >/dev/null 2>&1; then
  for f in /usr/share/Modules/init/bash /etc/profile.d/modules.sh; do
    if [ -f "$f" ]; then source "$f"; break; fi
  done
fi
type module >/dev/null 2>&1 || die "no module command on $(hostname -s)"

# -march string for the AOT flows from the ISA string in /proc/cpuinfo, keeping only the extensions
# the clang in PATH accepts. gb_native_march vec|novec (novec: without V and all zv* extensions).
gb_native_march() {
  local kind=$1 isa base e s
  isa=$(grep -m1 '^isa' /proc/cpuinfo | sed 's/^isa[[:space:]]*:[[:space:]]*//')
  [ -n "$isa" ] || die "no ISA string in /proc/cpuinfo"
  base=${isa%%_*}
  local exts=(); IFS=_ read -r -a exts <<< "${isa#"$base"}"; exts=("${exts[@]:1}")
  if [ "$kind" = novec ]; then
    base="rv64$(echo "${base#rv64}" | tr -d v)"
    local keep=(); for e in "${exts[@]}"; do case $e in zv*) ;; *) keep+=("$e") ;; esac; done
    exts=("${keep[@]}")
  fi
  march_ok() { clang -march="$1" -c -x c /dev/null -o /dev/null 2>/dev/null; }
  s=$base
  for e in "${exts[@]}"; do march_ok "${s}_$e" && s="${s}_$e"; done
  echo "-march=$s"
}

# Command prefix that confines one benchmark process to t threads' CPUs -> array GB_LAUNCH (used by run_one.sh).
# Default: taskset to gb_cpu_list of the machine profile; a profile may redefine it (e.g. a Slurm job step).
gb_launcher() {  # <threads>
  local l; l=$(gb_cpu_list "$1") || return 1
  GB_LAUNCH=(taskset -c "$l")
}

source "$GB_SERVER_DIR/machines/$GB_MACHINE.sh"
source "$GB_SERVER_DIR/flows.sh"
