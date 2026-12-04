# Machine profile: ipvs-epyc1 (2x AMD EPYC 7742, Zen 2, 2 x 64 cores, SMT 2, AVX2, 2 NUMA nodes = 2 sockets)
#
# Runs use socket 0 only: 64 cores (as SG2044), CPUs 0-63 = one hardware thread per core of socket 0
# (CPUs 128-255 are the SMT siblings of 0-127). Jobs still take the whole node (sbatch --exclusive).
# "node" in campaign definitions therefore means these 64 cores as well.
#
# Storage: the scratch copy is GB_ROOT (sources, builds, results, caches, temporary files); the NAS project
# directory (GB_NAS_ROOT) only gets the synced sources, job logs and the exported results.

GB_PARTITION=""                                              # default partition
GB_MODULE_TREE=$HOME/scripts/SYCL_RISC_V_Project/.modulefiles_epyc7742
GB_SCRATCH_ROOT=/data/scratch/sse/thueritm/SYCL_RISC_V_Project
GB_NAS_ROOT=$HOME/scripts/SYCL_RISC_V_Project/GEMM_Benchmark
GB_THREADS_NODE=64
GB_THREADS_SOCKET=64

GB_FLOWS="acpp_omp_accel acpp_omp_libonly acpp_generic acpp_pocl dpcpp_native dpcpp_native_novecz dpcpp_pocl omp_twin opencl_pocl"

# ---- storage: only the scratch copy, never the NAS ------------------------------------------------------------
[ "$GB_ROOT" = "$GB_SCRATCH_ROOT/GEMM_Benchmark" ] ||
  die "on $GB_MACHINE the scripts run from the scratch copy $GB_SCRATCH_ROOT/GEMM_Benchmark, not from $GB_ROOT"
case "$(stat -f -c %T "$GB_ROOT")" in
  nfs*|cifs|smb*|fuse*) die "$GB_ROOT is on a network file system" ;;
esac
[ -d "$GB_MODULE_TREE" ] || die "no module tree $GB_MODULE_TREE"
# Temporary files and tool caches (also those written at build time) on scratch, not in the NAS home
export TMPDIR=$GB_SCRATCH_ROOT/tmp XDG_CACHE_HOME=$GB_SCRATCH_ROOT/cache
export ACPP_APPDB_DIR=$GB_SCRATCH_ROOT/cache/acpp-appdb POCL_CACHE_DIR=$GB_SCRATCH_ROOT/cache/pocl
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$ACPP_APPDB_DIR" "$POCL_CACHE_DIR" || die "cannot create the scratch directories"

# ---- CPU set: CPUs 0 .. GB_THREADS_SOCKET-1 must be usable (Slurm mask) and be distinct cores of socket 0 -------
gb_check_cpus() {
  local allowed n=$GB_THREADS_SOCKET
  allowed=$(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status)
  awk -v list="$allowed" -v n="$n" 'BEGIN {
      k = split(list, parts, ",")
      for (i = 1; i <= k; i++) { m = split(parts[i], ab, "-"); hi = (m == 2) ? ab[2] : ab[1]
                                 for (c = ab[1]; c <= hi; c++) ok[c] = 1 }
      for (c = 0; c < n; c++) if (!ok[c]) { print "CPU " c " is not in the allowed set (" list ")"; exit 1 } }' ||
    die "Slurm CPU mask does not contain CPUs 0-$((n - 1)) (submit with --exclusive)"
  local c d pkg core seen=" "
  for ((c = 0; c < n; c++)); do
    d=/sys/devices/system/cpu/cpu$c/topology
    pkg=$(<"$d/physical_package_id"); core=$(<"$d/core_id")
    [ "$pkg" = 0 ] || die "CPU $c is on socket $pkg, expected socket 0"
    case "$seen" in *" $core "*) die "CPU $c shares core $core with a lower CPU (SMT sibling)" ;; esac
    seen+="$core "
  done
}
gb_check_cpus

# CPU list for t threads (taskset): cores 0 .. t-1 of socket 0
gb_cpu_list() {
  if [ "$1" -gt "$GB_THREADS_SOCKET" ]; then
    echo "error: $1 threads: only socket 0 ($GB_THREADS_SOCKET cores) is used on $GB_MACHINE" >&2; return 1
  fi
  echo "0-$(($1 - 1))"
}

# Every benchmark process is its own Slurm job step inside the exclusive job: t cores, one hardware thread per core,
# filled from socket 0 / core 0 on (block distribution; gives CPUs 0 .. t-1, also needed by PoCL's POCL_AFFINITY,
# which pins worker i to CPU i), memory bound to NUMA node 0. epyc7742_step.sh checks the CPU set and the memory
# binding inside the step and refuses to run otherwise. (Slurm binds but does not restrict steps of an exclusive job
# by cgroup; the runtimes keep the binding: OpenMP and Native CPU inherit it, PoCL pins inside it.)
gb_launcher() {  # <threads>
  gb_cpu_list "$1" > /dev/null || return 1
  [ -n "${SLURM_JOB_ID:-}" ] || { echo "error: on $GB_MACHINE runs need a Slurm job (job step per run)" >&2; return 1; }
  GB_LAUNCH=(srun --nodes=1 --ntasks=1 --cpus-per-task="$1" --hint=nomultithread --distribution=block:block
             --mem-bind=local --exact --quiet bash "$GB_SERVER_DIR/machines/epyc7742_step.sh" "$1")
}

# ISA flags: Zen 2 for all flows (host code and the AOT device code of Native CPU; the JIT flows choose at run time)
gb_arch() { echo "-march=znver2"; }
