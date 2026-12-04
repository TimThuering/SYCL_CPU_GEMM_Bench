#!/usr/bin/env bash
# Runs inside the Slurm job step of one benchmark process on ipvs-epyc1 (see gb_launcher in epyc7742.sh):
# checks that the step got exactly the intended CPU set and memory binding, then replaces itself by the command.
#   epyc7742_step.sh <threads> <command ...>
# Expected: CPUs 0 .. threads-1 (one hardware thread per core of socket 0; the topology is checked by the profile),
# memory bound to NUMA node 0. Anything else: exit 3 (ERROR) without running the command.
t=$1; shift
want="0-$((t - 1))"; [ "$t" = 1 ] && want=0
have=$(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status)
[ "$have" = "$want" ] || { echo "error: job step CPUs [$have], expected [$want]" >&2; exit 3; }
mem=$(numactl --show | awk '/^membind:/{$1=""; sub(/^ /, ""); print}')
[ "$mem" = 0 ] || { echo "error: job step memory binding [$mem], expected node 0" >&2; exit 3; }
exec "$@"
