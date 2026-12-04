#!/bin/bash -l
#SBATCH --job-name=gemm-export
#SBATCH --nodelist=ipvs-epyc1
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# Exports campaigns from the scratch working copy to the NAS again (see nas.sh), e.g. after a job was killed before
# its own export, or with --artifacts for the binary snapshot (artifacts/<campaign>/, ~10 MB) and kept caches
# (caches/<campaign>/, KEEP_CACHES=1 campaigns). Copies only, nothing is deleted. Submit from the benchmark directory
# on the NAS:
#   cd ~/scripts/SYCL_RISC_V_Project/GEMM_Benchmark
#   sbatch src/scripts/server/nas_export.sbatch [--artifacts] <campaign> [<campaign> ...]
# (exclusive like the other jobs, so it never runs next to a measurement)
set -uo pipefail
artifacts=""; campaigns=()
for a in "$@"; do
  case $a in --artifacts) artifacts=artifacts ;; -*) echo "unknown option $a"; exit 2 ;; *) campaigns+=("$a") ;; esac
done
[ ${#campaigns[@]} -gt 0 ] || { echo "usage: sbatch src/scripts/server/nas_export.sbatch [--artifacts] <campaign> ..."; exit 2; }
source "${SLURM_SUBMIT_DIR:?}/src/scripts/server/nas.sh" || exit 1
nas_init
for c in "${campaigns[@]}"; do nas_export_campaign "$c" $artifacts; done
