#!/bin/bash -l
#SBATCH --job-name=gemm-build
#SBATCH --nodelist=ipvs-epyc1
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# Builds and tests flows on a machine with a scratch working copy (see nas.sh): copies the NAS sources to scratch,
# runs build.sh there, copies the build logs back to <nas>/logs/. Submit from the benchmark directory on the NAS:
#   cd ~/scripts/SYCL_RISC_V_Project/GEMM_Benchmark
#   sbatch src/scripts/server/nas_build.sbatch [flow ...]
#   sbatch --export=ALL,GB_CLEAN=1 src/scripts/server/nas_build.sbatch
set -uo pipefail
source "${SLURM_SUBMIT_DIR:?}/src/scripts/server/nas.sh" || exit 1
nas_init
nas_stage_in
marker=$NAS_SCRATCH/logs/.nas_build_$SLURM_JOB_ID; : > "$marker"
cd "$NAS_SCRATCH" || nas_die "cannot enter $NAS_SCRATCH"
bash src/scripts/server/build.sh "$@"
rc=$?
nas_copy_build_logs "$marker"
rm -f "$marker"
exit $rc
