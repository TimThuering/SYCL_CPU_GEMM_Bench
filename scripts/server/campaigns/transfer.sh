# Transferability campaigns: do the effects found on SG2044 also appear on x86 (ipvs-epyc1)? The configurations are the
# ones of the SG2044 finals (final.sh, final_t1.sh; read from there, so both machines run the same list), unchanged:
# nothing is tuned for x86. Compared is the effect of a step within one flow (with / without), not flow against flow.
# Software stack llvm22, 5 processes per configuration, page-aligned arena in every flow.
# On ipvs-epyc1 "node" = the 64 cores of socket 0 (machines/epyc7742.sh: one job step per run on CPUs 0 .. threads-1 with
# memory of NUMA node 0, checked in every run).
# Results are sorted into the final/ directory of the machine (tag "final"), names tr<part>.
# Options (environment):
#   PART    ipvs-epyc1:           s1 | s2 | s2slow | s3 | s3native     64 threads, N=1000, as final.sh
#                                 t1s1 | t1s2 | t1s2slow | t1s3        1 thread, N=1000, as final_t1.sh
#           ipvs-epyc1 and peak:  s3n2000                              64 threads, N=2000 (--ld-pad 8), all S3 steps
#                                                                      (s3 + s3native)
#
# Iterations: x86 at N=1000 needs a long warm-up (F-S3-35: OpenMP flows still get faster after 10 iterations, stable
# after 200). N=2000 on x86: iterations of ~18 ms, long enough that a fixed cost per kernel launch (~1.2 ms in PoCL and
# Native CPU, F-S3-36) does not hide the effects; 96 MB of data fill the same share of the L3 as N=1000 on SG2044.
# N=2000 on peak: iterations as in final_sizes.sh.
#
#   ipvs-epyc1 (NAS directory): sbatch --export=ALL,PART=s1 src/scripts/server/nas_campaign.sbatch src/scripts/server/campaigns/transfer.sh
#   peak: sbatch -p peak --nodelist=mc-peak-1 --time=04:00:00 --export=ALL,PART=s3n2000 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/transfer.sh
PART=${PART:-}
transfer_part=$PART
transfer_dir=$(dirname "${BASH_SOURCE[0]}")
case $transfer_part in
  s1|s2|s2slow|s3|s3native|t1s1|t1s2|t1s2slow|t1s3)
    if [ "$GB_MACHINE" != epyc7742 ]; then
      echo "transfer.sh: PART=$transfer_part is for ipvs-epyc1 (on $GB_MACHINE: final.sh / final_t1.sh)" >&2; exit 1
    fi ;;
  s3n2000) ;;
  *) echo "transfer.sh: unknown PART '$transfer_part' (see the header)" >&2; exit 1 ;;
esac

# Configurations of the SG2044 finals
case $transfer_part in
  t1*)
    PART=${transfer_part#t1}
    source "$transfer_dir/final_t1.sh" ;;
  s3n2000)
    PART=s3native
    source "$transfer_dir/final.sh"
    transfer_configs=("${CONFIGS[@]}")
    PART=s3
    source "$transfer_dir/final.sh"
    CONFIGS+=("${transfer_configs[@]}") ;;
  *)
    source "$transfer_dir/final.sh" ;;
esac
PART=$transfer_part

# Iterations
case $transfer_part in
  s1|s2)         GEMM_ARGS=(--warmup 200 --reps 40) ;;
  s3|s3native)   GEMM_ARGS=(--warmup 200 --reps 50) ;;
  s2slow)        GEMM_ARGS=(--warmup 1 --reps 3) ;;
  t1s1)          GEMM_ARGS=(--warmup 2 --reps 5) ;;
  t1s2)          GEMM_ARGS=(--warmup 10 --reps 10) ;;
  t1s2slow)      GEMM_ARGS=(--warmup 1 --reps 3) ;;
  t1s3)          GEMM_ARGS=(--warmup 20 --reps 20) ;;
  s3n2000)
    if [ "$GB_MACHINE" = epyc7742 ]; then GEMM_ARGS=(--warmup 50 --reps 30); else GEMM_ARGS=(--warmup 20 --reps 20); fi
    GEMM_ARGS+=(--ld-pad 8)
    SIZES=("2000 2000 2000") ;;
esac
GEMM_ARGS+=(--arena-offset 0 --require-alignment)
CAMPAIGN_TAG=final; CAMPAIGN_NAME=tr$transfer_part; REPS=5
RUN_TIMEOUT=900
