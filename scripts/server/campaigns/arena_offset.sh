# S3 test: does the arena's address mod page explain the PoCL lead in the S3 finals? PoCL hands out 128-byte
# aligned memory (base mod 4096 = 128), all other flows page-aligned memory (0). With --arena-offset every flow gets
# the same base mod page (one extra page is allocated, the arena starts at the first address in it with that page
# offset). Final S3 configuration of every flow with a vector tile, N=1000 unpadded.
# Expected if the alignment is the cause: at offset 128 the OpenMP-based flows reach the PoCL level (178-181), at
# offset 0 the PoCL flows drop to the OpenMP level (168-173); otherwise both offsets as without the option.
# Options (environment):
#   OFFSET  none | 0 | 128   (none: without --arena-offset, same-day reference)
#   T       64 | 1           (threads; 1 = core 0, iterations as in final_t1.sh)
#   sbatch -p peak --nodelist=mc-peak-1 --time=01:00:00 --export=ALL,OFFSET=128,T=64 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/arena_offset.sh
# Runtime: ~8 min per part at 64 threads, ~6 min at 1 thread.
OFFSET=${OFFSET:-}
T=${T:-64}
case $OFFSET in
  none) offset_args=() ;;
  0|128) offset_args=(--arena-offset "$OFFSET" --require-alignment) ;;
  *) echo "arena_offset.sh: OFFSET must be none, 0 or 128 (got '$OFFSET')" >&2; exit 1 ;;
esac
case $T in
  64) GEMM_ARGS=(--warmup 50 --reps 50 "${offset_args[@]}") ;;
  1)  GEMM_ARGS=(--warmup 2 --reps 5 "${offset_args[@]}") ;;
  *) echo "arena_offset.sh: T must be 64 or 1 (got '$T')" >&2; exit 1 ;;
esac
CAMPAIGN_TAG=S3
CAMPAIGN_NAME=aoff${OFFSET}t$T
STACK=llvm22
CONFIGS=("omp_twin regblock cols_vec4n_ext_j" "acpp_omp_accel regblock cols_vec4n_ext_j"
         "acpp_omp_libonly regblock cols_vec4n_ext_j" "acpp_generic regblock cols_vec4n_ext_j"
         "acpp_pocl regblock cols_vec4n_ext_j" "opencl_pocl regblock vec4n_j" "dpcpp_pocl_fma regblock vec4n_j"
         "dpcpp_native_novecz_fma regblock cols_vec4n_j")
SIZES=("1000 1000 1000")
THREADS="$T"
REPS=3
RUN_TIMEOUT=900
