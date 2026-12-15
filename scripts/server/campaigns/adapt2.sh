# AdaptiveCpp adaptivity level 2 (llvm22 stack, before the final campaigns). Level 1 (default) JIT-compiles with what
# the first launch shows (group size, int global sizes, pointer alignment, noalias); level 2 additionally hardwires
# kernel arguments that had the same value in > 80 % of the calls and in an earlier application run (appdb), e.g. N
# and the leading dimensions. Our runs normally start with an empty cache, so level 2 never acts.
# Question: does level 2 with a primed cache change the SSCP flows (acpp_generic, acpp_pocl)?
#   acpp_X          fresh cache, level 1 (as in all campaigns)    } priming alone (cache reuse, no new specialization)
#   acpp_X_adapt1   3 priming runs, then level 1                  }
#   acpp_X_adapt2   3 priming runs, then level 2                  } level 2 alone (both primed)
# Points: S1 / S2 base (simple kernels, constant N / ld could matter most), S3 base, one scalar intermediate step and
# the final tile; acpp_pocl with its S1 fix (explicit_wg) and its own S3 step (nobr_). Expectation: little or no
# change in S3 final (the tile is explicit), possibly in S1 / S2 / S3 base. 3 processes per point; the priming runs
# are in prime/ (prime.tsv). The kept caches (caches/<campaign>/prime/) contain the specialized kernels.
#   sbatch -p peak --nodelist=mc-peak-1 --time=01:30:00 src/scripts/server/campaign.sbatch src/scripts/server/campaigns/adapt2.sh
CAMPAIGN_TAG=check
CAMPAIGN_NAME=adapt2
STACK=llvm22
CONFIGS=()
for f in acpp_generic acpp_generic_adapt1 acpp_generic_adapt2; do
  CONFIGS+=("$f naive base" "$f interchange base" "$f regblock base" "$f regblock cols_novk_unroll_t4x8"
            "$f regblock cols_vec4n_ext_j")
done
for f in acpp_pocl acpp_pocl_adapt1 acpp_pocl_adapt2; do
  CONFIGS+=("$f naive explicit_wg" "$f interchange base" "$f regblock base" "$f regblock nobr_cols_novk_unroll_t4x8"
            "$f regblock cols_vec4n_ext_j")
done
PRIME=3
PRIME_FLOWS="acpp_generic_adapt1 acpp_generic_adapt2 acpp_pocl_adapt1 acpp_pocl_adapt2"
SIZES=("1000 1000 1000")
THREADS="node"
REPS=3
GEMM_ARGS=(--warmup 20 --reps 40)
RUN_TIMEOUT=600
