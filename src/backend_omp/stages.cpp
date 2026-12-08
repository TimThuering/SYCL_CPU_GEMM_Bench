#include "stages.hpp"

#include <iterator>

#include "omp_stages/interchange.hpp"
#include "omp_stages/naive.hpp"
#include "omp_stages/packed.hpp"
#include "omp_stages/ref.hpp"
#include "omp_stages/regblock.hpp"
#include "omp_stages/variants/regblock_tile.hpp"

// Variants with an explicit vector type (vec_j*) can be left out of a build (-DBENCH_VEC_VARIANTS=OFF in CMake)
#ifndef BENCH_VEC_VARIANTS
#define BENCH_VEC_VARIANTS 1
#endif

namespace bench {

namespace {

// (stage, variant): stage names as in include/bench/stages.hpp; every stage has its "base" variant
const OmpStage stage_table[] = {
    {"ref", base_variant, "", "", kernels::omp::ref::workspace_bytes, kernels::omp::ref::run},
    {"naive", base_variant, "", "", kernels::omp::naive::workspace_bytes, kernels::omp::naive::run},
    {"interchange", base_variant, "", "", kernels::omp::interchange::workspace_bytes, kernels::omp::interchange::run},
    {"regblock", base_variant, "", "", kernels::omp::regblock::workspace_bytes, kernels::omp::regblock::run},
    {"packed", base_variant, "", "", kernels::omp::packed::workspace_bytes, kernels::omp::packed::run},
    // regblock: tile size / vector type along j (kernels/regblock_tile_body.hpp)
    {"regblock", "t4x8", "tile 4 x 8 as the base, through the variant code path (control: template parameters, shared tile function)",
     "all flows (control for the t* / vec_j variants)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run<4, 8, false>},
    {"regblock", "t4x4", "tile 4 x 4 instead of 4 x 8 (scalar: 24 values, fits the 32 FP registers)",
     "all flows (register spills of the 4 x 8 tile)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run<4, 4, false>},
    {"regblock", "t2x8", "tile 2 x 8 instead of 4 x 8 (scalar: 26 values, fits the 32 FP registers)",
     "all flows (register spills of the 4 x 8 tile)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run<2, 8, false>},
    {"regblock", "t4x6", "tile 4 x 6 instead of 4 x 8 (scalar: 34 values, ~29 with B streamed)",
     "all flows (register spills of the 4 x 8 tile)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run<4, 6, false>},
    {"regblock", "t8x4", "tile 8 x 4 instead of 4 x 8 (scalar: 44 values as the base, other shape)",
     "all flows (register spills of the 4 x 8 tile)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run<8, 4, false>},
    {"regblock", "t6x8", "tile 6 x 8 instead of 4 x 8 (scalar: 62 values; reference for vec_j_t6x8)",
     "all flows (register spills of the 4 x 8 tile)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run<6, 8, false>},
    // regblock: traversal (rows_*) and #pragma unroll (unroll_*)
    {"regblock", "rows_t4x8", "t4x8, one block row of tiles per work-item (j inner), work-group size 1",
     "all flows (same traversal of the tiles in every implementation)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run_rows<4, 8, false>},
    {"regblock", "unroll_t4x8", "t4x8 with #pragma unroll on the row / column loops of full tiles",
     "PoCL flows (accumulators in memory without unrolling)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run<4, 8, false, true>},
    {"regblock", "unroll_t8x4", "t8x4 with #pragma unroll on the row / column loops of full tiles",
     "PoCL flows (accumulators in memory without unrolling)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run<8, 4, false, true>},
    // regblock: column traversal (cols_*), k loop not vectorized (novk_*)
    {"regblock", "cols_t4x8", "t4x8, static loop over the block columns, i inner (= one tile column per thread chunk)",
     "all flows (same traversal: B strip reused per column)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run_cols<4, 8, false, false, false>},
    {"regblock", "cols_unroll_t4x8", "unroll_t4x8, static loop over the block columns, i inner",
     "all flows (same traversal: B strip reused per column)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run_cols<4, 8, false, true, false>},
    {"regblock", "novk_unroll_t4x8", "unroll_t4x8, k loop not vectorized (#pragma clang loop vectorize(disable))",
     "ACpp flows (k-vectorization of the scalar tile)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run<4, 8, false, true, true>},
    {"regblock", "cols_novk_unroll_t4x8", "novk_unroll_t4x8, static loop over the block columns, i inner (combination)",
     "ACpp flows (PoCL OpenCL behaviour: scalar tile, column walk)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run_cols<4, 8, false, true, true>},
    {"regblock", "fc_cols_novk_unroll_t4x8", "cols_novk_unroll_t4x8 with fast FP contraction in the tile (#pragma clang fp contract(fast))",
     "omp_twin (AdaptiveCpp compiles with -ffp-contract=fast by default)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run_cols<4, 8, false, true, true, true>},
    {"regblock", "nobr_cols_novk_unroll_t4x8", "cols_novk_unroll_t4x8 without the b_r array (B loaded directly in the multiply-add)",
     "dpcpp_pocl (B row kept in memory: store / reload every k step)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run_cols<4, 8, false, true, true, false, true>},
    {"regblock", "fc_nobr_cols_novk_unroll_t4x8", "nobr_cols_novk_unroll_t4x8 with fast FP contraction (FC + NOBR)",
     "all flows (one tile code for all: fc_ for the twin, nobr_ for the SPIR-V PoCL paths)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run_cols<4, 8, false, true, true, true, true>},
    {"regblock", "fc_cols_s1_novk_unroll_t4x8", "fc_cols_novk_unroll_t4x8 with schedule(static, 1) over the block columns (twin only)",
     "diagnostic: omp_twin vs acpp_generic (hand-out order of the columns)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run_cols_s1<4, 8, false, true, true, true>},
    {"regblock", "fc_cols_dyn_novk_unroll_t4x8", "fc_cols_novk_unroll_t4x8 with schedule(dynamic, 1) over the block columns (twin only)",
     "diagnostic: omp_twin vs acpp_generic (hand-out order of the columns)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run_cols_dyn<4, 8, false, true, true, true>},
    {"regblock", "fc_cols_guided_novk_unroll_t4x8", "fc_cols_novk_unroll_t4x8 with schedule(guided) over the block columns (twin only)",
     "diagnostic: omp_twin vs acpp_generic (hand-out order of the columns)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run_cols_guided<4, 8, false, true, true, true>},
    {"regblock", "rows_s1_vec_j", "rows_vec_j with schedule(static, 1) over the block rows (twin only)",
     "diagnostic: neighbouring rows at the same time, no load balancing",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run_rows_s1<4, 8, true>},
    {"regblock", "rows_dyn4_vec_j", "rows_vec_j with schedule(dynamic, 4) over the block rows (twin only)",
     "diagnostic: load balancing in blocks of 4 rows",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run_rows_dyn4<4, 8, true>},
#if BENCH_VEC_VARIANTS
    {"regblock", "vec_j", "4 x 8 tile, accumulator rows and B row segment as vectors of 8 doubles",
     "all flows (vectorization along j instead of k)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run<4, 8, true>},
    {"regblock", "vec_j_t6x8", "6 x 8 tile, accumulator rows and B row segment as vectors of 8 doubles",
     "all flows (vectorization along j instead of k)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run<6, 8, true>},
    {"regblock", "rows_vec_j", "vec_j, one block row of tiles per work-item (j inner), work-group size 1",
     "all flows (same traversal of the tiles in every implementation)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run_rows<4, 8, true>},
    {"regblock", "rows_dyn_vec_j", "rows_vec_j with schedule(dynamic, 1) over the block rows (twin only)",
     "diagnostic: static vs dynamic hand-out of the block rows (PoCL hands out work-groups dynamically)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run_rows_dyn<4, 8, true>},
    {"regblock", "unroll_vec_j", "vec_j with #pragma unroll on the row loops of full tiles",
     "PoCL flows (accumulators in memory without unrolling)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run<4, 8, true, true>},
    {"regblock", "cols_vec_j", "vec_j, static loop over the block columns, i inner",
     "all flows (same traversal: B strip reused per column)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run_cols<4, 8, true, false, false>},
    {"regblock", "cols_unroll_vec_j", "unroll_vec_j, static loop over the block columns, i inner",
     "PoCL flows (explicit vector tile with the column walk, no SLP vectorizer needed)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run_cols<4, 8, true, true, false>},
    {"regblock", "cols_vec4n_ext_j", "4 x 8 tile, 8 named accumulators as vectors of 4 doubles in the compiler's vector extension (vector_size; workaround, not standard)",
     "omp_twin (no vector type in standard C++ / OpenMP; #pragma omp simd does not keep the tile in registers)",
     kernels::omp::regblock_tile::workspace_bytes, kernels::omp::regblock_tile::run_cols_vec4n_ext},
#endif
};

} // namespace

const OmpStage* find_stage(std::string_view name, std::string_view variant) {
  for (const auto& s : stage_table)
    if (s.name == name && s.variant == variant) return &s;
  return nullptr;
}

std::vector<StageVariantInfo> registered_stages() {
  std::vector<StageVariantInfo> out;
  for (const auto& s : stage_table) out.push_back({s.name, s.variant, s.description, s.target});
  return out;
}

} // namespace bench
