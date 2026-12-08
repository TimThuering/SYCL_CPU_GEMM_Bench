#include "stages.hpp"

#include <iterator>

#include "sycl_stages/interchange.hpp"
#include "sycl_stages/naive.hpp"
#include "sycl_stages/packed.hpp"
#include "sycl_stages/ref.hpp"
#include "sycl_stages/regblock.hpp"
#include "sycl_stages/variants/interchange_explicit_wg.hpp"
#include "sycl_stages/variants/naive_explicit_wg.hpp"
#include "sycl_stages/variants/regblock_tile.hpp"

// Variants with an explicit vector type (vec_j*) can be left out of a build (-DBENCH_VEC_VARIANTS=OFF in CMake)
#ifndef BENCH_VEC_VARIANTS
#define BENCH_VEC_VARIANTS 1
#endif

namespace bench {

namespace {

// (stage, variant): stage names as in include/bench/stages.hpp; every stage has its "base" variant
const SyclStage stage_table[] = {
    {"ref", base_variant, "", "", kernels::ref::workspace_bytes, kernels::ref::run},
    {"naive", base_variant, "", "", kernels::naive::workspace_bytes, kernels::naive::run},
    {"interchange", base_variant, "", "", kernels::interchange::workspace_bytes, kernels::interchange::run},
    {"regblock", base_variant, "", "", kernels::regblock::workspace_bytes, kernels::regblock::run},
    {"packed", base_variant, "", "", kernels::packed::workspace_bytes, kernels::packed::run},
    // Variants (docs/variants.md)
    {"naive", "explicit_wg", "nd_range launch with an explicit work-group size 1 x (divisor of N <= 1024)",
     "acpp_pocl (no bounds check for partial work-groups)", kernels::naive_explicit_wg::workspace_bytes,
     kernels::naive_explicit_wg::run},
    {"interchange", "explicit_wg", "nd_range launch with an explicit work-group size (divisor of M <= 8)",
     "PoCL flows (more work-groups than PoCL chooses itself)", kernels::interchange_explicit_wg::workspace_bytes,
     kernels::interchange_explicit_wg::run},
    // regblock: tile size / vector type along j (kernels/regblock_tile_body.hpp)
    {"regblock", "t4x8", "tile 4 x 8 as the base, through the variant code path (control: template parameters, shared tile function)",
     "all flows (control for the t* / vec_j variants)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run<4, 8, false>},
    {"regblock", "t4x4", "tile 4 x 4 instead of 4 x 8 (scalar: 24 values, fits the 32 FP registers)",
     "all flows (register spills of the 4 x 8 tile)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run<4, 4, false>},
    {"regblock", "t2x8", "tile 2 x 8 instead of 4 x 8 (scalar: 26 values, fits the 32 FP registers)",
     "all flows (register spills of the 4 x 8 tile)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run<2, 8, false>},
    {"regblock", "t4x6", "tile 4 x 6 instead of 4 x 8 (scalar: 34 values, ~29 with B streamed)",
     "all flows (register spills of the 4 x 8 tile)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run<4, 6, false>},
    {"regblock", "t8x4", "tile 8 x 4 instead of 4 x 8 (scalar: 44 values as the base, other shape)",
     "all flows (register spills of the 4 x 8 tile)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run<8, 4, false>},
    {"regblock", "t6x8", "tile 6 x 8 instead of 4 x 8 (scalar: 62 values; reference for vec_j_t6x8)",
     "all flows (register spills of the 4 x 8 tile)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run<6, 8, false>},
    // regblock: traversal (rows_*) and #pragma unroll (unroll_*)
    {"regblock", "rows_t4x8", "t4x8, one block row of tiles per work-item (j inner), work-group size 1",
     "all flows (same traversal of the tiles in every implementation)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run_rows<4, 8, false>},
    {"regblock", "unroll_t4x8", "t4x8 with #pragma unroll on the row / column loops of full tiles",
     "PoCL flows (accumulators in memory without unrolling)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run<4, 8, false, true>},
    {"regblock", "unroll_t8x4", "t8x4 with #pragma unroll on the row / column loops of full tiles",
     "PoCL flows (accumulators in memory without unrolling)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run<8, 4, false, true>},
    // regblock: column traversal (cols_*), k loop not vectorized (novk_*)
    {"regblock", "cols_t4x8", "t4x8 with work-groups of one whole tile column (nd_range local {blocks_m, 1})",
     "all flows (same traversal: B strip reused per column)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run_cols<4, 8, false, false, false>},
    {"regblock", "cols_unroll_t4x8", "unroll_t4x8 with work-groups of one whole tile column",
     "all flows (same traversal: B strip reused per column)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run_cols<4, 8, false, true, false>},
    {"regblock", "novk_unroll_t4x8", "unroll_t4x8, k loop not vectorized (#pragma clang loop vectorize(disable))",
     "ACpp flows (k-vectorization of the scalar tile)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run<4, 8, false, true, true>},
    {"regblock", "cols_novk_unroll_t4x8", "novk_unroll_t4x8 with work-groups of one whole tile column (combination)",
     "ACpp flows (PoCL OpenCL behaviour: scalar tile, column walk)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run_cols<4, 8, false, true, true>},
    {"regblock", "fc_cols_novk_unroll_t4x8", "cols_novk_unroll_t4x8 with fast FP contraction in the tile (#pragma clang fp contract(fast))",
     "omp_twin, PoCL flows (AdaptiveCpp compiles with -ffp-contract=fast by default)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run_cols<4, 8, false, true, true, true>},
    {"regblock", "nobr_cols_novk_unroll_t4x8", "cols_novk_unroll_t4x8 without the b_r array (B loaded directly in the multiply-add)",
     "dpcpp_pocl (B row kept in memory: store / reload every k step)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run_cols<4, 8, false, true, true, false, true>},
    {"regblock", "fc_nobr_cols_novk_unroll_t4x8", "nobr_cols_novk_unroll_t4x8 with fast FP contraction (FC + NOBR)",
     "all flows (one tile code for all: fc_ for the twin, nobr_ for the SPIR-V PoCL paths)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run_cols<4, 8, false, true, true, true, true>},
#if BENCH_VEC_VARIANTS
    {"regblock", "vec_j", "4 x 8 tile, accumulator rows and B row segment as vectors of 8 doubles",
     "all flows (vectorization along j instead of k)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run<4, 8, true>},
    {"regblock", "vec_j_t6x8", "6 x 8 tile, accumulator rows and B row segment as vectors of 8 doubles",
     "all flows (vectorization along j instead of k)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run<6, 8, true>},
    {"regblock", "rows_vec_j", "vec_j, one block row of tiles per work-item (j inner), work-group size 1",
     "all flows (same traversal of the tiles in every implementation)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run_rows<4, 8, true>},
    {"regblock", "unroll_vec_j", "vec_j with #pragma unroll on the row loops of full tiles",
     "PoCL flows (accumulators in memory without unrolling)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run<4, 8, true, true>},
    {"regblock", "cols_vec_j", "vec_j with work-groups of one whole tile column",
     "all flows (same traversal: B strip reused per column)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run_cols<4, 8, true, false, false>},
    {"regblock", "cols_unroll_vec_j", "unroll_vec_j with work-groups of one whole tile column",
     "PoCL flows (explicit vector tile with the column walk, no SLP vectorizer needed)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run_cols<4, 8, true, true, false>},
    {"regblock", "cols_vecn_j", "4 x 8 tile, accumulators as named sycl::vec<double, 8> variables (one per row), column work-groups",
     "all flows (vector tile without an accumulator array; OpenCL: named double8)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run_cols_vecn<8>},
    {"regblock", "cols_vec4n_j", "cols_vecn_j with two named sycl::vec<double, 4> per row",
     "all flows (vector width 4 instead of 8)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run_cols_vecn<4>},
#if BENCH_IMPL_ACPP
    // AdaptiveCpp-specific workaround: its sycl::vec is an element array (scalarized), cols_vec4n_j with a native vector type
    {"regblock", "cols_vec4n_ext_j", "4 x 8 tile, 8 named accumulators as vectors of 4 doubles in the compiler's vector extension (vector_size; workaround, not standard)",
     "AdaptiveCpp flows (sycl::vec scalarized)",
     kernels::regblock_tile::workspace_bytes, kernels::regblock_tile::run_cols_vec4n_ext},
#endif
#endif
};

} // namespace

const SyclStage* find_stage(std::string_view name, std::string_view variant) {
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
