#include "stages.hpp"

#include <iterator>

#include "cl_sources/interchange.cl.hpp"
#include "cl_sources/naive.cl.hpp"
#include "cl_sources/packed.cl.hpp"
#include "cl_sources/ref.cl.hpp"
#include "cl_sources/regblock.cl.hpp"
#include "opencl_stages/interchange.hpp"
#include "opencl_stages/naive.hpp"
#include "opencl_stages/packed.hpp"
#include "opencl_stages/ref.hpp"
#include "opencl_stages/regblock.hpp"
#include "opencl_stages/variants/interchange_explicit_wg.hpp"
#include "opencl_stages/variants/naive_explicit_wg.hpp"
#include "cl_sources/regblock_tile.cl.hpp"
#include "opencl_stages/variants/regblock_tile.hpp"

// Variants with an explicit vector type (vec_j*) can be left out of a build (-DBENCH_VEC_VARIANTS=OFF in CMake)
#ifndef BENCH_VEC_VARIANTS
#define BENCH_VEC_VARIANTS 1
#endif

namespace bench {

namespace {

namespace k = kernels::opencl;

// (stage, variant): stage names as in include/bench/stages.hpp; every stage has its "base" variant
const ClStage stage_table[] = {
    {"ref", base_variant, "", "", k::ref::workspace_bytes, cl_source::ref, k::ref::run},
    {"naive", base_variant, "", "", k::naive::workspace_bytes, cl_source::naive, k::naive::run},
    {"interchange", base_variant, "", "", k::interchange::workspace_bytes, cl_source::interchange, k::interchange::run},
    {"regblock", base_variant, "", "", k::regblock::workspace_bytes, cl_source::regblock, k::regblock::run},
    {"packed", base_variant, "", "", k::packed::workspace_bytes, cl_source::packed, k::packed::run},
    // Variants (docs/variants.md): same kernel sources as the base variant, other launch
    {"naive", "explicit_wg", "explicit work-group size 1 x (divisor of N <= 1024) in the launch",
     "acpp_pocl (no bounds check for partial work-groups)", k::naive_explicit_wg::workspace_bytes, cl_source::naive,
     k::naive_explicit_wg::run},
    {"interchange", "explicit_wg", "explicit work-group size (divisor of M <= 8) in the launch",
     "PoCL flows (more work-groups than PoCL chooses itself)", k::interchange_explicit_wg::workspace_bytes,
     cl_source::interchange, k::interchange_explicit_wg::run},
    // regblock: tile size / vector type along j (kernels/regblock_tile_body.hpp)
    {"regblock", "t4x8", "tile 4 x 8 as the base, through the variant code path (control: template parameters, shared tile function)",
     "all flows (control for the t* / vec_j variants)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run<4, 8>, "-DRB_MR=4 -DRB_NR=8 -DRB_VEC=0"},
    {"regblock", "t4x4", "tile 4 x 4 instead of 4 x 8 (scalar: 24 values, fits the 32 FP registers)",
     "all flows (register spills of the 4 x 8 tile)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run<4, 4>, "-DRB_MR=4 -DRB_NR=4 -DRB_VEC=0"},
    {"regblock", "t2x8", "tile 2 x 8 instead of 4 x 8 (scalar: 26 values, fits the 32 FP registers)",
     "all flows (register spills of the 4 x 8 tile)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run<2, 8>, "-DRB_MR=2 -DRB_NR=8 -DRB_VEC=0"},
    {"regblock", "t4x6", "tile 4 x 6 instead of 4 x 8 (scalar: 34 values, ~29 with B streamed)",
     "all flows (register spills of the 4 x 8 tile)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run<4, 6>, "-DRB_MR=4 -DRB_NR=6 -DRB_VEC=0"},
    {"regblock", "t8x4", "tile 8 x 4 instead of 4 x 8 (scalar: 44 values as the base, other shape)",
     "all flows (register spills of the 4 x 8 tile)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run<8, 4>, "-DRB_MR=8 -DRB_NR=4 -DRB_VEC=0"},
    {"regblock", "t6x8", "tile 6 x 8 instead of 4 x 8 (scalar: 62 values; reference for vec_j_t6x8)",
     "all flows (register spills of the 4 x 8 tile)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run<6, 8>, "-DRB_MR=6 -DRB_NR=8 -DRB_VEC=0"},
    // regblock: traversal (rows_*) and #pragma unroll (unroll_*)
    {"regblock", "rows_t4x8", "t4x8, one block row of tiles per work-item (j inner), work-group size 1",
     "all flows (same traversal of the tiles in every implementation)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run_rows<4, 8>, "-DRB_MR=4 -DRB_NR=8 -DRB_VEC=0"},
    {"regblock", "unroll_t4x8", "t4x8 with #pragma unroll on the row / column loops of full tiles",
     "PoCL flows (accumulators in memory without unrolling)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run<4, 8>, "-DRB_MR=4 -DRB_NR=8 -DRB_VEC=0 -DRB_UNROLL=1"},
    {"regblock", "unroll_t8x4", "t8x4 with #pragma unroll on the row / column loops of full tiles",
     "PoCL flows (accumulators in memory without unrolling)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run<8, 4>, "-DRB_MR=8 -DRB_NR=4 -DRB_VEC=0 -DRB_UNROLL=1"},
    // regblock: column traversal (cols_*), k loop not vectorized (novk_*)
    {"regblock", "cols_t4x8", "t4x8 with work-groups of one whole tile column (nd_range local {blocks_m, 1})",
     "all flows (same traversal: B strip reused per column)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run_cols<4, 8>, "-DRB_MR=4 -DRB_NR=8 -DRB_VEC=0"},
    {"regblock", "cols_unroll_t4x8", "unroll_t4x8 with work-groups of one whole tile column",
     "all flows (same traversal: B strip reused per column)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run_cols<4, 8>, "-DRB_MR=4 -DRB_NR=8 -DRB_VEC=0 -DRB_UNROLL=1"},
    {"regblock", "novk_unroll_t4x8", "unroll_t4x8, k loop not vectorized (#pragma clang loop vectorize(disable))",
     "ACpp flows (k-vectorization of the scalar tile)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run<4, 8>, "-DRB_MR=4 -DRB_NR=8 -DRB_VEC=0 -DRB_UNROLL=1 -DRB_NOVK=1"},
    {"regblock", "cols_novk_unroll_t4x8", "novk_unroll_t4x8 with work-groups of one whole tile column (combination)",
     "ACpp flows (PoCL OpenCL behaviour: scalar tile, column walk)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run_cols<4, 8>, "-DRB_MR=4 -DRB_NR=8 -DRB_VEC=0 -DRB_UNROLL=1 -DRB_NOVK=1"},
    {"regblock", "fc_cols_novk_unroll_t4x8", "cols_novk_unroll_t4x8 with fast FP contraction in the tile (#pragma clang fp contract(fast))",
     "opencl_pocl (clang's default contraction for OpenCL C is fmuladd: no SLP vectorization of the tile)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run_cols<4, 8>, "-DRB_MR=4 -DRB_NR=8 -DRB_VEC=0 -DRB_UNROLL=1 -DRB_NOVK=1 -DRB_FC=1"},
    {"regblock", "ufc_cols_novk_unroll_t4x8", "cols_novk_unroll_t4x8 built with -cl-unsafe-math-optimizations (PoCL then sets fast contraction; also allows other unsafe FP transformations)",
     "opencl_pocl (PoCL's own switch for fast contraction; the pragma had no effect through PoCL)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run_cols<4, 8>, "-DRB_MR=4 -DRB_NR=8 -DRB_VEC=0 -DRB_UNROLL=1 -DRB_NOVK=1 -cl-unsafe-math-optimizations"},
    {"regblock", "nobr_cols_novk_unroll_t4x8", "cols_novk_unroll_t4x8 without the b_r array (B loaded directly in the multiply-add)",
     "dpcpp_pocl (B row kept in memory: store / reload every k step)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run_cols<4, 8>, "-DRB_MR=4 -DRB_NR=8 -DRB_VEC=0 -DRB_UNROLL=1 -DRB_NOVK=1 -DRB_NOBR=1"},
    {"regblock", "fc_nobr_cols_novk_unroll_t4x8", "nobr_cols_novk_unroll_t4x8 with fast FP contraction (FC + NOBR)",
     "all flows (one tile code for all: fc_ for the twin, nobr_ for the SPIR-V PoCL paths)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run_cols<4, 8>, "-DRB_MR=4 -DRB_NR=8 -DRB_VEC=0 -DRB_UNROLL=1 -DRB_NOVK=1 -DRB_NOBR=1 -DRB_FC=1"},
#if BENCH_VEC_VARIANTS
    {"regblock", "vec_j", "4 x 8 tile, accumulator rows and B row segment as vectors of 8 doubles",
     "all flows (vectorization along j instead of k)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run<4, 8>, "-DRB_MR=4 -DRB_NR=8 -DRB_VEC=1"},
    {"regblock", "vec_j_t6x8", "6 x 8 tile, accumulator rows and B row segment as vectors of 8 doubles",
     "all flows (vectorization along j instead of k)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run<6, 8>, "-DRB_MR=6 -DRB_NR=8 -DRB_VEC=1"},
    {"regblock", "rows_vec_j", "vec_j, one block row of tiles per work-item (j inner), work-group size 1",
     "all flows (same traversal of the tiles in every implementation)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run_rows<4, 8>, "-DRB_MR=4 -DRB_NR=8 -DRB_VEC=1"},
    {"regblock", "unroll_vec_j", "vec_j with #pragma unroll on the row loops of full tiles",
     "PoCL flows (accumulators in memory without unrolling)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run<4, 8>, "-DRB_MR=4 -DRB_NR=8 -DRB_VEC=1 -DRB_UNROLL=1"},
    {"regblock", "cols_vec_j", "vec_j with work-groups of one whole tile column",
     "all flows (same traversal: B strip reused per column)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run_cols<4, 8>, "-DRB_MR=4 -DRB_NR=8 -DRB_VEC=1"},
    {"regblock", "cols_unroll_vec_j", "unroll_vec_j with work-groups of one whole tile column",
     "PoCL flows (explicit vector tile with the column walk, no SLP vectorizer needed)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run_cols<4, 8>, "-DRB_MR=4 -DRB_NR=8 -DRB_VEC=1 -DRB_UNROLL=1"},
    {"regblock", "cols_vecn_j", "4 x 8 tile, accumulators as named double8 variables (one per row), column work-groups",
     "opencl_pocl (PoCL keeps the accumulator array of vec_j in memory)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run_cols<4, 8>, "-DRB_MR=4 -DRB_NR=8 -DRB_VEC=0 -DRB_VECN=8"},
    {"regblock", "cols_vec4n_j", "cols_vecn_j with two named double4 per row",
     "opencl_pocl (vector width 4 instead of 8)",
     k::regblock_tile::workspace_bytes, cl_source::regblock_tile,
     k::regblock_tile::run_cols<4, 8>, "-DRB_MR=4 -DRB_NR=8 -DRB_VEC=0 -DRB_VECN=4"},
#endif
};

} // namespace

const ClStage* find_stage(std::string_view name, std::string_view variant) {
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
