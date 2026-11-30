#include "stages.hpp"

#include <array>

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

namespace bench {

namespace {

namespace k = kernels::opencl;

// (stage, variant): stage names as in include/bench/stages.hpp; every stage has its "base" variant
const std::array<ClStage, 7> stage_table{{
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
}};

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
