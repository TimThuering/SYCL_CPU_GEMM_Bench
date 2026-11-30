#include "stages.hpp"

#include <array>

#include "sycl_stages/interchange.hpp"
#include "sycl_stages/naive.hpp"
#include "sycl_stages/packed.hpp"
#include "sycl_stages/ref.hpp"
#include "sycl_stages/regblock.hpp"
#include "sycl_stages/variants/interchange_explicit_wg.hpp"
#include "sycl_stages/variants/naive_explicit_wg.hpp"

namespace bench {

namespace {

// (stage, variant): stage names as in include/bench/stages.hpp; every stage has its "base" variant
const std::array<SyclStage, 7> stage_table{{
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
}};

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
