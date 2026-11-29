#include "stages.hpp"

#include <array>

#include "sycl_stages/interchange.hpp"
#include "sycl_stages/naive.hpp"
#include "sycl_stages/packed.hpp"
#include "sycl_stages/ref.hpp"
#include "sycl_stages/regblock.hpp"

namespace bench {

namespace {

// (stage, variant): stage names as in include/bench/stages.hpp; every stage has its "base" variant
const std::array<SyclStage, 5> stage_table{{
    {"ref", base_variant, "", "", kernels::ref::workspace_bytes, kernels::ref::run},
    {"naive", base_variant, "", "", kernels::naive::workspace_bytes, kernels::naive::run},
    {"interchange", base_variant, "", "", kernels::interchange::workspace_bytes, kernels::interchange::run},
    {"regblock", base_variant, "", "", kernels::regblock::workspace_bytes, kernels::regblock::run},
    {"packed", base_variant, "", "", kernels::packed::workspace_bytes, kernels::packed::run},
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
