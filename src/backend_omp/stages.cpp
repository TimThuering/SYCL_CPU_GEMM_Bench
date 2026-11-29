#include "stages.hpp"

#include <array>

#include "omp_stages/interchange.hpp"
#include "omp_stages/naive.hpp"
#include "omp_stages/packed.hpp"
#include "omp_stages/ref.hpp"
#include "omp_stages/regblock.hpp"

namespace bench {

namespace {

// (stage, variant): stage names as in include/bench/stages.hpp; every stage has its "base" variant
const std::array<OmpStage, 5> stage_table{{
    {"ref", base_variant, "", "", kernels::omp::ref::workspace_bytes, kernels::omp::ref::run},
    {"naive", base_variant, "", "", kernels::omp::naive::workspace_bytes, kernels::omp::naive::run},
    {"interchange", base_variant, "", "", kernels::omp::interchange::workspace_bytes, kernels::omp::interchange::run},
    {"regblock", base_variant, "", "", kernels::omp::regblock::workspace_bytes, kernels::omp::regblock::run},
    {"packed", base_variant, "", "", kernels::omp::packed::workspace_bytes, kernels::omp::packed::run},
}};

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
