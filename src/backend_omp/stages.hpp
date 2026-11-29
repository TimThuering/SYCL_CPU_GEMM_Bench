#pragma once
// Table of the OpenMP twin stages: name -> workspace size + run function (kernels/omp_stages/*.hpp).

#include <cstddef>
#include <string_view>
#include <vector>

#include "bench/config.hpp"
#include "bench/stages.hpp"
#include "gemm_args.hpp"

namespace bench {

struct OmpStage {
  std::string_view name;
  std::string_view variant;      // "base" = apples-to-apples kernel (bench/stages.hpp)
  std::string_view description;  // what the variant changes (empty for base)
  std::string_view target;       // flow(s) the variant is meant for (empty for base)
  std::size_t (*workspace_bytes)(const Problem&);
  void (*run)(const GemmArgs&);  // returns when C is computed
};

// nullptr if this (stage, variant) is not registered in this build
const OmpStage* find_stage(std::string_view name, std::string_view variant);

// All registered (stage, variant) pairs, for --list-stages and the tests
std::vector<StageVariantInfo> registered_stages();

} // namespace bench
