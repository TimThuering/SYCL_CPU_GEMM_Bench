#pragma once
// Table of the SYCL stages: name -> workspace size + run function (kernels/sycl_stages/*.hpp).

#include <sycl/sycl.hpp>

#include <cstddef>
#include <string_view>
#include <vector>

#include "bench/config.hpp"
#include "bench/stages.hpp"
#include "gemm_args.hpp"

namespace bench {

struct SyclStage {
  std::string_view name;
  std::string_view variant;      // "base" = apples-to-apples kernel (bench/stages.hpp)
  std::string_view description;  // what the variant changes (empty for base)
  std::string_view target;       // flow(s) the variant is meant for (empty for base)
  std::size_t (*workspace_bytes)(const Problem&);
  void (*run)(sycl::queue&, const GemmArgs&);  // submits the work; the caller waits
};

// nullptr if this (stage, variant) is not registered in this build
const SyclStage* find_stage(std::string_view name, std::string_view variant);

// All registered (stage, variant) pairs, for --list-stages and the tests
std::vector<StageVariantInfo> registered_stages();

} // namespace bench
