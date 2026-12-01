#pragma once
// Table of the OpenCL reference stages: name -> workspace size, kernel source, run function.
// Per stage: kernels/opencl_stages/<name>.cl (OpenCL C kernels, embedded as bench::cl_source::<name>)
// and kernels/opencl_stages/<name>.hpp (host part: workspace size, argument setting, enqueue).

#include <cstddef>
#include <string_view>
#include <vector>

#include "backend_opencl/gemm_args.hpp"
#include "backend_opencl/program.hpp"
#include "bench/config.hpp"
#include "bench/stages.hpp"

namespace bench {

struct ClStage {
  std::string_view name;
  std::string_view variant;      // "base" = apples-to-apples kernel (bench/stages.hpp)
  std::string_view description;  // what the variant changes (empty for base)
  std::string_view target;       // flow(s) the variant is meant for (empty for base)
  std::size_t (*workspace_bytes)(const Problem&);
  const char* source;                                // OpenCL C source of the stage's kernels
  void (*run)(ClStageProgram&, const ClGemmArgs&);   // enqueues the work; the caller waits
  std::string_view options = "";  // further build options of the program (e.g. -D tile size of a variant)
};

// nullptr if this (stage, variant) is not registered in this build
const ClStage* find_stage(std::string_view name, std::string_view variant);

// All registered (stage, variant) pairs, for --list-stages and the tests
std::vector<StageVariantInfo> registered_stages();

} // namespace bench
