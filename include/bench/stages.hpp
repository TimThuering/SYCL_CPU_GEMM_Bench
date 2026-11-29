#pragma once
// Names of the selectable kernel stages and their variants.
//
// Stage = algorithmic optimization step (S1..S4). Every backend implements the "base" variant of each
// stage: the apples-to-apples kernels, identical in all backends. A backend may register further
// variants of a stage: the same algorithm with one implementation-specific change (e.g. an explicit
// work-group size), named after the change, selected with --variant. Which variants exist depends on
// the backend and the implementation (see --list-stages of the binary).

#include <array>
#include <cstddef>
#include <iosfwd>
#include <string_view>
#include <vector>

namespace bench {

struct StageName {
  std::string_view name;
  std::string_view description;
};

inline constexpr std::array<StageName, 5> stage_names{{
    {"ref",         "reference: single_task triple loop (harness testing only, small sizes)"},
    {"naive",       "S1: one C element per work-item"},
    {"interchange", "S2: one C row per work-item, k outer / j inner"},
    {"regblock",    "S3: MR x NR register block per work-item"},
    {"packed",      "S4: packed panels + KC/MC cache blocking around the S3 micro-kernel"},
}};

inline bool is_stage_name(std::string_view name) {
  for (const auto& s : stage_names)
    if (s.name == name) return true;
  return false;
}

inline constexpr std::string_view base_variant = "base";

// Variant names: 1..32 characters out of [a-z0-9_] (they appear in result file names)
bool is_valid_variant_name(std::string_view name);

// One registered (stage, variant) of a backend, for --list-stages and the tests
struct StageVariantInfo {
  std::string_view stage;
  std::string_view variant;
  std::string_view description;  // what the variant changes (empty for base: stage description)
  std::string_view target;       // flow(s) the variant is meant for (empty for base)
};

// --list-stages output: per stage its description, then the registered variants
void print_stage_list(std::ostream& os, const std::vector<StageVariantInfo>& registered);

} // namespace bench
