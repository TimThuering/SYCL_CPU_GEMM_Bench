#pragma once
// Test cases for the stage tests (shared by the SYCL, OpenMP twin and OpenCL tests):
// every registered (stage, variant) of the backend x problem shapes (odd, rectangular, degenerate,
// with and without row padding).

#include <gtest/gtest.h>

#include <ostream>
#include <string>
#include <tuple>
#include <vector>

#include "bench/config.hpp"
#include "bench/stages.hpp"

namespace stage_tests {

struct Shape {
  std::size_t m, n, k, pad;
};

inline void PrintTo(const Shape& s, std::ostream* os) {
  *os << s.m << "x" << s.n << "x" << s.k << " pad " << s.pad;
}

// One registered (stage, variant) of the backend under test
struct StageKey {
  std::string stage, variant;
};

inline void PrintTo(const StageKey& k, std::ostream* os) { *os << k.stage << " / " << k.variant; }

inline std::vector<Shape> shapes() {
  // The last two have K > KC (several K panels, the last one shorter) and M > MC (several row
  // blocks, the last one partial) for the packed stage with its default KC = 256, MC = 64.
  const std::vector<Shape> base = {
      {1, 1, 1, 0},    {7, 5, 3, 0},     {3, 7, 5, 0},      {33, 17, 65, 0},
      {64, 64, 64, 0}, {100, 1, 100, 0}, {1, 100, 100, 0},  {129, 131, 127, 0},
      {67, 37, 529, 0}, {130, 9, 300, 0},
  };
  std::vector<Shape> out;
  for (const auto& s : base) {
    out.push_back(s);
    out.push_back({s.m, s.n, s.k, 3});
  }
  return out;
}

// From the backend's registered_stages()
inline std::vector<StageKey> stage_keys(const std::vector<bench::StageVariantInfo>& registered) {
  std::vector<StageKey> out;
  for (const auto& r : registered) out.push_back({std::string(r.stage), std::string(r.variant)});
  return out;
}

using Param = std::tuple<StageKey, Shape>;

// Test name: <stage>[_<variant>]_<m>x<n>x<k>_pad<p> (base variant without suffix)
inline std::string param_name(const testing::TestParamInfo<Param>& info) {
  const auto& [key, s] = info.param;
  const std::string variant = key.variant == bench::base_variant ? "" : "_" + key.variant;
  return key.stage + variant + "_" + std::to_string(s.m) + "x" + std::to_string(s.n) + "x" +
         std::to_string(s.k) + "_pad" + std::to_string(s.pad);
}

inline bench::Config make_config(const StageKey& key, const Shape& s) {
  bench::Config c;
  c.stage = key.stage;
  c.variant = key.variant;
  c.ld_pad = s.pad;
  c.problem = {s.m, s.n, s.k, s.k + s.pad, s.n + s.pad, s.n + s.pad};
  return c;
}

} // namespace stage_tests
