// Every SYCL stage on many problem shapes, verified against the host reference.
// Each stage runs twice: the second run starts from the result of the first, so a stage that
// accumulates onto C instead of overwriting it fails. Stages that are not implemented are skipped.

#include <gtest/gtest.h>

#include <sycl/sycl.hpp>

#include <vector>

#include "backend_sycl/arena.hpp"
#include "backend_sycl/queue.hpp"
#include "backend_sycl/stages.hpp"
#include "bench/errors.hpp"
#include "bench/make_args.hpp"
#include "bench/stages.hpp"
#include "bench/verify.hpp"
#include "stage_test_cases.hpp"

namespace {

using namespace stage_tests;

sycl::queue& test_queue() {
  static sycl::queue q = bench::make_queue();  // same CPU queue as the benchmark
  return q;
}

TEST(Queue, IsCpuDevice) {
  EXPECT_TRUE(test_queue().get_device().is_cpu())
      << test_queue().get_device().get_info<sycl::info::device::name>();
}

TEST(StageTable, AllStagesRegistered) {
  for (const auto& s : bench::stage_names) EXPECT_NE(bench::find_stage(s.name, bench::base_variant), nullptr) << s.name;
}

// Every non-base variant: valid name, known stage, description of the change
TEST(StageTable, VariantsAreDocumented) {
  for (const auto& r : bench::registered_stages()) {
    EXPECT_TRUE(bench::is_stage_name(r.stage)) << r.stage;
    EXPECT_TRUE(bench::is_valid_variant_name(r.variant)) << r.stage << " / " << r.variant;
    if (r.variant != bench::base_variant) {
      EXPECT_FALSE(r.description.empty()) << r.stage << " / " << r.variant;
    }
  }
}

class SyclStageTest : public testing::TestWithParam<Param> {};

TEST_P(SyclStageTest, MatchesReference) {
  const auto& [key, shape] = GetParam();
  const bench::SyclStage* stage = bench::find_stage(key.stage, key.variant);
  ASSERT_NE(stage, nullptr);

  const bench::Config cfg = make_config(key, shape);
  sycl::queue& q = test_queue();
  bench::Arena arena(q, cfg.problem, stage->workspace_bytes(cfg.problem));
  arena.initialize(cfg.seed);
  const GemmArgs args = bench::make_gemm_args(arena.matrices(), cfg.problem);

  try {
    for (int run = 0; run < 2; ++run) {
      stage->run(q, args);
      q.wait_and_throw();
    }
  } catch (const bench::UnsupportedError& e) {
    GTEST_SKIP() << e.what();
  }

  std::vector<double> c(cfg.problem.m * cfg.problem.ldc);
  arena.copy_c_to_host(c.data());
  const bench::VerifyResult r = bench::verify(cfg, c.data());
  EXPECT_TRUE(r.passed) << r.failure;
}

INSTANTIATE_TEST_SUITE_P(Stages, SyclStageTest,
                         testing::Combine(testing::ValuesIn(stage_keys(bench::registered_stages())), testing::ValuesIn(shapes())),
                         param_name);

} // namespace
