#include "arena.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "bench/datagen.hpp"
#include "bench/init_check.hpp"
#include "work_group_size.hpp"

namespace bench {

namespace {

constexpr std::size_t init_check_count = 32;  // random samples per matrix (plus corners)

// The init kernels must write the arena in long runs of consecutive stores in every implementation, like the OpenMP
// and OpenCL drivers: on SG2044, data written element by element (stores interleaved with other work) stay in the
// L3, which speeds up the timed iterations of every stage. The launch that gives such runs depends on how the
// implementation executes work-items:
//   - explicit work-groups of consecutive elements (largest divisor <= init_wg_cap, capped at the device maximum):
//     with a plain range, DPC++ Native CPU runs one work-item per call (local size 1);
//   - plain range in AdaptiveCpp library-only mode (BENCH_ACPP_LIBRARY_ONLY): it runs nd_range kernels on fibers,
//     one work-item at a time, and plain ranges as a loop.
// The store order inside a cache line matters as well: DPC++ Native CPU with Vecz (BENCH_NATIVE_CPU_VECZ) packs 8
// work-items into 8 scalar stores, whose order depends on the compiled kernel. The matrix fill keeps its body inline
// in the kernel lambda for this flow, which is compiled to stores in ascending address order; with the body in a
// captured function, the stores of each line were ordered upper half first, and the lines stayed in the L3.
#if !defined(BENCH_ACPP_LIBRARY_ONLY)
constexpr std::size_t init_wg_cap = 1024;

std::size_t init_wg(const sycl::queue& q, std::size_t n) {
  const std::size_t dev_max = q.get_device().get_info<sycl::info::device::max_work_group_size>();
  return gemm::largest_divisor_at_most(n, std::min(init_wg_cap, dev_max));
}
#endif

// rows x ld matrix: value function for col < cols, NaN in the row padding
void fill_matrix(sycl::queue& q, double* ptr, std::size_t rows, std::size_t cols, std::size_t ld,
                 MatrixId id, std::uint64_t seed) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
#if defined(BENCH_NATIVE_CPU_VECZ)
  // One work-item per element, including the padding columns (j >= cols); work-group = (a piece of) one row
  q.parallel_for(sycl::nd_range<2>{{rows, ld}, {1, init_wg(q, ld)}}, [=](sycl::nd_item<2> it) {
    const std::size_t i = it.get_global_id(0);  // row
    const std::size_t j = it.get_global_id(1);  // column (fastest-varying dimension)
    ptr[i * ld + j] = (j < cols) ? gen_value(seed, id, i, j) : nan;
  });
#else
  // One work-item per element, including the padding columns (j >= cols)
  auto fill = [=](std::size_t i, std::size_t j) {  // i = row, j = column (fastest-varying dimension)
    ptr[i * ld + j] = (j < cols) ? gen_value(seed, id, i, j) : nan;
  };
#if defined(BENCH_ACPP_LIBRARY_ONLY)
  q.parallel_for(sycl::range<2>{rows, ld}, [=](sycl::id<2> idx) { fill(idx[0], idx[1]); });
#else
  // work-group = (a piece of) one row
  q.parallel_for(sycl::nd_range<2>{{rows, ld}, {1, init_wg(q, ld)}},
                 [=](sycl::nd_item<2> it) { fill(it.get_global_id(0), it.get_global_id(1)); });
#endif
#endif
}

// count consecutive doubles set to NaN
void fill_nan(sycl::queue& q, double* ptr, std::size_t count) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
#if defined(BENCH_ACPP_LIBRARY_ONLY)
  q.parallel_for(sycl::range<1>{count}, [=](sycl::id<1> idx) { ptr[idx[0]] = nan; });
#else
  q.parallel_for(sycl::nd_range<1>{count, init_wg(q, count)},
                 [=](sycl::nd_item<1> it) { ptr[it.get_global_id(0)] = nan; });
#endif
}

} // namespace

Arena::Arena(sycl::queue& q, const Problem& p, std::size_t workspace_bytes, bool require_alignment,
             std::optional<std::size_t> arena_offset)
    : q_(q), p_(p) {
  if (workspace_bytes % sizeof(double) != 0)
    throw std::invalid_argument("workspace size must be a multiple of sizeof(double)");

  // Offsets and sizes of A, B, C, workspace relative to the arena base
  const ArenaLayout layout = compute_layout(p, workspace_bytes);
  info_.alloc_kind = "sycl::aligned_alloc_device";
  info_.layout = layout;
  info_.requested_offset = arena_offset;

  // Single page-aligned device allocation for all regions
  const std::size_t bytes = alloc_bytes(layout, arena_offset);
  base_ = sycl::aligned_alloc_device(arena_page, bytes, q_);
  if (base_ == nullptr)
    throw std::runtime_error(info_.alloc_kind + " failed for " + std::to_string(bytes) + " bytes");
  // Arena base: the allocation, or the requested offset past a page boundary in it (device pointer arithmetic
  // only, no host access)
  auto* base = static_cast<unsigned char*>(base_) +
               placement_shift(reinterpret_cast<std::uintptr_t>(base_), arena_offset);
  // Do not rely on the implementation honoring the alignment argument: record what we got
  // (e.g. PoCL returns only 128-byte aligned memory); abort only if required
  try {
    record_alignment(info_, base, require_alignment);
  } catch (...) {
    sycl::free(base_, q_);  // the destructor does not run if the constructor throws
    throw;
  }

  // Region pointers: byte offsets on an unsigned char base, then typed as double
  m_.a = reinterpret_cast<double*>(base + layout.a_offset);
  m_.b = reinterpret_cast<double*>(base + layout.b_offset);
  m_.c = reinterpret_cast<double*>(base + layout.c_offset);
  m_.workspace = workspace_bytes > 0 ? static_cast<void*>(base + layout.ws_offset) : nullptr;
  m_.workspace_bytes = workspace_bytes;
}

Arena::~Arena() {
  if (base_ != nullptr) sycl::free(base_, q_);
}

void Arena::initialize(std::uint64_t seed) {
  // Independent fill kernels, then wait for all of them
  fill_matrix(q_, m_.a, p_.m, p_.k, p_.lda, MatrixId::A, seed);
  fill_matrix(q_, m_.b, p_.k, p_.n, p_.ldb, MatrixId::B, seed);
  fill_nan(q_, m_.c, p_.m * p_.ldc);
  if (m_.workspace != nullptr)
    fill_nan(q_, static_cast<double*>(m_.workspace), m_.workspace_bytes / sizeof(double));
  q_.wait_and_throw();

  // Read back sampled elements and compare with the host value function.
  // Device memory is not accessed directly from the host: each sample is copied with q.memcpy.
  const auto samples = make_init_samples(p_, seed, init_check_count);
  std::vector<double> values(samples.size());
  for (std::size_t i = 0; i < samples.size(); ++i) {
    const auto& s = samples[i];
    const double* src = s.matrix == InitSample::Matrix::A ? m_.a
                      : s.matrix == InitSample::Matrix::B ? m_.b
                                                          : m_.c;
    q_.memcpy(&values[i], src + s.offset, sizeof(double));
  }
  q_.wait_and_throw();  // all copies done before the values are checked
  check_init_samples(p_, seed, samples, values);
}

void Arena::copy_c_to_host(double* dst) const {
  // Whole C including the row padding (M x ldc elements); blocks until the copy is done
  q_.memcpy(dst, m_.c, info_.layout.c_bytes).wait();
}

} // namespace bench
