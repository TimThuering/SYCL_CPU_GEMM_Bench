#pragma once
// Arena for the SYCL driver: one sycl::aligned_alloc_device allocation (arena_page-aligned, checked).

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>

#include "bench/config.hpp"
#include "bench/layout.hpp"

namespace bench {

class Arena {
 public:
  // require_alignment: abort if the base is not arena_page-aligned (otherwise only recorded)
  // arena_offset: placement of the base past a page boundary (bench/layout.hpp)
  Arena(sycl::queue& q, const Problem& p, std::size_t workspace_bytes, bool require_alignment = false,
        std::optional<std::size_t> arena_offset = std::nullopt);
  ~Arena();
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;

  // Parallel init kernels with explicit work-groups, plain range in AdaptiveCpp library-only mode (first touch by
  // the worker threads; see arena.cpp):
  //   A, B: gen_value(seed, ...), row padding = NaN;  C, workspace: NaN sentinel.
  // Waits for completion, then runs the init sample check (throws on mismatch).
  void initialize(std::uint64_t seed);

  // Copies C (M x ldc elements) into host memory dst. Blocking.
  void copy_c_to_host(double* dst) const;

  const Matrices& matrices() const { return m_; }
  const ArenaInfo& info() const { return info_; }

 private:
  sycl::queue& q_;
  Problem p_;
  void* base_ = nullptr;  // the allocation (freed by the destructor); the arena may start later in it
  Matrices m_;
  ArenaInfo info_;
};

} // namespace bench
