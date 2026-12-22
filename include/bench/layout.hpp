#pragma once
// Memory layout of the arena: one allocation holding A, B, C and the stage workspace.
//
//   [ A: M x lda ][pad][ B: K x ldb ][pad][ C: M x ldc ][pad][ workspace ]
//
// The arena base is requested page-aligned and every region starts at a page offset from it.
// Whether the implementation honored the alignment is checked after the allocation and recorded
// (base_mod_page, alignment_honored); the run aborts only with --require-alignment. If the base is
// not page-aligned, all regions are shifted by the same amount (their relative offsets stay pages).
//
// Placement (--arena-offset): the allocation gets one extra page, and the arena starts at the first
// address in it that lies `offset` bytes past a page boundary, so every flow gets the same base address
// mod page, whatever its allocator returns.
//
// Workspace: scratch memory a stage needs in addition to A, B, C (e.g. the packing buffers
// of the packed stage); 0 bytes for stages without one. It lives in the arena so it is
// allocated and first-touched once during setup, never inside the timed iterations.

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>

#include "bench/config.hpp"

namespace bench {

inline constexpr std::size_t arena_page = 4096;  // base and region alignment in bytes
inline constexpr std::size_t arena_offset_step = 64;  // --arena-offset: multiple of a cache line

struct ArenaLayout {
  std::size_t a_offset = 0, a_bytes = 0;
  std::size_t b_offset = 0, b_bytes = 0;
  std::size_t c_offset = 0, c_bytes = 0;
  std::size_t ws_offset = 0, ws_bytes = 0;
  std::size_t total_bytes = 0;  // allocation size, rounded up to a multiple of arena_page
};

ArenaLayout compute_layout(const Problem& p, std::size_t workspace_bytes);

// Address of ptr modulo arena_page (0 = page-aligned)
std::size_t page_offset(const void* ptr);

// Bytes to allocate for the layout: total_bytes, plus one page with a placement offset
std::size_t alloc_bytes(const ArenaLayout& layout, std::optional<std::size_t> offset);

// Distance in bytes from the allocation start to the arena base: 0 without a placement offset,
// otherwise to the first address at or after the allocation start that lies `offset` bytes past a
// page boundary (less than one page, so the arena fits into alloc_bytes)
std::size_t placement_shift(std::uintptr_t alloc_start, std::optional<std::size_t> offset);

// Recorded with every result
struct ArenaInfo {
  std::string alloc_kind;              // e.g. "sycl::aligned_alloc_device", "std::aligned_alloc"
  ArenaLayout layout;
  std::size_t requested_alignment = arena_page;
  std::optional<std::size_t> requested_offset;  // --arena-offset (empty: base as allocated)
  std::size_t base_mod_page = 0;       // actual arena base address mod arena_page
  bool alignment_honored = true;       // base_mod_page == requested_offset (0 without one)
};

// Records the alignment of base in info (against info.requested_offset, 0 if empty); throws
// std::runtime_error if require is set and it was not honored (the caller frees the allocation).
void record_alignment(ArenaInfo& info, const void* base, bool require);

void print_arena_info(std::ostream& os, const ArenaInfo& info);

// Raw pointers into the arena (device pointers for SYCL)
struct Matrices {
  double* a = nullptr;
  double* b = nullptr;
  double* c = nullptr;
  void* workspace = nullptr;
  std::size_t workspace_bytes = 0;
};

} // namespace bench
