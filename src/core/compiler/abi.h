// The root constant buffer, bound at [[buffer(0)]] of every kernel: this header, then the
// kernel's arguments. The kernel library sees it as struct mcl_root (kernellib/mcl.h).
#pragma once
#include <cstddef>
#include <cstdint>

namespace mcl {

struct Root {
  uint64_t global_offset[3];
  uint64_t global_size[3];
  uint32_t num_groups[3];
  uint32_t enqueued_local_size[3];
  uint32_t work_dim;
  uint32_t group_base[3];
  uint64_t printf_buffer;
  uint64_t globals;
  uint64_t samplers;
};
static_assert(sizeof(Root) == 112 && offsetof(Root, printf_buffer) == 88);

// Each argument is at its natural alignment after the header. Global and constant pointers
// and images are 64-bit GPU addresses, a sampler its 32 CLK_* bits, and a __local pointer
// the 32-bit offset of its block in [[threadgroup(0)]].
struct ImageDescriptor {
  uint64_t texture; // MTLResourceID
  uint64_t reserved;
  int32_t width, height, depth, array_size;
  uint32_t order, type, samples, levels;
  uint32_t flags;
  uint32_t pad[3];
};
static_assert(sizeof(ImageDescriptor) == 64);
constexpr uint32_t kImageNoAlpha = 1;

// printf buffer: an atomic cursor in words and the capacity, then records.
struct PrintfHeader { uint32_t cursor, capacity; };

constexpr uint32_t kMaxLocalAlign = 128;

} // namespace mcl
