// Barriers and fences.
#include "mcl.h"

CONSTFN static uint flags_of(cl_mem_fence_flags f) {
  return (f & CLK_GLOBAL_MEM_FENCE ? MCL_MEM_DEVICE : 0) | (f & CLK_LOCAL_MEM_FENCE ? MCL_MEM_THREADGROUP : 0) |
         (f & CLK_IMAGE_MEM_FENCE ? MCL_MEM_TEXTURE : 0);
}
CONSTFN static uint scope_of(memory_scope s) {
  switch (s) {
  case memory_scope_work_item: return MCL_SCOPE_THREAD;
  case memory_scope_sub_group: return MCL_SCOPE_SIMDGROUP;
  case memory_scope_work_group: return MCL_SCOPE_THREADGROUP;
  default: return MCL_SCOPE_DEVICE;
  }
}

// memory_scope_all_devices (3) exists only with its feature macro.
CONSTFN static bool beyond_group(memory_scope s) { return s == memory_scope_device || (int)s == 3; }

__attribute__((overloadable, always_inline, convergent)) void work_group_barrier(cl_mem_fence_flags f, memory_scope s) {
  // A device-scope barrier also publishes this group's writes to other groups.
  if (beyond_group(s))
    __mcl_fence(flags_of(f), MCL_SEQ_CST, MCL_SCOPE_DEVICE);
  __mcl_wg_barrier(flags_of(f), MCL_SCOPE_THREADGROUP);
}
__attribute__((overloadable, always_inline, convergent)) void work_group_barrier(cl_mem_fence_flags f) {
  __mcl_wg_barrier(flags_of(f), MCL_SCOPE_THREADGROUP);
}
__attribute__((overloadable, always_inline, convergent)) void barrier(cl_mem_fence_flags f) {
  __mcl_wg_barrier(flags_of(f), MCL_SCOPE_THREADGROUP);
}
__attribute__((overloadable, always_inline, convergent)) void sub_group_barrier(cl_mem_fence_flags f, memory_scope s) {
  if (beyond_group(s) || s == memory_scope_work_group)
    __mcl_fence(flags_of(f), MCL_SEQ_CST, scope_of(s));
  __mcl_simd_barrier(flags_of(f), MCL_SCOPE_SIMDGROUP);
}
__attribute__((overloadable, always_inline, convergent)) void sub_group_barrier(cl_mem_fence_flags f) {
  __mcl_simd_barrier(flags_of(f), MCL_SCOPE_SIMDGROUP);
}

FN void mem_fence(cl_mem_fence_flags f) { __mcl_fence(flags_of(f), MCL_SEQ_CST, MCL_SCOPE_THREADGROUP); }
FN void read_mem_fence(cl_mem_fence_flags f) { mem_fence(f); }
FN void write_mem_fence(cl_mem_fence_flags f) { mem_fence(f); }
FN void atomic_work_item_fence(cl_mem_fence_flags f, memory_order o, memory_scope s) {
  if (o != memory_order_relaxed) __mcl_fence(flags_of(f), MCL_SEQ_CST, scope_of(s));
}
