// The kernel library's view of what the runtime binds, and of the values that the AIR
// back end (src/core/compiler/air_lower.cc) supplies. Keep in step with compiler/abi.h.
#ifndef MCL_H
#define MCL_H

#define OVL __attribute__((overloadable))
#define FN __attribute__((overloadable, always_inline))
#define CONSTFN __attribute__((overloadable, always_inline, const))
#define AIR(name) __asm__(name)

struct mcl_root {
  ulong global_offset[3];
  ulong global_size[3];
  uint num_groups[3];
  uint enqueued_local_size[3];
  uint work_dim;
  uint group_base[3];
  ulong printf_buffer;
  ulong globals;
  constant void *constant *samplers;
  ulong device_queue;
};

struct mcl_image {
  global void *tex;
  ulong reserved;
  int width, height, depth, array_size;
  uint order, type, samples, levels;
  uint flags; // MCL_IMAGE_*
  uint pad[3];
};
#define MCL_IMAGE_NO_ALPHA 1u // the border colour is (0,0,0,1)

// Resolved by the back end to kernel inputs, threaded through calls that need them.
__attribute__((const)) constant struct mcl_root *__mcl_root(void) AIR("__mcl_root");
__attribute__((const)) uint3 __mcl_global_pos(void) AIR("__mcl_global_pos");
__attribute__((const)) uint3 __mcl_local_pos(void) AIR("__mcl_local_pos");
__attribute__((const)) uint3 __mcl_group_pos(void) AIR("__mcl_group_pos");
__attribute__((const)) uint3 __mcl_local_size(void) AIR("__mcl_local_size");
__attribute__((const)) uint __mcl_simd_lane(void) AIR("__mcl_simd_lane");
__attribute__((const)) uint __mcl_simd_size(void) AIR("__mcl_simd_size");
__attribute__((const)) uint __mcl_simd_id(void) AIR("__mcl_simd_id");
__attribute__((const)) uint __mcl_simd_count(void) AIR("__mcl_simd_count");
__attribute__((const)) uint __mcl_simd_enqueued_count(void) AIR("__mcl_simd_enqueued_count");

// Metal memory flags and scopes.
enum { MCL_MEM_DEVICE = 1, MCL_MEM_THREADGROUP = 2, MCL_MEM_TEXTURE = 4 };
enum { MCL_SCOPE_THREAD = 0, MCL_SCOPE_THREADGROUP = 1, MCL_SCOPE_DEVICE = 2, MCL_SCOPE_SIMDGROUP = 4 };
enum { MCL_SEQ_CST = 5 };
__attribute__((convergent)) void __mcl_wg_barrier(uint flags, uint scope) AIR("air.wg.barrier");
__attribute__((convergent)) void __mcl_simd_barrier(uint flags, uint scope) AIR("air.simdgroup.barrier");
void __mcl_fence(uint flags, uint order, uint scope) AIR("air.atomic.fence");
__attribute__((convergent)) ulong __mcl_simd_active(void) AIR("air.simd_active_threads_mask.i64");
__attribute__((convergent)) bool __mcl_simd_first(void) AIR("air.simd_is_first");

#endif
