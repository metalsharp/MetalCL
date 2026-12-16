// Work-group collective functions (__opencl_c_work_group_collective_functions), from the
// sub-group functions. Each sub-group combines its own values; its result goes to a slot of
// a small block of local memory; every work-item then combines the slots itself, in the same
// order, so all get the same value, also for float. No atomics are needed, which matters
// because Apple's GPUs have none for 64-bit integers in local memory.
#include "mcl.h"
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION __cl_clang_function_scope_local_variables : enable

#define CV __attribute__((overloadable, always_inline, convergent))

// One slot for each sub-group: at most 1024 work-items in sub-groups of 32.
#define SLOTS 32

CV static local ulong *slots(void) {
  local ulong s[SLOTS];
  return s;
}

CV static void sync(void) { __mcl_wg_barrier(MCL_MEM_THREADGROUP, MCL_SCOPE_THREADGROUP); }

// The last work-item of this sub-group, which holds its inclusive scan.
CV static bool last_in_sub_group(void) { return get_sub_group_local_id() == get_sub_group_size() - 1; }

CV int work_group_all(int p) {
  int r = sub_group_all(p);
  uint n = get_num_sub_groups();
  if (n == 1) return r;
  local int *s = (local int *)slots();
  if (get_sub_group_local_id() == 0) s[get_sub_group_id()] = r;
  sync();
  for (uint i = 0; i < n; i++) r &= s[i];
  sync();
  return r;
}

CV int work_group_any(int p) {
  int r = sub_group_any(p);
  uint n = get_num_sub_groups();
  if (n == 1) return r;
  local int *s = (local int *)slots();
  if (get_sub_group_local_id() == 0) s[get_sub_group_id()] = r;
  sync();
  for (uint i = 0; i < n; i++) r |= s[i];
  sync();
  return r;
}

#define BROADCAST(T)                                                                                                  \
  CV static T broadcast_##T(T a, bool from) {                                                                       \
    local T *s = (local T *)slots();                                                                                \
    if (from) s[0] = a;                                                                                             \
    sync();                                                                                                         \
    T r = s[0];                                                                                                     \
    sync();                                                                                                         \
    return r;                                                                                                       \
  }                                                                                                                 \
  CV T work_group_broadcast(T a, size_t x) { return broadcast_##T(a, get_local_id(0) == x); }                      \
  CV T work_group_broadcast(T a, size_t x, size_t y) {                                                             \
    return broadcast_##T(a, get_local_id(0) == x && get_local_id(1) == y);                                         \
  }                                                                                                                 \
  CV T work_group_broadcast(T a, size_t x, size_t y, size_t z) {                                                   \
    return broadcast_##T(a, get_local_id(0) == x && get_local_id(1) == y && get_local_id(2) == z);                 \
  }

// OP(a, b) combines two values.
#define COLLECTIVE(T, NAME, OP)                                                                                   \
  static inline T op_##NAME##_##T(T a, T b) { return OP(a, b); }                                                   \
  CV T work_group_reduce_##NAME(T x) {                                                                             \
    T r = sub_group_reduce_##NAME(x);                                                                               \
    uint n = get_num_sub_groups();                                                                                  \
    if (n == 1) return r;                                                                                           \
    local T *s = (local T *)slots();                                                                                \
    if (get_sub_group_local_id() == 0) s[get_sub_group_id()] = r;                                                   \
    sync();                                                                                                         \
    r = s[0];                                                                                                       \
    for (uint i = 1; i < n; i++) r = op_##NAME##_##T(r, s[i]);                                                      \
    sync();                                                                                                         \
    return r;                                                                                                       \
  }                                                                                                                 \
  CV T work_group_scan_inclusive_##NAME(T x) {                                                                     \
    T v = sub_group_scan_inclusive_##NAME(x);                                                                       \
    uint n = get_num_sub_groups(), g = get_sub_group_id();                                                          \
    if (n == 1) return v;                                                                                           \
    local T *s = (local T *)slots();                                                                                \
    if (last_in_sub_group()) s[g] = v;                                                                              \
    sync();                                                                                                         \
    if (g != 0) {                                                                                                   \
      T p = s[0];                                                                                                   \
      for (uint i = 1; i < g; i++) p = op_##NAME##_##T(p, s[i]);                                                    \
      v = op_##NAME##_##T(p, v);                                                                                    \
    }                                                                                                               \
    sync();                                                                                                         \
    return v;                                                                                                       \
  }                                                                                                                 \
  CV T work_group_scan_exclusive_##NAME(T x) {                                                                     \
    T e = sub_group_scan_exclusive_##NAME(x);                                                                       \
    uint n = get_num_sub_groups(), g = get_sub_group_id();                                                          \
    if (n == 1) return e;                                                                                           \
    local T *s = (local T *)slots();                                                                                \
    if (last_in_sub_group()) s[g] = op_##NAME##_##T(e, x);                                                          \
    sync();                                                                                                         \
    if (g != 0) {                                                                                                   \
      T p = s[0];                                                                                                   \
      for (uint i = 1; i < g; i++) p = op_##NAME##_##T(p, s[i]);                                                    \
      /* The first work-item of a sub-group has only what comes before it. */                                     \
      e = get_sub_group_local_id() == 0 ? p : op_##NAME##_##T(p, e);                                               \
    }                                                                                                               \
    sync();                                                                                                         \
    return e;                                                                                                       \
  }

#define ADD(a, b) ((a) + (b))
#define ALL(T, MIN, MAX)                                                                                              \
  BROADCAST(T)                                                                                                      \
  COLLECTIVE(T, add, ADD)                                                                                        \
  COLLECTIVE(T, min, MIN)                                                                                        \
  COLLECTIVE(T, max, MAX)

ALL(int, min, max)
ALL(uint, min, max)
ALL(long, min, max)
ALL(ulong, min, max)
ALL(float, fmin, fmax)
ALL(half, fmin, fmax)
ALL(double, fmin, fmax)
