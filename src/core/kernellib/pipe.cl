// Pipes. A pipe is a buffer (runtime/memory.mm clCreatePipe): a header, then a ring of
// packets. A kernel either reads a pipe or writes it, and what one kernel writes the next
// can read, so a reservation takes its packets at once and committing it has nothing to do.
//
// These are the functions that Clang calls for the pipe built-ins, by the names it gives
// them. Its pipe and reserve_id_t types reach the back end as a global pointer and a ulong
// (compiler/air_lower.cc); the packet pointers are generic, so this file is compiled with
// the generic address space (tools/gen/build_kernellib.py).
#include "mcl.h"

#pragma OPENCL EXTENSION __cl_clang_function_scope_local_variables : enable

struct mcl_pipe {
  uint read, write; // packets taken and given, counting from the start
  uint packets, packet_size;
  uint pad[12];
  uchar data[];
};

#define NONE 0xffffffffffffffffUL // CLK_NULL_RESERVE_ID
#define PIPE global struct mcl_pipe *p
#define INLINE __attribute__((always_inline))

// The first of `n` packets, to read or to write, or NONE.
INLINE static ulong reserve(PIPE, uint n, bool write) {
  volatile global uint *mine = write ? &p->write : &p->read, *theirs = write ? &p->read : &p->write;
  uint at = *mine;
  for (;;) {
    uint other = *theirs;
    uint have = write ? p->packets - (at - other) : other - at;
    if (n == 0 || n > have) return NONE;
    uint was = atomic_cmpxchg(mine, at, at + n);
    if (was == at) return at;
    at = was;
  }
}

INLINE static global uchar *slot(PIPE, uint i, uint size) { return p->data + (size_t)(i % p->packets) * size; }

INLINE static void copy(void *to, const void *from, uint size) {
  uchar *t = (uchar *)to;
  const uchar *f = (const uchar *)from;
  for (uint i = 0; i < size; i++) t[i] = f[i];
}

INLINE int __read_pipe_2(PIPE, void *packet, uint size, uint align) {
  ulong r = reserve(p, 1, false);
  if (r == NONE) return -1;
  copy(packet, slot(p, (uint)r, size), size);
  return 0;
}
INLINE int __write_pipe_2(PIPE, const void *packet, uint size, uint align) {
  ulong r = reserve(p, 1, true);
  if (r == NONE) return -1;
  copy(slot(p, (uint)r, size), packet, size);
  return 0;
}
INLINE int __read_pipe_4(PIPE, ulong id, uint index, void *packet, uint size, uint align) {
  copy(packet, slot(p, (uint)id + index, size), size);
  return 0;
}
INLINE int __write_pipe_4(PIPE, ulong id, uint index, const void *packet, uint size, uint align) {
  copy(slot(p, (uint)id + index, size), packet, size);
  return 0;
}

INLINE ulong __reserve_read_pipe(PIPE, uint n, uint size, uint align) { return reserve(p, n, false); }
INLINE ulong __reserve_write_pipe(PIPE, uint n, uint size, uint align) { return reserve(p, n, true); }
INLINE void __commit_read_pipe(PIPE, ulong id, uint size, uint align) {}
INLINE void __commit_write_pipe(PIPE, ulong id, uint size, uint align) {}

// For a work-group or sub-group: one work-item reserves, and all have its reservation.
INLINE static ulong group_reserve(PIPE, uint n, bool write) {
  local ulong r;
  if (get_local_linear_id() == 0) r = reserve(p, n, write);
  barrier(CLK_LOCAL_MEM_FENCE);
  ulong v = r;
  barrier(CLK_LOCAL_MEM_FENCE);
  return v;
}
INLINE ulong __work_group_reserve_read_pipe(PIPE, uint n, uint size, uint align) { return group_reserve(p, n, false); }
INLINE ulong __work_group_reserve_write_pipe(PIPE, uint n, uint size, uint align) { return group_reserve(p, n, true); }
INLINE void __work_group_commit_read_pipe(PIPE, ulong id, uint size, uint align) {}
INLINE void __work_group_commit_write_pipe(PIPE, ulong id, uint size, uint align) {}

INLINE ulong __sub_group_reserve_read_pipe(PIPE, uint n, uint size, uint align) {
  return sub_group_broadcast(get_sub_group_local_id() == 0 ? reserve(p, n, false) : 0, 0);
}
INLINE ulong __sub_group_reserve_write_pipe(PIPE, uint n, uint size, uint align) {
  return sub_group_broadcast(get_sub_group_local_id() == 0 ? reserve(p, n, true) : 0, 0);
}
INLINE void __sub_group_commit_read_pipe(PIPE, ulong id, uint size, uint align) {}
INLINE void __sub_group_commit_write_pipe(PIPE, ulong id, uint size, uint align) {}

INLINE static uint count(PIPE) { return *(volatile global uint *)&p->write - *(volatile global uint *)&p->read; }
INLINE uint __get_pipe_num_packets_ro(PIPE, uint size, uint align) { return count(p); }
INLINE uint __get_pipe_num_packets_wo(PIPE, uint size, uint align) { return count(p); }
INLINE uint __get_pipe_max_packets_ro(PIPE, uint size, uint align) { return p->packets; }
INLINE uint __get_pipe_max_packets_wo(PIPE, uint size, uint align) { return p->packets; }

INLINE bool mcl_is_valid_reserve_id(ulong id) AIR("_Z19is_valid_reserve_id13ocl_reserveid");
INLINE bool mcl_is_valid_reserve_id(ulong id) { return id != NONE; }
