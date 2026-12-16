// Enqueuing from kernels. enqueue_kernel and enqueue_marker write a record to the queue's
// buffer, and the runtime runs them after the kernel (runtime/enqueue.mm). The layout is
// compiler/abi.h's DeviceQueue, DeviceEvent and EnqueueRecord.
//
// These are the functions that Clang calls, by its names. Its queue_t and clk_event_t reach
// the back end as a global pointer and a ulong (compiler/air_lower.cc), and a block's kernel
// as its number among the program's block kernels. Compiled with the device enqueue feature
// and the generic address space (tools/gen/build_kernellib.py).
#include "mcl.h"

struct mcl_event {
  int status;
  uint refs;
  ulong profiling; // where the host writes the time, when the event completes
  ulong time;      // the time, once it has
  ulong pad;
};
struct mcl_events {
  uint count, max;
  uint pad[2];
  struct mcl_event e[];
};
struct mcl_dq {
  uint used, capacity;
  global struct mcl_events *events;
  uint pad[12];
  uchar data[];
};
struct mcl_record {
  uint size, block, flags, dims;
  ulong offset[3], gsize[3], lsize[3];
  uint locals, waits;
  ulong event;
  uint literal_size, pad;
};

#define QUEUE global struct mcl_dq *
#define NO_EVENT 0xffffffffffffffffUL
#define MARKER 0xffffffffu
#define INLINE __attribute__((always_inline))

INLINE QUEUE mcl_default_queue(void) AIR("_Z17get_default_queuev");
INLINE QUEUE mcl_default_queue(void) { return (QUEUE)__mcl_root()->device_queue; }

// --- ndrange_t ---------------------------------------------------------------------------

INLINE static ndrange_t range(uint dims, const private size_t *o, const private size_t *g, const private size_t *l) {
  ndrange_t r;
  r.workDimension = dims;
  for (uint i = 0; i < 3; i++) {
    r.globalWorkOffset[i] = o && i < dims ? o[i] : 0;
    r.globalWorkSize[i] = i < dims ? g[i] : 1;
    r.localWorkSize[i] = l && i < dims ? l[i] : 0;
  }
  return r;
}
FN ndrange_t ndrange_1D(size_t g) { return range(1, 0, &g, 0); }
FN ndrange_t ndrange_1D(size_t g, size_t l) { return range(1, 0, &g, &l); }
FN ndrange_t ndrange_1D(size_t o, size_t g, size_t l) { return range(1, &o, &g, &l); }
FN ndrange_t ndrange_2D(const private size_t g[2]) { return range(2, 0, g, 0); }
FN ndrange_t ndrange_2D(const private size_t g[2], const private size_t l[2]) { return range(2, 0, g, l); }
FN ndrange_t ndrange_2D(const private size_t o[2], const private size_t g[2], const private size_t l[2]) { return range(2, o, g, l); }
FN ndrange_t ndrange_3D(const private size_t g[3]) { return range(3, 0, g, 0); }
FN ndrange_t ndrange_3D(const private size_t g[3], const private size_t l[3]) { return range(3, 0, g, l); }
FN ndrange_t ndrange_3D(const private size_t o[3], const private size_t g[3], const private size_t l[3]) { return range(3, o, g, l); }

// --- Events ------------------------------------------------------------------------------

INLINE static global struct mcl_events *table(void) {
  QUEUE q = mcl_default_queue();
  return q ? q->events : 0;
}
INLINE static ulong newEvent(QUEUE q, int status) {
  if (!q) return NO_EVENT;
  global struct mcl_events *t = q->events;
  uint e = atomic_inc(&t->count);
  if (e >= t->max) return NO_EVENT;
  t->e[e].status = status;
  t->e[e].refs = 1;
  t->e[e].profiling = 0;
  t->e[e].time = 0;
  return e;
}

INLINE ulong mcl_create_user_event(void) AIR("_Z17create_user_eventv");
INLINE ulong mcl_create_user_event(void) { return newEvent(mcl_default_queue(), CL_SUBMITTED); }
INLINE bool mcl_is_valid_event(ulong e) AIR("_Z14is_valid_event12ocl_clkevent");
INLINE bool mcl_is_valid_event(ulong e) { return e != NO_EVENT; }
INLINE void mcl_retain_event(ulong e) AIR("_Z12retain_event12ocl_clkevent");
INLINE void mcl_retain_event(ulong e) {}
INLINE void mcl_release_event(ulong e) AIR("_Z13release_event12ocl_clkevent");
INLINE void mcl_release_event(ulong e) {}

INLINE void mcl_set_user_event_status(ulong e, int s) AIR("_Z21set_user_event_status12ocl_clkeventi");
INLINE void mcl_set_user_event_status(ulong e, int s) {
  global struct mcl_events *t = table();
  if (t && e < t->max) atomic_xchg((volatile global int *)&t->e[e].status, s);
}
INLINE void mcl_capture(ulong e, int name, global void *value) AIR("_Z28capture_event_profiling_info12ocl_clkeventiPU3AS1v");
INLINE void mcl_capture(ulong e, int name, global void *value) {
  global struct mcl_events *t = table();
  if (!t || e >= t->max || name != CLK_PROFILING_COMMAND_EXEC_TIME) return;
  // Either the host sees the address when the event completes, or this sees it complete.
  // (Apple's GPUs have no 64-bit exchange.)
  *(volatile global ulong *)&t->e[e].profiling = (ulong)value;
  atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_seq_cst, memory_scope_device);
  if (atomic_add((volatile global int *)&t->e[e].status, 0) == 0) { // CL_COMPLETE
    ulong time = *(volatile global ulong *)&t->e[e].time;
    ((global ulong *)value)[0] = time, ((global ulong *)value)[1] = time;
  }
}

// --- Enqueuing ---------------------------------------------------------------------------

INLINE static int record(QUEUE q, uint flags, const private ndrange_t *nd, uint index, uint waits, const ulong *wait, ulong *ret,
                         const void *block, uint locals, const private size_t *sizes) {
  if (!q) return CLK_INVALID_QUEUE;
  if (flags > CLK_ENQUEUE_FLAGS_WAIT_WORK_GROUP) return CLK_ENQUEUE_FAILURE;
  if ((waits == 0) != (wait == 0)) return CLK_INVALID_EVENT_WAIT_LIST;
  for (uint i = 0; i < waits; i++)
    if (wait[i] == NO_EVENT) return CLK_INVALID_EVENT_WAIT_LIST;
  uint dims = nd ? nd->workDimension : 1;
  if (nd) {
    if (dims < 1 || dims > 3) return CLK_INVALID_NDRANGE;
    size_t n = 1;
    for (uint i = 0; i < dims; i++) {
      if (!nd->globalWorkSize[i]) return CLK_INVALID_NDRANGE;
      n *= nd->localWorkSize[i] ? nd->localWorkSize[i] : 1;
    }
    if (n > 1024) return CLK_INVALID_NDRANGE;
  }
  for (uint i = 0; i < locals; i++)
    if (!sizes[i]) return CLK_INVALID_ARG_SIZE;
  uint literal = block ? *(const uint *)block : 0;
  uint head = (sizeof(struct mcl_record) + 4 * locals + 7) & ~7u;
  head = (head + 8 * waits + 15) & ~15u;
  uint size = head + ((literal + 15) & ~15u);
  ulong event = NO_EVENT;
  if (ret) {
    event = newEvent(q, CL_QUEUED);
    if (event == NO_EVENT) return CLK_EVENT_ALLOCATION_FAILURE;
  }
  uint at = atomic_add(&q->used, size);
  if (at + size > q->capacity) return CLK_DEVICE_QUEUE_FULL;
  global struct mcl_record *r = (global struct mcl_record *)(q->data + at);
  r->block = index, r->flags = flags, r->dims = dims;
  for (uint i = 0; i < 3; i++) {
    r->offset[i] = nd ? nd->globalWorkOffset[i] : 0;
    r->gsize[i] = nd ? nd->globalWorkSize[i] : 1;
    r->lsize[i] = nd ? nd->localWorkSize[i] : 0;
  }
  r->locals = locals, r->waits = waits, r->event = event, r->literal_size = literal;
  global uint *ls = (global uint *)(r + 1);
  for (uint i = 0; i < locals; i++) ls[i] = sizes[i];
  global ulong *ws = (global ulong *)((global uchar *)r + ((sizeof(struct mcl_record) + 4 * locals + 7) & ~7u));
  for (uint i = 0; i < waits; i++) ws[i] = wait[i];
  // By bytes, which may alias the captures' types: by any other type, the stores of
  // captures of other types could be dropped as never read.
  global uchar *lit = (global uchar *)r + head;
  for (uint i = 0; i < literal; i++) lit[i] = ((const uchar *)block)[i];
  r->size = size;
  if (ret) *ret = event;
  return CLK_SUCCESS;
}

#define KERNEL(invoke) ((uint)(ulong)(invoke))

INLINE int __enqueue_kernel_basic(QUEUE q, uint flags, const private ndrange_t *nd, const void *invoke, const void *block) {
  return record(q, flags, nd, KERNEL(invoke), 0, 0, 0, block, 0, 0);
}
INLINE int __enqueue_kernel_basic_events(QUEUE q, uint flags, const private ndrange_t *nd, uint waits, const ulong *wait, ulong *ret,
                                         const void *invoke, const void *block) {
  return record(q, flags, nd, KERNEL(invoke), waits, wait, ret, block, 0, 0);
}
INLINE int __enqueue_kernel_varargs(QUEUE q, uint flags, const private ndrange_t *nd, const void *invoke, const void *block, uint locals,
                                    const private size_t *sizes) {
  return record(q, flags, nd, KERNEL(invoke), 0, 0, 0, block, locals, sizes);
}
INLINE int __enqueue_kernel_events_varargs(QUEUE q, uint flags, const private ndrange_t *nd, uint waits, const ulong *wait, ulong *ret,
                                           const void *invoke, const void *block, uint locals, const private size_t *sizes) {
  return record(q, flags, nd, KERNEL(invoke), waits, wait, ret, block, locals, sizes);
}

INLINE int mcl_enqueue_marker(QUEUE q, uint waits, const ulong *wait, ulong *ret) AIR("_Z14enqueue_marker9ocl_queuejPU3AS4K12ocl_clkeventPU3AS4S0_");
INLINE int mcl_enqueue_marker(QUEUE q, uint waits, const ulong *wait, ulong *ret) {
  if (!waits || !wait || !ret) return CLK_INVALID_EVENT_WAIT_LIST;
  return record(q, 0, 0, MARKER, waits, wait, ret, 0, 0, 0);
}
// The SPIR-V reader's name: private pointers.
INLINE int mcl_enqueue_marker_p(QUEUE q, uint waits, const private ulong *wait, private ulong *ret) AIR("_Z14enqueue_marker9ocl_queuejPK12ocl_clkeventPS0_");
INLINE int mcl_enqueue_marker_p(QUEUE q, uint waits, const private ulong *wait, private ulong *ret) {
  return mcl_enqueue_marker(q, waits, wait, ret);
}

// --- Kernel queries ----------------------------------------------------------------------
// Block kernels are small; the runtime refuses a work-group larger than its pipeline allows.

INLINE uint __get_kernel_work_group_size_impl(const void *invoke, const void *block) { return 256; }
INLINE uint __get_kernel_preferred_work_group_size_multiple_impl(const void *invoke, const void *block) { return 32; }
INLINE uint __get_kernel_max_sub_group_size_for_ndrange_impl(const private ndrange_t *nd, const void *invoke, const void *block) {
  size_t n = 1;
  for (uint i = 0; i < nd->workDimension; i++) n *= nd->localWorkSize[i] ? nd->localWorkSize[i] : 1;
  return n < 32 ? (uint)n : 32;
}
INLINE uint __get_kernel_sub_group_count_for_ndrange_impl(const private ndrange_t *nd, const void *invoke, const void *block) {
  size_t n = 1;
  for (uint i = 0; i < nd->workDimension; i++) n *= nd->localWorkSize[i] ? nd->localWorkSize[i] : 1;
  return (uint)((n + 31) / 32);
}
