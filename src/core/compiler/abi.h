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
  uint64_t device_queue; // the default on-device queue's buffer, or 0
};
static_assert(sizeof(Root) == 120 && offsetof(Root, printf_buffer) == 88);

// Where `samplers` points: the table of samplers, then the locks of 64-bit atomics, one 32-bit
// word each (air_ops.cc). One table for the device, since what a lock guards can be used by
// several kernels, queues and contexts at a time. All zero when no kernel is running.
constexpr uint32_t kLocksAt = 128, kLocks = 4096; // bytes, count: a power of two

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

// An on-device queue (enqueue_kernel, kernellib/enqueue.cl) is a buffer: this header, then
// the records of what kernels enqueued. The runtime runs the records after the kernel that
// made them (runtime/enqueue.mm). Device-side events are in a table of the context's that
// all its device queues share.
struct DeviceQueue {
  uint32_t used;     // bytes of records, perhaps more than fit
  uint32_t capacity; // bytes for records
  uint64_t events;   // GPU address of the EventTable
  uint32_t pad[12];
};
static_assert(sizeof(DeviceQueue) == 64);
struct EventTable {
  uint32_t count, max; // handed out, and room for
  uint32_t pad[2];
  // then DeviceEvents
};
struct DeviceEvent {
  int32_t status;     // CL_COMPLETE (0) or less once done
  uint32_t refs;
  uint64_t profiling; // where capture_event_profiling_info wants the times, or 0
  uint64_t time;      // the command's, in ns, written before the status
  uint64_t pad;
};
static_assert(sizeof(DeviceEvent) == 32);
// One enqueue_kernel or enqueue_marker. Then the local sizes (uint32, padded to 8 bytes), the
// events to wait for (uint64), and the block literal at 16 bytes.
struct EnqueueRecord {
  uint32_t size;   // of all of it, a multiple of 16; 0 ends the records
  uint32_t kernel; // the program's block kernel, or kMarker
  uint32_t flags, dims;
  uint64_t offset[3], global[3], local[3];
  uint32_t locals, waits;
  uint64_t event;  // index of its event, or kNoEvent
  uint32_t literal_size, pad;
};
static_assert(sizeof(EnqueueRecord) == 112);
constexpr uint32_t kMarker = ~0u;
constexpr uint64_t kNoEvent = ~0ull; // CLK_NULL_EVENT

} // namespace mcl
