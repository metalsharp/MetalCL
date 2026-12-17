// cl_khr_command_buffer: commands recorded once, and enqueued together any number of times.
//
// A recorded command is the event that the clEnqueue* function would have queued: submit()
// hands it over instead (Recording). All checks, and the kernel's arguments, are settled
// then. To enqueue the command buffer is to queue one event, whose encode() runs those of the
// recorded commands in order, into one Metal command buffer or a few. The encoders order the commands,
// so synchronization points need no work of their own. A kernel that enqueues kernels needs
// the host after it; a command buffer with one is queued as a chain of events (chain()).
#include "objects.h"

struct _cl_command_buffer_khr : mcl::Object<mcl::Magic::CommandBuffer> {
  static constexpr auto kMagic = mcl::Magic::CommandBuffer;
  mcl::Ref<_cl_command_queue> queue;
  std::vector<cl_command_buffer_properties_khr> properties;
  std::mutex lock; // recording
  bool finalized = false, chained = false;
  cl_uint points = 0;                // commands recorded, and so the last synchronization point
  std::vector<mcl::Event> commands; // those with work to do
};

namespace mcl {
namespace {

using Buffer = cl_command_buffer_khr;
// Long ones go to the GPU in parts, so that it starts on the first while the rest is encoded.
// Not in many: Metal limits the command buffers in flight.
constexpr size_t kPart = 64, kMaxParts = 8;
constexpr cl_command_queue_properties kSupported = CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE | CL_QUEUE_PROFILING_ENABLE;

// Encodes `c`, recorded earlier, as part of `e`. What is left for the host goes to `after`.
cl_int encodeInto(Queue &q, _cl_event &e, const Event &c, std::vector<std::function<void()>> &after) {
  cl_int err = c->encode(q, e);
  if (e.finish) after.push_back(std::exchange(e.finish, nullptr));
  return err;
}

// One event for all of the commands.
cl_int together(Buffer b, cl_command_queue q, cl_uint n, const cl_event *list, cl_event *ev) {
  Event e = newCommand(q, CL_COMMAND_COMMAND_BUFFER_KHR);
  e->keep.push_back(std::make_shared<Ref<_cl_command_buffer_khr>>(b));
  if (!b->commands.empty())
    e->encode = [b](Queue &mq, _cl_event &self) -> cl_int {
      std::vector<std::function<void()>> after;
      const size_t count = b->commands.size(), part = std::max(kPart, (count + kMaxParts - 1) / kMaxParts);
      for (size_t i = 0; i < count; i++) {
        if (i && i % part == 0) commitPart(mq, self);
        if (cl_int err = encodeInto(mq, self, b->commands[i], after)) {
          if (!i) return err;
          self.failed = err; // the GPU still runs what came before
          break;
        }
      }
      mq.encoded += int((count - 1) % part);
      if (!after.empty()) self.finish = [after = std::move(after)] { for (auto &f : after) f(); };
      return CL_SUCCESS;
    };
  return submit(e, n, list, ev);
}

// An event for each command, and one for the whole that the application sees.
cl_int chain(Buffer b, cl_command_queue q, cl_uint n, const cl_event *list, cl_event *ev) {
  auto keep = std::make_shared<Ref<_cl_command_buffer_khr>>(b);
  Event first, last;
  for (const Event &c : b->commands) {
    Event e = newCommand(q, c->type);
    e->keep.push_back(keep);
    e->hold = c->hold, e->enqueues = c->enqueues;
    e->encode = [c = c.get()](Queue &mq, _cl_event &self) { return c->encode(mq, self); };
    cl_event before = last.get();
    if (cl_int err = last ? submit(e, 1, &before, nullptr) : submit(e, n, list, nullptr)) return err;
    if (!first) first = e;
    last = e;
  }
  Event whole = newCommand(q, CL_COMMAND_COMMAND_BUFFER_KHR);
  whole->finish = [first, w = whole.get()] { w->t_start = first->t_start; };
  cl_event before = last.get();
  return submit(whole, 1, &before, ev);
}

// Records what `enqueue`, a call of a clEnqueue* function on the given queue, would queue.
template <class F>
cl_int record(Buffer b, cl_command_queue q, const cl_command_properties_khr *props, cl_uint n, const cl_sync_point_khr *list,
              cl_sync_point_khr *point, cl_mutable_command_khr *handle, F enqueue) {
  if (!valid(b)) return CL_INVALID_COMMAND_BUFFER_KHR;
  if (q) return CL_INVALID_COMMAND_QUEUE; // for cl_khr_command_buffer_multi_device
  std::lock_guard l(b->lock);
  if (b->finalized) return CL_INVALID_OPERATION;
  if ((props && *props) || handle) return CL_INVALID_VALUE;
  if (!n != !list) return CL_INVALID_SYNC_POINT_WAIT_LIST_KHR;
  for (cl_uint i = 0; i < n; i++)
    if (!list[i] || list[i] > b->points) return CL_INVALID_SYNC_POINT_WAIT_LIST_KHR;
  Event e;
  @autoreleasepool {
    Recording r(&e);
    if (cl_int err = enqueue(b->queue.get())) return err;
  }
  if (e && e->encode) {
    b->chained |= e->hold;
    e->direct = nullptr;
    b->commands.push_back(e);
  }
  b->points++;
  if (point) *point = b->points;
  return CL_SUCCESS;
}

} // namespace
} // namespace mcl

using namespace mcl;

#define COMMAND cl_command_buffer_khr b, cl_command_queue q, const cl_command_properties_khr *props
#define SYNC cl_uint n, const cl_sync_point_khr *list, cl_sync_point_khr *point, cl_mutable_command_khr *handle
#define RECORD(call) record(b, q, props, n, list, point, handle, [&](cl_command_queue cq) { return call; })

API cl_command_buffer_khr CL_API_CALL clCreateCommandBufferKHR(cl_uint count, const cl_command_queue *queues, const cl_command_buffer_properties_khr *props, cl_int *err) {
  auto fail = [&](cl_int e) { if (err) *err = e; return nullptr; };
  if (count != 1 || !queues) return fail(CL_INVALID_VALUE);
  if (!hostQueue(queues[0])) return fail(CL_INVALID_COMMAND_QUEUE);
  std::vector<cl_command_buffer_properties_khr> list;
  for (auto *p = props; p; p += 2) {
    list.push_back(*p);
    if (!*p) break;
    list.push_back(p[1]);
    if (*p != CL_COMMAND_BUFFER_FLAGS_KHR || list.size() > 2) return fail(CL_INVALID_VALUE);
    // The flags there are belong to extensions that are not offered.
    const cl_command_buffer_flags_khr known = 1 << 0 | 1 << 1 | 1 << 2; // simultaneous use, mutable, device-side sync
    if (p[1]) return fail(p[1] & ~known ? CL_INVALID_VALUE : CL_INVALID_PROPERTY);
  }
  auto *b = new _cl_command_buffer_khr;
  b->queue = Ref<_cl_command_queue>(queues[0]);
  b->properties = std::move(list);
  if (err) *err = CL_SUCCESS;
  return b;
}
API cl_int CL_API_CALL clRetainCommandBufferKHR(cl_command_buffer_khr b) { return retainApi(b, CL_INVALID_COMMAND_BUFFER_KHR); }
API cl_int CL_API_CALL clReleaseCommandBufferKHR(cl_command_buffer_khr b) { return releaseApi(b, CL_INVALID_COMMAND_BUFFER_KHR); }
API cl_int CL_API_CALL clFinalizeCommandBufferKHR(cl_command_buffer_khr b) {
  if (!valid(b)) return CL_INVALID_COMMAND_BUFFER_KHR;
  std::lock_guard l(b->lock);
  if (b->finalized) return CL_INVALID_OPERATION;
  b->finalized = true;
  return CL_SUCCESS;
}
API cl_int CL_API_CALL clEnqueueCommandBufferKHR(cl_uint count, cl_command_queue *queues, cl_command_buffer_khr b, cl_uint n, const cl_event *list, cl_event *ev) {
  if (!valid(b)) return CL_INVALID_COMMAND_BUFFER_KHR;
  {
    std::lock_guard l(b->lock); // nothing changes once it is finalized
    if (!b->finalized) return CL_INVALID_OPERATION;
  }
  if (!count != !queues || count > 1) return CL_INVALID_VALUE;
  cl_command_queue q = queues ? queues[0] : b->queue.get();
  if (!hostQueue(q)) return CL_INVALID_COMMAND_QUEUE;
  if (q->props & ~kSupported) return CL_INCOMPATIBLE_COMMAND_QUEUE_KHR;
  if (q->device != b->queue->device) return CL_INVALID_DEVICE;
  if (q->context.get() != b->queue->context.get()) return CL_INVALID_CONTEXT;
  if (cl_int e = checkWaitList(q->context.get(), n, list)) return e;
  @autoreleasepool { return b->chained ? chain(b, q, n, list, ev) : together(b, q, n, list, ev); }
}
API cl_int CL_API_CALL clGetCommandBufferInfoKHR(cl_command_buffer_khr b, cl_command_buffer_info_khr p, size_t size, void *value, size_t *ret) {
  if (!valid(b)) return CL_INVALID_COMMAND_BUFFER_KHR;
  Info i{size, value, ret};
  switch (p) {
  case CL_COMMAND_BUFFER_NUM_QUEUES_KHR: return i.put<cl_uint>(1);
  case CL_COMMAND_BUFFER_QUEUES_KHR: return i.put<cl_command_queue>(b->queue.get());
  case CL_COMMAND_BUFFER_REFERENCE_COUNT_KHR: return i.put<cl_uint>(b->api_refs);
  case CL_COMMAND_BUFFER_STATE_KHR: {
    std::lock_guard l(b->lock);
    return i.put<cl_command_buffer_state_khr>(b->finalized ? CL_COMMAND_BUFFER_STATE_EXECUTABLE_KHR : CL_COMMAND_BUFFER_STATE_RECORDING_KHR);
  }
  case CL_COMMAND_BUFFER_PROPERTIES_ARRAY_KHR: return i.list(b->properties);
  case CL_COMMAND_BUFFER_CONTEXT_KHR: return i.put<cl_context>(b->queue->context.get());
  }
  return CL_INVALID_VALUE;
}

API cl_int CL_API_CALL clCommandBarrierWithWaitListKHR(COMMAND, SYNC) { return RECORD((void(cq), CL_SUCCESS)); }
API cl_int CL_API_CALL clCommandCopyBufferKHR(COMMAND, cl_mem s, cl_mem d, size_t so, size_t dof, size_t size, SYNC) {
  return RECORD(clEnqueueCopyBuffer(cq, s, d, so, dof, size, 0, nullptr, nullptr));
}
API cl_int CL_API_CALL clCommandCopyBufferRectKHR(COMMAND, cl_mem s, cl_mem d, const size_t *so, const size_t *dof, const size_t *r, size_t sr, size_t ss, size_t dr, size_t ds, SYNC) {
  return RECORD(clEnqueueCopyBufferRect(cq, s, d, so, dof, r, sr, ss, dr, ds, 0, nullptr, nullptr));
}
API cl_int CL_API_CALL clCommandCopyBufferToImageKHR(COMMAND, cl_mem s, cl_mem d, size_t off, const size_t *o, const size_t *r, SYNC) {
  return RECORD(clEnqueueCopyBufferToImage(cq, s, d, off, o, r, 0, nullptr, nullptr));
}
API cl_int CL_API_CALL clCommandCopyImageKHR(COMMAND, cl_mem s, cl_mem d, const size_t *so, const size_t *dof, const size_t *r, SYNC) {
  return RECORD(clEnqueueCopyImage(cq, s, d, so, dof, r, 0, nullptr, nullptr));
}
API cl_int CL_API_CALL clCommandCopyImageToBufferKHR(COMMAND, cl_mem s, cl_mem d, const size_t *o, const size_t *r, size_t off, SYNC) {
  return RECORD(clEnqueueCopyImageToBuffer(cq, s, d, o, r, off, 0, nullptr, nullptr));
}
API cl_int CL_API_CALL clCommandFillBufferKHR(COMMAND, cl_mem m, const void *p, size_t ps, size_t off, size_t size, SYNC) {
  return RECORD(clEnqueueFillBuffer(cq, m, p, ps, off, size, 0, nullptr, nullptr));
}
API cl_int CL_API_CALL clCommandFillImageKHR(COMMAND, cl_mem m, const void *color, const size_t *o, const size_t *r, SYNC) {
  return RECORD(clEnqueueFillImage(cq, m, color, o, r, 0, nullptr, nullptr));
}
API cl_int CL_API_CALL clCommandSVMMemcpyKHR(COMMAND, void *d, const void *s, size_t size, SYNC) {
  return RECORD([&]() -> cl_int {
    // Ordinary memory would be for devices with system SVM.
    if (d && s && offersSvm(cq->device) && !(cq->context->findSvm(d) && cq->context->findSvm(s))) return CL_INVALID_VALUE;
    return clEnqueueSVMMemcpy(cq, CL_FALSE, d, s, size, 0, nullptr, nullptr);
  }());
}
API cl_int CL_API_CALL clCommandSVMMemFillKHR(COMMAND, void *p, const void *pattern, size_t ps, size_t size, SYNC) {
  return RECORD(clEnqueueSVMMemFill(cq, p, pattern, ps, size, 0, nullptr, nullptr));
}
API cl_int CL_API_CALL clCommandNDRangeKernelKHR(COMMAND, cl_kernel k, cl_uint dims, const size_t *off, const size_t *global, const size_t *local, SYNC) {
  return RECORD(enqueueKernel(cq, k, dims, off, global, local, 0, nullptr, nullptr, CL_COMMAND_NDRANGE_KERNEL));
}
