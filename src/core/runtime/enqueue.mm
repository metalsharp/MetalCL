// Enqueuing from kernels: on-device queues, and what kernels enqueue to them.
//
// Metal's GPU cannot start work of its own, so the host does it. enqueue_kernel and
// enqueue_marker write records to a device queue's buffer (kernellib/enqueue.cl). After a
// kernel that can enqueue has run, the runtime reads the records of all the context's device
// queues and runs them in turn, each when the events it waits for have completed, then what
// they enqueued, and so on. The kernel's own event completes after all of that, which is
// what OpenCL asks: a parent is complete when its children are. Children run after the
// parent has, which every enqueue flag allows.
#include "objects.h"
#include <dispatch/dispatch.h>

namespace mcl {

namespace {


EventTable *eventTable(cl_context c) { return c->device_events ? (EventTable *)c->device_events.contents : nullptr; }
DeviceEvent *events(cl_context c) { return (DeviceEvent *)(eventTable(c) + 1); }

// What one kernel's records lead to, until all of it has run.
struct Children : std::enable_shared_from_this<Children> {
  Event parent;
  Ref<_cl_command_queue> queue; // the parent's, whose Metal queue runs the children
  std::shared_ptr<Executable> exe;
  std::vector<std::vector<uint8_t>> pending; // records not run yet
  cl_int failed = CL_SUCCESS;

  cl_context context() const { return queue->context.get(); }

  // The CPU's address for a GPU address that a kernel gave, in any of the context's memory.
  void *hostAddress(uint64_t gpu, size_t size) {
    cl_context c = context();
    std::lock_guard l(c->residency_lock);
    for (auto &[a, young] : c->resident) {
      if (![(id)a conformsToProtocol:@protocol(MTLBuffer)]) continue;
      id<MTLBuffer> b = (id<MTLBuffer>)a;
      if (gpu >= b.gpuAddress && gpu + size <= b.gpuAddress + b.length && b.storageMode == MTLStorageModeShared)
        return (uint8_t *)b.contents + (gpu - b.gpuAddress);
    }
    return nullptr;
  }
  static const EnqueueRecord &head(const std::vector<uint8_t> &r) { return *(const EnqueueRecord *)r.data(); }
  static const uint32_t *locals(const std::vector<uint8_t> &r) { return (const uint32_t *)(r.data() + sizeof(EnqueueRecord)); }
  static const uint64_t *waits(const std::vector<uint8_t> &r) {
    return (const uint64_t *)(r.data() + ((sizeof(EnqueueRecord) + 4 * head(r).locals + 7) & ~size_t(7)));
  }
  static const uint8_t *literal(const std::vector<uint8_t> &r) {
    size_t at = ((sizeof(EnqueueRecord) + 4 * head(r).locals + 7) & ~size_t(7)) + 8 * head(r).waits;
    return r.data() + ((at + 15) & ~size_t(15));
  }

  // Takes the records that the device queues hold, and empties them.
  void collect() {
    std::vector<id<MTLBuffer>> buffers;
    {
      std::lock_guard l(context()->device_lock);
      for (cl_command_queue d : context()->device_queues) buffers.push_back(d->records);
    }
    for (id<MTLBuffer> b : buffers) {
      auto *h = (DeviceQueue *)b.contents;
      uint8_t *data = (uint8_t *)(h + 1);
      size_t end = std::min(h->used, h->capacity);
      for (size_t at = 0; at + sizeof(EnqueueRecord) <= end;) {
        auto *r = (const EnqueueRecord *)(data + at);
        if (!r->size || at + r->size > end) break; // a record that did not fit is all zeros
        pending.emplace_back(data + at, data + at + r->size);
        at += r->size;
      }
      memset(data, 0, end);
      h->used = 0;
    }
  }

  void setEvent(uint64_t e, int32_t status, uint64_t start, uint64_t end) {
    EventTable *t = eventTable(context());
    if (!t || e >= t->max) return;
    DeviceEvent &d = events(context())[e];
    uint64_t time = std::max<uint64_t>(end > start ? end - start : 0, 1);
    __atomic_store_n(&d.time, time, __ATOMIC_SEQ_CST);
    __atomic_store_n(&d.status, status, __ATOMIC_SEQ_CST);
    // CLK_PROFILING_COMMAND_EXEC_TIME: its own time, and with what it enqueued, which here
    // is the same: children are not counted.
    if (uint64_t at = __atomic_load_n(&d.profiling, __ATOMIC_SEQ_CST); at && status == CL_COMPLETE)
      if (auto *out = (uint64_t *)hostAddress(at, 16)) out[0] = out[1] = time;
  }
  // Whether everything that `r` waits for is done: 1, or still to do: 0, or failed: -1.
  int ready(const std::vector<uint8_t> &r) {
    EventTable *t = eventTable(context());
    int state = 1;
    for (uint32_t i = 0; i < head(r).waits; i++) {
      uint64_t e = waits(r)[i];
      if (!t || e >= t->max) return -1;
      int32_t s = __atomic_load_n(&events(context())[e].status, __ATOMIC_ACQUIRE);
      if (s > CL_COMPLETE) state = 0;
      else if (s < 0 && state) state = -1;
    }
    return state;
  }

  void step() {
    @autoreleasepool {
      collect();
      logf("device queue: %zu to run", pending.size());
      // Markers, and records whose events failed, are done at once.
      std::vector<std::vector<uint8_t>> run;
      for (bool more = true; more;) {
        more = false;
        for (size_t i = 0; i < pending.size();) {
          int s = ready(pending[i]);
          bool marker = head(pending[i]).kernel == kMarker;
          if (s == 0 || (s == 1 && !marker)) { i++; continue; }
          setEvent(head(pending[i]).event, s < 0 ? CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST : CL_COMPLETE, 0, 0);
          pending.erase(pending.begin() + i);
          more = true;
        }
      }
      for (size_t i = 0; i < pending.size();) {
        if (ready(pending[i]) != 1) { i++; continue; }
        run.push_back(std::move(pending[i]));
        pending.erase(pending.begin() + i);
      }
      if (run.empty()) {
        // What is left waits for events that nothing will complete.
        for (auto &r : pending) setEvent(head(r).event, CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST, 0, 0);
        return done(pending.empty() ? failed : CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST);
      }
      launch(std::move(run));
    }
  }

  void launch(std::vector<std::vector<uint8_t>> run) {
    cl_context c = context();
    cl_device_id dev = queue->device;
    // The literals, in one buffer.
    size_t bytes = 16;
    for (auto &r : run) bytes += (head(r).literal_size + 15) & ~size_t(15);
    id<MTLBuffer> lits = c->staging(bytes);
    if (!lits) return fail(run, CL_OUT_OF_RESOURCES);
    uint64_t dq = 0;
    {
      std::lock_guard l(c->device_lock);
      if (c->default_device_queue) dq = c->default_device_queue->records.gpuAddress;
    }
    id<MTLCommandBuffer> cb = [queue->mtl commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    std::vector<id<MTLBuffer>> prints;
    std::vector<std::vector<uint8_t>> ran;
    size_t at = 0;
    for (auto &r : run) {
      const EnqueueRecord &h = head(r);
      const KernelInfo *info = nullptr;
      if (h.kernel < exe->program.block_kernels.size())
        for (auto &k : exe->program.kernels)
          if (k.name == exe->program.block_kernels[h.kernel]) info = &k;
      std::string why;
      id<MTLComputePipelineState> pso = info ? kernelPipeline(*exe, *info, why) : nil;
      if (!pso) {
        logf("block kernel %u: %s", h.kernel, why.c_str());
        setEvent(h.event, CL_INVALID_OPERATION, 0, 0);
        failed = CL_OUT_OF_RESOURCES;
        continue;
      }
      size_t g[3], l[3], total = 1, max = pso.maxTotalThreadsPerThreadgroup;
      bool chosen = h.local[0] || h.local[1] || h.local[2];
      for (int i = 0; i < 3; i++) g[i] = h.global[i], l[i] = chosen ? std::max<uint64_t>(h.local[i], 1) : 1;
      if (!chosen) { // as many as fit, along the first dimension first
        size_t left = max;
        for (int i = 0; i < 3; i++) l[i] = std::min(g[i], left), left /= l[i];
      }
      for (int i = 0; i < 3; i++) total *= l[i];
      // __local memory: the kernel's own, then each argument's block.
      size_t tg = info->local_size;
      std::vector<uint32_t> offsets;
      uint32_t nl = 0;
      for (auto &a : info->args)
        if (a.kind == ArgKind::Local) {
          tg = (tg + a.align - 1) / a.align * a.align;
          offsets.push_back(tg);
          tg += nl < h.locals ? locals(r)[nl] : 0;
          nl++;
        }
      if (total > max || nl != h.locals || tg > dev->local_mem) {
        setEvent(h.event, CL_INVALID_OPERATION, 0, 0);
        failed = CL_OUT_OF_RESOURCES;
        continue;
      }
      std::vector<uint8_t> root(std::max<size_t>(info->root_size, sizeof(Root)));
      auto *rt = (Root *)root.data();
      for (int i = 0; i < 3; i++) {
        rt->global_offset[i] = h.offset[i], rt->global_size[i] = g[i];
        rt->enqueued_local_size[i] = l[i], rt->num_groups[i] = (g[i] + l[i] - 1) / l[i];
      }
      rt->work_dim = h.dims;
      rt->samplers = dev->samplers.gpuAddress;
      if (exe->globals) rt->globals = exe->globals.gpuAddress;
      rt->device_queue = dq;
      if (info->uses_printf) {
        id<MTLBuffer> pb = c->staging((1 << 20) + sizeof(PrintfHeader));
        if (pb) {
          *(PrintfHeader *)pb.contents = {0, (1 << 20) / 4};
          rt->printf_buffer = pb.gpuAddress;
          prints.push_back(pb);
        }
      }
      memcpy((uint8_t *)lits.contents + at, literal(r), h.literal_size);
      uint64_t lit = lits.gpuAddress + at;
      at += (h.literal_size + 15) & ~size_t(15);
      nl = 0;
      bool first = true;
      for (auto &a : info->args) {
        if (a.kind == ArgKind::Local) memcpy(&root[a.offset], &offsets[nl++], 4);
        else if (first && a.kind == ArgKind::Global) memcpy(&root[a.offset], &lit, 8), first = false;
      }
      [enc setComputePipelineState:pso];
      [enc setBytes:root.data() length:root.size() atIndex:0];
      if (tg) [enc setThreadgroupMemoryLength:(tg + 15) & ~size_t(15) atIndex:0];
      [enc dispatchThreads:MTLSizeMake(g[0], g[1], g[2]) threadsPerThreadgroup:MTLSizeMake(l[0], l[1], l[2])];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
      ran.push_back(std::move(r));
    }
    [enc endEncoding];
    auto reach = c->residency();
    reach.attach(cb);
    auto self = shared_from_this();
    auto exe_ = exe;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
      uint64_t start = done.GPUStartTime * 1e9, end = done.GPUEndTime * 1e9;
      (void)reach;
      bool ok = done.status == MTLCommandBufferStatusCompleted;
      if (!ok) logf("children failed: %s", done.error.description.UTF8String);
      for (id<MTLBuffer> pb : prints) {
        auto *h = (const PrintfHeader *)pb.contents;
        printResults(exe_->program, (const uint32_t *)(h + 1), std::min(h->cursor, h->capacity));
        c->recycle(pb);
      }
      c->recycle(lits);
      if (!ok) self->failed = CL_OUT_OF_RESOURCES;
      for (auto &r : self->launched) self->setEvent(head(r).event, ok ? CL_COMPLETE : CL_OUT_OF_RESOURCES, start, end);
      self->launched.clear();
      dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ self->step(); });
    }];
    launched = std::move(ran);
    [cb commit];
  }
  std::vector<std::vector<uint8_t>> launched;

  void fail(std::vector<std::vector<uint8_t>> &run, cl_int e) {
    for (auto &r : run) setEvent(head(r).event, e, 0, 0);
    failed = e;
    step();
  }

  void done(cl_int status) {
    // With no kernel's children left to run, no device event is in use.
    if (--context()->device_running == 0)
      if (EventTable *t = eventTable(context())) __atomic_store_n(&t->count, 0, __ATOMIC_RELEASE);
    complete(parent.get(), status == CL_SUCCESS ? CL_COMPLETE : status);
  }
};

} // namespace

cl_int makeDeviceQueue(cl_command_queue q, cl_uint size) {
  cl_context c = q->context.get();
  cl_device_id d = q->device;
  std::lock_guard l(c->device_lock);
  if (!c->device_events) {
    size_t bytes = sizeof(EventTable) + kMaxDeviceEvents * sizeof(DeviceEvent);
    c->device_events = [d->mtl newBufferWithLength:bytes options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!c->device_events) return CL_OUT_OF_RESOURCES;
    c->track(c->device_events);
    *eventTable(c) = {0, kMaxDeviceEvents, {}};
  }
  q->queue_size = size ? size : kDeviceQueuePreferred;
  q->records = [d->mtl newBufferWithLength:sizeof(DeviceQueue) + q->queue_size
                                   options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
  if (!q->records) return CL_OUT_OF_RESOURCES;
  c->track(q->records);
  auto *h = (DeviceQueue *)q->records.contents;
  *h = {0, q->queue_size, c->device_events.gpuAddress, {}};
  c->device_queues.push_back(q);
  if (q->props & CL_QUEUE_ON_DEVICE_DEFAULT) c->default_device_queue = q;
  return CL_SUCCESS;
}

void dropDeviceQueue(cl_command_queue q) {
  cl_context c = q->context.get();
  std::lock_guard l(c->device_lock);
  std::erase(c->device_queues, q);
  if (c->default_device_queue == q) c->default_device_queue = nullptr;
  if (q->records) c->untrack(q->records);
}

uint64_t defaultDeviceQueue(cl_context c) {
  std::lock_guard l(c->device_lock);
  return c->default_device_queue ? c->default_device_queue->records.gpuAddress : 0;
}

// Called by the kernel's finish(), under g_lock, when the GPU has run it.
void startChildren(cl_event e, cl_command_queue q, const std::shared_ptr<Executable> &exe) {
  cl_context c = q->context.get();
  bool any = false;
  {
    std::lock_guard l(c->device_lock);
    for (cl_command_queue d : c->device_queues) any |= ((DeviceQueue *)d->records.contents)->used != 0;
  }
  if (!any) return;
  e->deferred = true;
  c->device_running++;
  auto ch = std::make_shared<Children>();
  ch->parent = Event(e);
  ch->queue = Ref<_cl_command_queue>(q);
  ch->exe = exe;
  dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ ch->step(); });
}

} // namespace mcl
