// Command queues and events.
//
// Commands are encoded in order into one open Metal command buffer per queue, which is
// committed by a flush, a wait, or when it is large enough. A fence chains the encoders,
// since nothing is hazard-tracked (the GPU reaches memory through pointers). Queues wait for
// each other through shared events. Signalling one from the GPU makes every wait for a batch
// up to 90 us longer, so batches do it only once a queue has waited for another. A command that depends on something only the host can
// finish - a user event, or a pending read into the memory it writes from - stays on the
// host until then.
#include "objects.h"
#include <cstdarg>
#include <cstdlib>
#include <time.h>

namespace mcl {

std::mutex g_lock;
std::condition_variable g_changed;
static std::set<cl_command_queue> g_blocked; // queues with waiting commands
static std::vector<cl_event> g_host_writers;  // pending commands with a host_dst

constexpr int kBatchCommands = 64;
constexpr size_t kMaxInFlight = 256;
constexpr size_t kReleased = 64 << 20; // memory released by the program that is worth a commit
static thread_local bool t_in_handler = false;
static thread_local Event *t_record = nullptr;

bool logging() {
  static bool on = getenv("METALCL_LOG") != nullptr;
  return on;
}
void logf(const char *fmt, ...) {
  if (!logging()) return;
  va_list ap;
  va_start(ap, fmt);
  flockfile(stderr);
  fputs("MetalCL: ", stderr);
  vfprintf(stderr, fmt, ap);
  fputc('\n', stderr);
  funlockfile(stderr);
  va_end(ap);
}
uint64_t now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

// --- Encoding --------------------------------------------------------------------------

static Batch &openBatch(Queue &q) {
  if (!q.open) {
    q.open = std::make_shared<Batch>();
    q.open->cb = [q.mtl commandBufferWithUnretainedReferences];
  }
  return *q.open;
}
id<MTLComputeCommandEncoder> Queue::computeEncoder() {
  if (!compute) {
    endEncoding();
    compute = [openBatch(*this).cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    [compute waitForFence:fence];
  } else {
    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
  }
  return compute;
}
id<MTLBlitCommandEncoder> Queue::blitEncoder() {
  if (blit) endEncoding(); // copies in one encoder are not ordered
  endEncoding();
  blit = [openBatch(*this).cb blitCommandEncoder];
  [blit waitForFence:fence];
  return blit;
}
void Queue::endEncoding() {
  if (compute) [compute updateFence:fence], [compute endEncoding];
  if (blit) [blit updateFence:fence], [blit endEncoding];
  compute = nil, blit = nil;
}

// --- State changes, all with g_lock held -----------------------------------------------

using Calls = std::vector<std::function<void()>>; // callbacks, to run without the lock

static void setStatus(cl_event e, cl_int s, Calls &calls) {
  if (e->done()) return;
  e->status = s;
  for (size_t i = 0; i < e->callbacks.size();) {
    auto cb = e->callbacks[i];
    if (s > cb.state) { i++; continue; }
    e->callbacks.erase(e->callbacks.begin() + i);
    Event keep(e);
    calls.push_back([=] { cb.fn(keep.get(), s < 0 ? s : cb.state, cb.data); });
  }
  if (s <= CL_COMPLETE) {
    g_changed.notify_all();
    // Let go of what the command needed.
    e->encode = nullptr, e->finish = nullptr, e->direct = nullptr;
    if (e->host_dst) std::erase(g_host_writers, e);
    if (e->enqueues && e->context->enqueuer == e) e->context->enqueuer = nullptr;
    e->deps.clear(), e->host_deps.clear(), e->mems.clear(), e->keep.clear();
    e->batch = nullptr;
    if (cl_command_queue q = e->queue.get()) { // or the two would keep each other alive
      if (q->barrier.get() == e) q->barrier = {};
      if (q->holding.get() == e) q->holding = {};
    }
  }
}

static void finishBatches(cl_command_queue q, Calls &calls);

static void commit(cl_command_queue q) {
  if (!q->open) return;
  q->endEncoding();
  auto b = std::move(q->open);
  q->open = nullptr;
  q->encoded = 0;
  b->value = ++q->value;
  b->committed = true;
  if ((b->released = q->context->released.exchange(0))) {
    q->context->releasing += b->released;
    q->context->reclaim.push_back({q, b});
  }
  if ((b->signals = q->context->crosses)) [b->cb encodeSignalEvent:q->timeline value:b->value];
  b->residency = q->context->residency();
  b->residency.attach(b->cb);
  q->in_flight.push_back(b);
  Ref<_cl_command_queue> keep(q);
  [b->cb addCompletedHandler:^(id<MTLCommandBuffer>) {
    t_in_handler = true;
    Calls calls;
    {
      std::lock_guard l(g_lock);
      finishBatches(keep.get(), calls);
    }
    for (auto &c : calls) c();
    t_in_handler = false;
  }];
  Calls calls;
  uint64_t t = now();
  for (auto &c : b->commands) {
    if (!c->t_submit) c->t_submit = t;
    setStatus(c.get(), CL_SUBMITTED, calls);
  }
  [b->cb commit];
  if (!calls.empty())
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{ for (auto &c : calls) c(); });
}

void commitPart(Queue &mq, _cl_event &e) {
  auto *q = static_cast<cl_command_queue>(&mq);
  q->open->commands.pop_back(); // `e`, which completes with its last part
  q->open->part = Event(&e);
  e.t_submit = e.t_submit ?: now();
  commit(q);
  openBatch(mq).commands.push_back(Event(&e));
  e.batch = q->open;
}

// Whether `e` may be encoded on `q` now. Collects the timelines its queue must wait for.
static bool ready(cl_command_queue q, cl_event e, std::vector<std::pair<id<MTLSharedEvent>, uint64_t>> &waits, cl_int &error) {
  for (auto &d : e->host_deps) {
    if (!d->done()) return false;
    if (d->status < 0) error = CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST;
  }
  for (auto &d : e->deps) {
    if (d->done()) {
      if (d->status < 0) error = CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST;
      continue;
    }
    if (!d->encoded) return false;
    // What finish() does happens on the host, after the GPU's signal.
    if (d->finish && d->hold) return false;
    if (d->queue.get() == q) continue;
    q->context->crosses = true;
    if (!d->batch->committed) commit(d->queue.get());
    waits.push_back({d->batch->signals ? d->queue->timeline : d->queue->host_timeline, d->batch->value});
  }
  // What kernels enqueue is collected when they have run, from device queues that all of them
  // share. With two at once, one would take the other's, or half of it.
  if (e->enqueues && e->context->enqueuer) return false;
  return true;
}

static bool pump(cl_command_queue q, Calls &calls) {
  bool progress = false;
  for (size_t i = 0; i < q->waiting.size();) {
    if (q->holding && !q->holding->done()) break;
    q->holding = {};
    Event e = q->waiting[i];
    std::vector<std::pair<id<MTLSharedEvent>, uint64_t>> waits;
    cl_int error = 0;
    if (!ready(q, e.get(), waits, error)) {
      if (q->inOrder()) break;
      i++;
      continue;
    }
    q->waiting.erase(q->waiting.begin() + i);
    progress = true;
    e->encoded = true;
    if (error) {
      e->t_submit = e->t_start = e->t_end = now();
      setStatus(e.get(), error, calls);
      continue;
    }
    // With nothing ahead of it, host work can be done on the spot.
    if ((!e->encode || e->direct) && waits.empty() && q->in_flight.empty() && !q->open) {
      e->t_submit = e->t_start = now();
      if (e->direct) e->direct();
      else if (e->finish) e->finish();
      e->t_end = now();
      setStatus(e.get(), CL_COMPLETE, calls);
      continue;
    }
    if (q->profiling()) commit(q);
    if (e->enqueues) q->context->enqueuer = e.get();
    Batch &b = openBatch(*q);
    for (auto &[ev, v] : waits) {
      q->endEncoding();
      [b.cb encodeWaitForEvent:ev value:v];
    }
    b.commands.push_back(e);
    e->batch = q->open;
    cl_int err = e->encode ? e->encode(*q, *e.get()) : CL_SUCCESS;
    if (err) {
      b.commands.pop_back();
      setStatus(e.get(), err, calls);
      continue;
    }
    if (e->hold) q->holding = e, commit(q);
    else if (e->publish || q->profiling() || ++q->encoded >= kBatchCommands || q->context->released >= kReleased) commit(q);
  }
  if (q->waiting.empty()) g_blocked.erase(q);
  else g_blocked.insert(q);
  return progress;
}

static void pumpAll(Calls &calls) {
  for (bool more = true; more;) {
    more = false;
    for (cl_command_queue q : std::vector<cl_command_queue>(g_blocked.begin(), g_blocked.end())) more |= pump(q, calls);
  }
}

// Completes whatever the GPU has finished, in order. Never waits: Metal's completion
// handlers need the lock.
static void finishBatches(cl_command_queue q, Calls &calls) {
  while (!q->in_flight.empty() && q->in_flight.front()->cb.status >= MTLCommandBufferStatusCompleted) {
    auto f = q->in_flight.front();
    q->in_flight.pop_front();
    f->completed = true;
    if (!f->signals) q->host_timeline.signaledValue = f->value;
    cl_int status = CL_COMPLETE;
    if (f->cb.status == MTLCommandBufferStatusError) {
      logf("command buffer failed: %s", f->cb.error.description.UTF8String);
      // A kernel that was stopped may have held locks, which the next would wait for.
      memset((uint8_t *)q->device->samplers.contents + kLocksAt, 0, kLocks * sizeof(uint32_t));
      status = f->cb.error.code == MTLCommandBufferErrorOutOfMemory ? CL_MEM_OBJECT_ALLOCATION_FAILURE : CL_OUT_OF_RESOURCES;
      if (q->context->notify) {
        std::string msg = f->cb.error.localizedDescription.UTF8String ?: "command buffer failed";
        Ref<_cl_context> c(q->context);
        calls.push_back([=] { c->notify(msg.c_str(), nullptr, 0, c->notify_data); });
      }
    }
    uint64_t start = f->cb.GPUStartTime * 1e9, end = f->cb.GPUEndTime * 1e9;
    if (auto &p = f->part) {
      if (!p->t_start) p->t_start = std::max(start ? start : now(), p->t_submit);
      if (status < 0) p->failed = status;
      f->part = {};
    }
    for (auto &c : f->commands) {
      if (!c->t_start) c->t_start = std::max(start ? start : now(), c->t_submit);
      c->t_end = std::max(end, c->t_start);
      if (c->finish && status == CL_COMPLETE) c->finish();
      if (c->deferred) continue; // completed by what finish() started (enqueue.mm)
      setStatus(c.get(), status == CL_COMPLETE && c->failed ? c->failed : status, calls);
    }
    f->commands.clear();
    if (f->released) {
      q->context->releasing -= f->released;
      std::erase_if(q->context->reclaim, [&](auto &r) { return r.second == f; });
    }
  }
  if (q->in_flight.empty()) q->context->trimResidency();
  pumpAll(calls);
}

// The same, after waiting for one batch. Called without the lock.
static void waitBatch(cl_command_queue q, const std::shared_ptr<Batch> &b) {
  [b->cb waitUntilCompleted];
  Calls calls;
  {
    std::unique_lock l(g_lock);
    finishBatches(q, calls);
    // An earlier batch can be a moment behind in reporting its status.
    while (!b->completed) {
      g_changed.wait_for(l, std::chrono::microseconds(200));
      finishBatches(q, calls);
    }
  }
  for (auto &c : calls) c();
}

// A program that allocates, uses and releases in a loop would otherwise get far ahead of the
// GPU, with all of that memory waiting.
void reclaim(cl_context c) {
  if (t_in_handler) return; // what it would wait for needs this thread
  const size_t limit = std::max<size_t>(256 << 20, c->devices[0]->global_mem / 16);
  for (;;) {
    Ref<_cl_command_queue> q;
    std::shared_ptr<Batch> b;
    {
      std::lock_guard l(g_lock);
      if (c->releasing <= limit) return;
      q = Ref<_cl_command_queue>(c->reclaim.front().first), b = c->reclaim.front().second;
    }
    waitBatch(q.get(), b);
  }
}

static void run(Calls &calls) {
  for (auto &c : calls) c();
  calls.clear();
}

// --- Interface -------------------------------------------------------------------------

cl_int checkWaitList(cl_context ctx, cl_uint n, const cl_event *list) {
  if ((n == 0) != (list == nullptr)) return CL_INVALID_EVENT_WAIT_LIST;
  for (cl_uint i = 0; i < n; i++) {
    if (!valid(list[i])) return CL_INVALID_EVENT_WAIT_LIST;
    if (list[i]->context.get() != ctx) return CL_INVALID_CONTEXT;
  }
  return CL_SUCCESS;
}

Event newCommand(cl_command_queue q, cl_command_type type) {
  auto e = Event::adopt(new _cl_event);
  e->context = q->context;
  e->queue = Ref<_cl_command_queue>(q);
  e->type = type;
  e->api_refs = 0;
  return e;
}

Recording::Recording(Event *to) { t_record = to; }
Recording::~Recording() { t_record = nullptr; }

cl_int submit(const Event &e, cl_uint n, const cl_event *list, cl_event *out, Block block) {
  if (t_record) return *t_record = e, CL_SUCCESS;
  cl_command_queue q = e->queue.get();
  Calls calls;
  for (;;) { // bound what is in flight, without the lock: completion needs it
    std::shared_ptr<Batch> oldest;
    {
      std::lock_guard l(g_lock);
      if (q->in_flight.size() >= kMaxInFlight) oldest = q->in_flight.front();
    }
    if (!oldest) break;
    waitBatch(q, oldest);
  }
  {
    std::lock_guard l(g_lock);
    e->t_queued = now();
    for (cl_uint i = 0; i < n; i++)
      (list[i]->type == CL_COMMAND_USER ? e->host_deps : e->deps).push_back(Event(list[i]));
    if (!q->inOrder()) {
      bool everything = n == 0 && (e->type == CL_COMMAND_BARRIER || e->type == CL_COMMAND_MARKER);
      if (everything)
        for (auto &w : q->waiting) e->deps.push_back(w);
      if (q->barrier && !q->barrier->done()) e->deps.push_back(q->barrier);
      if (e->type == CL_COMMAND_BARRIER) q->barrier = e;
    }
    if (out) {
      ref(e.get());
      e->api_refs = 1;
      *out = e.get();
    }
    // Memory that a pending read will fill has to be filled before it is used.
    if (auto *p = (const uint8_t *)(e->host_src ? e->host_src : e->host_dst))
      for (cl_event w : g_host_writers) {
        auto *r = (const uint8_t *)w->host_dst;
        if (r < p + e->host_size && p < r + w->host_size) e->host_deps.push_back(Event(w));
      }
    if (e->host_dst) g_host_writers.push_back(e.get());
    q->waiting.push_back(e);
    pump(q, calls);
    if (!g_blocked.empty()) pumpAll(calls);
    // Host dependencies make progress only if what they wait for is on its way.
    for (auto &d : e->host_deps)
      if (d->batch && !d->batch->committed) commit(d->queue.get());
    if (block == Block::Taken && e->encoded) block = Block::No;
    if (block != Block::No) commit(q);
  }
  run(calls);
  return block == Block::No ? CL_SUCCESS : wait(e);
}

void flush(cl_command_queue q) {
  Calls calls;
  {
    std::lock_guard l(g_lock);
    pump(q, calls);
    commit(q);
  }
  run(calls);
}

cl_int wait(const Event &e) {
  std::unique_lock l(g_lock);
  while (!e->done()) {
    auto b = e->batch;
    if (b && !b->completed) {
      cl_command_queue q = e->queue.get();
      if (!b->committed) commit(q);
      l.unlock();
      waitBatch(q, b);
      l.lock();
    } else {
      g_changed.wait(l);
    }
  }
  return e->status < 0 ? CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST : CL_SUCCESS;
}

void finishQueue(cl_command_queue q) {
  flush(q);
  for (;;) {
    Event last;
    std::shared_ptr<Batch> b;
    {
      std::lock_guard l(g_lock);
      if (!q->waiting.empty()) last = q->waiting.back();
      else if (q->holding && !q->holding->done()) last = q->holding; // a kernel's children still running
      else if (q->open) commit(q);
      if (!last && q->in_flight.empty()) return;
      if (!last) b = q->in_flight.back();
    }
    if (last) { wait(last); continue; }
    waitBatch(q, b);
  }
}

void complete(cl_event e, cl_int status) {
  Calls calls;
  {
    std::lock_guard l(g_lock);
    e->t_end = now();
    setStatus(e, status, calls);
    pumpAll(calls);
  }
  run(calls);
}

bool idle(cl_command_queue q) {
  std::lock_guard l(g_lock);
  return q->waiting.empty() && !q->open && q->in_flight.empty() && !(q->holding && !q->holding->done());
}

} // namespace mcl

using namespace mcl;

// --- Queues ----------------------------------------------------------------------------

_cl_command_queue::~_cl_command_queue() {
  // Commands hold references, so nothing is pending. An open batch can only be empty.
  endEncoding();
  if (onDevice()) dropDeviceQueue(this);
}

static cl_command_queue makeQueue(cl_context ctx, cl_device_id dev, cl_command_queue_properties props, cl_uint size,
                                  std::vector<cl_queue_properties> list, cl_int *err) {
  auto fail = [&](cl_int e) { if (err) *err = e; return nullptr; };
  if (!valid(ctx)) return fail(CL_INVALID_CONTEXT);
  if (!valid(dev) || std::find(ctx->devices.begin(), ctx->devices.end(), dev) == ctx->devices.end()) return fail(CL_INVALID_DEVICE);
  const cl_command_queue_properties known = CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE | CL_QUEUE_PROFILING_ENABLE | CL_QUEUE_ON_DEVICE | CL_QUEUE_ON_DEVICE_DEFAULT;
  if (props & ~known) return fail(CL_INVALID_VALUE);
  if ((props & CL_QUEUE_ON_DEVICE_DEFAULT && !(props & CL_QUEUE_ON_DEVICE)) ||
      (props & CL_QUEUE_ON_DEVICE && !(props & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE)))
    return fail(CL_INVALID_VALUE);
  if (props & CL_QUEUE_ON_DEVICE && size > kDeviceQueueMax) return fail(CL_INVALID_QUEUE_PROPERTIES);
  auto *q = new _cl_command_queue;
  q->context = Ref<_cl_context>(ctx);
  q->device = dev;
  q->props = props;
  q->queue_size = size;
  q->properties = std::move(list);
  @autoreleasepool {
    q->mtl = [dev->mtl newCommandQueueWithMaxCommandBufferCount:kMaxInFlight + 64];
    q->timeline = [dev->mtl newSharedEvent];
    q->host_timeline = [dev->mtl newSharedEvent];
    q->fence = [dev->mtl newFence];
  }
  if (!q->mtl) return unref(q), fail(CL_OUT_OF_RESOURCES);
  if (q->onDevice())
    if (cl_int e = makeDeviceQueue(q, size)) {
      q->props &= ~CL_QUEUE_ON_DEVICE; // was never one
      return unref(q), fail(e);
    }
  if (err) *err = CL_SUCCESS;
  return q;
}

API cl_command_queue CL_API_CALL clCreateCommandQueue(cl_context c, cl_device_id d, cl_command_queue_properties p, cl_int *err) {
  return makeQueue(c, d, p, 0, {}, err);
}
API cl_command_queue CL_API_CALL clCreateCommandQueueWithProperties(cl_context c, cl_device_id d, const cl_queue_properties *p, cl_int *err) {
  cl_command_queue_properties props = 0;
  cl_uint size = 0;
  std::vector<cl_queue_properties> list;
  std::set<cl_queue_properties> seen;
  for (const cl_queue_properties *i = p; i; i += 2) {
    list.push_back(*i);
    if (!*i) break;
    list.push_back(i[1]);
    bool ok = seen.insert(*i).second;
    if (*i == CL_QUEUE_PROPERTIES) props = i[1];
    else if (*i == CL_QUEUE_SIZE) size = i[1];
    else ok = false;
    if (!ok) { if (err) *err = CL_INVALID_VALUE; return nullptr; }
  }
  if (size && !(props & CL_QUEUE_ON_DEVICE)) { if (err) *err = CL_INVALID_VALUE; return nullptr; }
  return makeQueue(c, d, props, size, std::move(list), err);
}
API cl_int CL_API_CALL clRetainCommandQueue(cl_command_queue q) { return retainApi(q, CL_INVALID_COMMAND_QUEUE); }
API cl_int CL_API_CALL clReleaseCommandQueue(cl_command_queue q) {
  if (!valid(q)) return CL_INVALID_COMMAND_QUEUE;
  flush(q);
  return releaseApi(q, CL_INVALID_COMMAND_QUEUE);
}
API cl_int CL_API_CALL clGetCommandQueueInfo(cl_command_queue q, cl_command_queue_info p, size_t size, void *value, size_t *ret) {
  if (!valid(q)) return CL_INVALID_COMMAND_QUEUE;
  Info i{size, value, ret};
  switch (p) {
  case CL_QUEUE_CONTEXT: return i.put<cl_context>(q->context.get());
  case CL_QUEUE_DEVICE: return i.put(q->device);
  case CL_QUEUE_REFERENCE_COUNT: return i.put<cl_uint>(q->api_refs);
  case CL_QUEUE_PROPERTIES: return i.put(q->props);
  case CL_QUEUE_PROPERTIES_ARRAY: return i.list(q->properties);
  case CL_QUEUE_SIZE: return q->onDevice() ? i.put<cl_uint>(q->queue_size) : CL_INVALID_COMMAND_QUEUE;
  case CL_QUEUE_DEVICE_DEFAULT: {
    std::lock_guard l(q->context->device_lock);
    return i.put<cl_command_queue>(q->context->default_device_queue);
  }
  }
  return CL_INVALID_VALUE;
}
API cl_int CL_API_CALL clSetCommandQueueProperty(cl_command_queue q, cl_command_queue_properties p, cl_bool enable, cl_command_queue_properties *old) {
  if (!hostQueue(q)) return CL_INVALID_COMMAND_QUEUE;
  if (p & ~(cl_command_queue_properties)(CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE | CL_QUEUE_PROFILING_ENABLE)) return CL_INVALID_VALUE;
  finishQueue(q);
  if (old) *old = q->props;
  q->props = enable ? q->props | p : q->props & ~p;
  return CL_SUCCESS;
}
API cl_int CL_API_CALL clSetDefaultDeviceCommandQueue(cl_context c, cl_device_id d, cl_command_queue q) {
  if (!valid(c)) return CL_INVALID_CONTEXT;
  if (!valid(d) || std::find(c->devices.begin(), c->devices.end(), d) == c->devices.end()) return CL_INVALID_DEVICE;
  if (!valid(q) || !q->onDevice() || q->context.get() != c || q->device != d) return CL_INVALID_COMMAND_QUEUE;
  std::lock_guard l(c->device_lock);
  c->default_device_queue = q;
  return CL_SUCCESS;
}
API cl_int CL_API_CALL clFlush(cl_command_queue q) {
  if (!hostQueue(q)) return CL_INVALID_COMMAND_QUEUE;
  @autoreleasepool { flush(q); }
  return CL_SUCCESS;
}
API cl_int CL_API_CALL clFinish(cl_command_queue q) {
  if (!hostQueue(q)) return CL_INVALID_COMMAND_QUEUE;
  @autoreleasepool { finishQueue(q); }
  return CL_SUCCESS;
}

static cl_int sync(cl_command_queue q, cl_command_type t, cl_uint n, const cl_event *list, cl_event *ev) {
  if (!hostQueue(q)) return CL_INVALID_COMMAND_QUEUE;
  if (cl_int e = checkWaitList(q->context.get(), n, list)) return e;
  @autoreleasepool { return submit(newCommand(q, t), n, list, ev); }
}
API cl_int CL_API_CALL clEnqueueMarkerWithWaitList(cl_command_queue q, cl_uint n, const cl_event *l, cl_event *e) { return sync(q, CL_COMMAND_MARKER, n, l, e); }
API cl_int CL_API_CALL clEnqueueBarrierWithWaitList(cl_command_queue q, cl_uint n, const cl_event *l, cl_event *e) { return sync(q, CL_COMMAND_BARRIER, n, l, e); }
API cl_int CL_API_CALL clEnqueueMarker(cl_command_queue q, cl_event *e) { return valid(q) && !e ? CL_INVALID_VALUE : sync(q, CL_COMMAND_MARKER, 0, nullptr, e); }
API cl_int CL_API_CALL clEnqueueBarrier(cl_command_queue q) { return sync(q, CL_COMMAND_BARRIER, 0, nullptr, nullptr); }
API cl_int CL_API_CALL clEnqueueWaitForEvents(cl_command_queue q, cl_uint n, const cl_event *l) {
  if (!hostQueue(q)) return CL_INVALID_COMMAND_QUEUE;
  if (!n || !l) return CL_INVALID_VALUE;
  for (cl_uint i = 0; i < n; i++) if (!valid(l[i])) return CL_INVALID_EVENT;
  return sync(q, CL_COMMAND_BARRIER, n, l, nullptr);
}

// --- Events ----------------------------------------------------------------------------

API cl_event CL_API_CALL clCreateUserEvent(cl_context c, cl_int *err) {
  if (!valid(c)) { if (err) *err = CL_INVALID_CONTEXT; return nullptr; }
  auto *e = new _cl_event;
  e->context = Ref<_cl_context>(c);
  e->type = CL_COMMAND_USER;
  e->status = CL_SUBMITTED;
  if (err) *err = CL_SUCCESS;
  return e;
}
API cl_int CL_API_CALL clSetUserEventStatus(cl_event e, cl_int status) {
  if (!valid(e) || e->type != CL_COMMAND_USER) return CL_INVALID_EVENT;
  if (status > CL_COMPLETE) return CL_INVALID_VALUE;
  if (e->done()) return CL_INVALID_OPERATION;
  @autoreleasepool { Event keep(e); complete(e, status); }
  return CL_SUCCESS;
}
API cl_int CL_API_CALL clWaitForEvents(cl_uint n, const cl_event *list) {
  if (!n || !list) return CL_INVALID_VALUE;
  for (cl_uint i = 0; i < n; i++) if (!valid(list[i])) return CL_INVALID_EVENT;
  for (cl_uint i = 0; i < n; i++) if (list[i]->context.get() != list[0]->context.get()) return CL_INVALID_CONTEXT;
  cl_int r = CL_SUCCESS;
  @autoreleasepool {
    for (cl_uint i = 0; i < n; i++) if (list[i]->queue) flush(list[i]->queue.get());
    for (cl_uint i = 0; i < n; i++) if (cl_int e = wait(Event(list[i]))) r = e;
  }
  return r;
}
API cl_int CL_API_CALL clGetEventInfo(cl_event e, cl_event_info p, size_t size, void *value, size_t *ret) {
  if (!valid(e)) return CL_INVALID_EVENT;
  Info i{size, value, ret};
  switch (p) {
  case CL_EVENT_COMMAND_QUEUE: return i.put<cl_command_queue>(e->queue.get());
  case CL_EVENT_CONTEXT: return i.put<cl_context>(e->context.get());
  case CL_EVENT_COMMAND_TYPE: return i.put(e->type);
  case CL_EVENT_COMMAND_EXECUTION_STATUS: return i.put<cl_int>(e->status);
  case CL_EVENT_REFERENCE_COUNT: return i.put<cl_uint>(e->api_refs);
  }
  return CL_INVALID_VALUE;
}
API cl_int CL_API_CALL clGetEventProfilingInfo(cl_event e, cl_profiling_info p, size_t size, void *value, size_t *ret) {
  if (!valid(e)) return CL_INVALID_EVENT;
  if (e->type == CL_COMMAND_USER || !e->queue->profiling() || e->status != CL_COMPLETE) return CL_PROFILING_INFO_NOT_AVAILABLE;
  Info i{size, value, ret};
  switch (p) {
  case CL_PROFILING_COMMAND_QUEUED: return i.put<cl_ulong>(e->t_queued);
  case CL_PROFILING_COMMAND_SUBMIT: return i.put<cl_ulong>(e->t_submit);
  case CL_PROFILING_COMMAND_START: return i.put<cl_ulong>(e->t_start);
  case CL_PROFILING_COMMAND_END:
  case CL_PROFILING_COMMAND_COMPLETE: return i.put<cl_ulong>(e->t_end);
  }
  return CL_INVALID_VALUE;
}
API cl_int CL_API_CALL clRetainEvent(cl_event e) { return retainApi(e, CL_INVALID_EVENT); }
API cl_int CL_API_CALL clReleaseEvent(cl_event e) { return releaseApi(e, CL_INVALID_EVENT); }
API cl_int CL_API_CALL clSetEventCallback(cl_event e, cl_int state, void(CL_CALLBACK *fn)(cl_event, cl_int, void *), void *data) {
  if (!valid(e)) return CL_INVALID_EVENT;
  if (!fn || (state != CL_SUBMITTED && state != CL_RUNNING && state != CL_COMPLETE)) return CL_INVALID_VALUE;
  cl_int s;
  {
    std::lock_guard l(g_lock);
    s = e->status;
    if (s > state) {
      e->callbacks.push_back({state, fn, data});
      return CL_SUCCESS;
    }
  }
  fn(e, s < 0 ? s : state, data);
  return CL_SUCCESS;
}
