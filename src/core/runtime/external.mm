// Semaphores (cl_khr_semaphore), and what comes from and goes to other APIs and processes as
// file descriptors: memory (cl_khr_external_memory_opaque_fd) and semaphores
// (cl_khr_external_semaphore_opaque_fd). Memory is a POSIX shared memory object, which Metal
// can use where it is mapped; a semaphore is a page of it (shared_semaphore.h). Windows
// programs have handles instead, behind which Wine keeps such descriptors. MetalVulkan
// makes and takes the same: docs/decisions/0008-external-memory.md.
#include "objects.h"

using namespace mcl;
using metalsharp::SharedSemaphore;

struct _cl_semaphore_khr : mcl::Object<mcl::Magic::Semaphore> {
  static constexpr auto kMagic = mcl::Magic::Semaphore;
  mcl::Ref<_cl_context> context;
  cl_device_id device = nullptr; // or null: all
  std::vector<cl_semaphore_properties_khr> properties;
  bool exportable = false;
  std::shared_ptr<SharedSemaphore> shared;
};

namespace mcl {

bool offersExternal() { return g_native || g_client.open_handle; }
// What a 32-bit program maps must lie where it can address it. (Wine does not give its Vulkan
// programs such handles either.)
bool offersExternalMemory() { return offersExternal() && g_client.pointer_size == sizeof(void *); }

const std::vector<cl_external_memory_handle_type_khr> &memoryHandleTypes() {
  static const std::vector<cl_external_memory_handle_type_khr> none, fd = {CL_EXTERNAL_MEMORY_HANDLE_OPAQUE_FD_KHR},
    win32 = {CL_EXTERNAL_MEMORY_HANDLE_OPAQUE_WIN32_KHR, CL_EXTERNAL_MEMORY_HANDLE_OPAQUE_WIN32_KMT_KHR, CL_EXTERNAL_MEMORY_HANDLE_OPAQUE_WIN32_NAME_KHR};
  return !offersExternalMemory() ? none : g_native ? fd : win32;
}
// Wine has no way to make a handle for a descriptor that did not come from Vulkan.
const std::vector<cl_external_semaphore_handle_type_khr> &semaphoreHandleTypes(bool exports) {
  static const std::vector<cl_external_semaphore_handle_type_khr> none, fd = {CL_SEMAPHORE_HANDLE_OPAQUE_FD_KHR},
    win32 = {CL_SEMAPHORE_HANDLE_OPAQUE_WIN32_KHR, CL_SEMAPHORE_HANDLE_OPAQUE_WIN32_KMT_KHR, CL_SEMAPHORE_HANDLE_OPAQUE_WIN32_NAME_KHR};
  return !offersExternal() ? none : g_native ? fd : exports ? none : win32;
}
template <class T> static bool has(const std::vector<T> &v, uint64_t x) { return std::find(v.begin(), v.end(), x) != v.end(); }
static int descriptor(uint64_t type, uint64_t handle) { return g_native ? (int)handle : g_client.open_handle((unsigned)type, handle); }

// --- Memory ----------------------------------------------------------------------------

cl_int importOf(cl_context c, const cl_mem_properties *props, Import &im) {
  bool devices = false;
  for (const cl_mem_properties *p = props; p;) {
    cl_mem_properties name = *p++;
    im.list.push_back(name);
    if (!name) break;
    if (has(memoryHandleTypes(), name)) {
      if (im.any) return CL_INVALID_PROPERTY;
      im.any = true, im.fd = descriptor(name, *p);
      im.list.push_back(*p++);
      if (im.fd < 0) return CL_INVALID_VALUE;
      continue;
    }
    if (importDirect3D(name, *p, im.d3d)) {
      im.list.pop_back(), p++; // not the program's
      continue;
    }
    switch (name) {
    case CL_MEM_DEVICE_HANDLE_LIST_KHR:
      if (devices) return CL_INVALID_PROPERTY;
      devices = true;
      for (;; p++) {
        im.list.push_back(*p);
        if (*p == CL_MEM_DEVICE_HANDLE_LIST_END_KHR) break;
        auto d = (cl_device_id)*p;
        if (!valid(d) || std::find(c->devices.begin(), c->devices.end(), d) == c->devices.end()) return CL_INVALID_DEVICE;
      }
      p++;
      break;
    default: return CL_INVALID_PROPERTY;
    }
  }
  if (im.d3d.version) im.list.clear();
  return devices && !im.any ? CL_INVALID_PROPERTY : CL_SUCCESS;
}

Import::~Import() { if (!g_native && fd >= 0) close(fd); }

id<MTLBuffer> mapImport(cl_context c, const Import &im, size_t size, cl_int *err) {
  struct stat st;
  *err = CL_INVALID_VALUE;
  if (fstat(im.fd, &st)) return nil;
  *err = CL_INVALID_BUFFER_SIZE;
  if (size > (size_t)st.st_size) return nil;
  *err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
  size_t page = vm_kernel_page_size, length = (size + page - 1) & ~(page - 1);
  void *p = mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_SHARED, im.fd, 0);
  if (p == MAP_FAILED) return nil;
  id<MTLBuffer> b = [c->mtl() newBufferWithBytesNoCopy:p length:length options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                           deallocator:^(void *q, NSUInteger n) { munmap(q, n); }];
  if (!b) return munmap(p, length), nil;
  close(std::exchange(im.fd, -1)); // it was given to OpenCL
  *err = CL_SUCCESS;
  return b;
}

static cl_int handOver(cl_command_queue q, bool acquire, cl_uint count, const cl_mem *mems, cl_uint n, const cl_event *l, cl_event *ev) {
  if (!hostQueue(q)) return CL_INVALID_COMMAND_QUEUE;
  cl_context c = q->context.get();
  if (!count != !mems) return CL_INVALID_VALUE;
  bool copies = false;
  for (cl_uint i = 0; i < count; i++) {
    if (!valid(mems[i]) || !mems[i]->external) return CL_INVALID_MEM_OBJECT;
    if (mems[i]->context.get() != c) return CL_INVALID_COMMAND_QUEUE;
    copies |= mems[i]->external->copied != nil;
  }
  if (cl_int e = checkWaitList(c, n, l)) return e;
  @autoreleasepool {
    Event e = newCommand(q, acquire ? CL_COMMAND_ACQUIRE_EXTERNAL_MEM_OBJECTS_KHR : CL_COMMAND_RELEASE_EXTERNAL_MEM_OBJECTS_KHR);
    for (cl_uint i = 0; i < count; i++) e->mems.push_back(Ref<_cl_mem>(mems[i]));
    if (copies)
      e->encode = [acquire](Queue &q, _cl_event &e) -> cl_int {
        for (auto &m : e.mems) exchangeImage(q, m.get(), acquire);
        return CL_SUCCESS;
      };
    return submit(e, n, l, ev);
  }
}

// --- Semaphores ------------------------------------------------------------------------

static cl_int checkSemaphores(cl_command_queue q, cl_uint count, const cl_semaphore_khr *list, cl_uint n, const cl_event *events) {
  if (!hostQueue(q)) return CL_INVALID_COMMAND_QUEUE;
  if (!count || !list) return CL_INVALID_VALUE;
  for (cl_uint i = 0; i < count; i++) {
    if (!valid(list[i])) return CL_INVALID_SEMAPHORE_KHR;
    if (list[i]->context.get() != q->context.get()) return CL_INVALID_CONTEXT;
    if (list[i]->device && list[i]->device != q->device) return CL_INVALID_COMMAND_QUEUE;
  }
  if (cl_int e = checkWaitList(q->context.get(), n, events)) return e;
  for (cl_uint i = 0; i < n; i++)
    if (events[i]->status < 0) return CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST;
  return CL_SUCCESS;
}

// One semaphore's signal. It is given even if the command fails, or others would wait for ever.
struct Signal {
  std::shared_ptr<SharedSemaphore> semaphore;
  uint64_t ticket;
  bool done = false;
  void end() { if (!std::exchange(done, true)) semaphore->end(ticket); }
  ~Signal() { end(); }
};

} // namespace mcl

API cl_int CL_API_CALL clEnqueueAcquireExternalMemObjectsKHR(cl_command_queue q, cl_uint count, const cl_mem *mems, cl_uint n, const cl_event *l, cl_event *ev) {
  return handOver(q, true, count, mems, n, l, ev);
}
API cl_int CL_API_CALL clEnqueueReleaseExternalMemObjectsKHR(cl_command_queue q, cl_uint count, const cl_mem *mems, cl_uint n, const cl_event *l, cl_event *ev) {
  return handOver(q, false, count, mems, n, l, ev);
}

API cl_semaphore_khr CL_API_CALL clCreateSemaphoreWithPropertiesKHR(cl_context c, const cl_semaphore_properties_khr *props, cl_int *err) {
  auto fail = [&](cl_int e) { if (err) *err = e; return nullptr; };
  if (!valid(c)) return fail(CL_INVALID_CONTEXT);
  if (!props) return fail(CL_INVALID_VALUE);
  std::vector<cl_semaphore_properties_khr> list;
  std::set<cl_semaphore_properties_khr> seen;
  std::vector<cl_device_id> devices;
  size_t exports = 0;
  uint64_t handle_type = 0, handle = 0;
  for (auto *p = props;;) {
    auto name = *p++;
    list.push_back(name);
    if (!name) break;
    if (!seen.insert(name).second) return fail(CL_INVALID_PROPERTY);
    switch (name) {
    case CL_SEMAPHORE_TYPE_KHR:
      list.push_back(*p);
      if (*p++ != CL_SEMAPHORE_TYPE_BINARY_KHR) return fail(CL_INVALID_PROPERTY);
      break;
    case CL_SEMAPHORE_DEVICE_HANDLE_LIST_KHR:
      for (; list.push_back(*p), *p != CL_SEMAPHORE_DEVICE_HANDLE_LIST_END_KHR; p++) devices.push_back((cl_device_id)*p);
      p++;
      if (devices.size() != 1 || !valid(devices[0]) || std::find(c->devices.begin(), c->devices.end(), devices[0]) == c->devices.end()) return fail(CL_INVALID_DEVICE);
      break;
    case CL_SEMAPHORE_EXPORT_HANDLE_TYPES_KHR:
      for (; list.push_back(*p), *p != CL_SEMAPHORE_EXPORT_HANDLE_TYPES_LIST_END_KHR; p++, exports++)
        if (!has(semaphoreHandleTypes(true), *p)) return fail(CL_INVALID_PROPERTY);
      p++;
      if (exports > 1) return fail(CL_INVALID_VALUE);
      break;
    default:
      if (!has(semaphoreHandleTypes(false), name) || handle_type) return fail(CL_INVALID_PROPERTY);
      list.push_back(*p);
      handle_type = name, handle = *p++;
    }
  }
  if (!seen.count(CL_SEMAPHORE_TYPE_KHR)) return fail(CL_INVALID_VALUE);
  if (devices.empty() && c->devices.size() > 1) return fail(CL_INVALID_PROPERTY);
  if (exports && handle_type) return fail(CL_INVALID_OPERATION);
  @autoreleasepool {
    int fd = handle_type ? descriptor(handle_type, handle) : -1;
    if (handle_type && fd < 0) return fail(CL_INVALID_PROPERTY);
    auto s = fd >= 0 ? SharedSemaphore::import(c->mtl(), fd) : SharedSemaphore::create(c->mtl(), exports);
    if (!s) {
      if (!g_native && fd >= 0) close(fd);
      return fail(fd >= 0 ? CL_INVALID_PROPERTY : CL_OUT_OF_RESOURCES);
    }
    auto *o = new _cl_semaphore_khr;
    o->context = Ref<_cl_context>(c);
    o->device = devices.empty() ? nullptr : devices[0];
    o->properties = std::move(list);
    o->exportable = exports;
    o->shared = std::move(s);
    if (err) *err = CL_SUCCESS;
    return o;
  }
}
API cl_int CL_API_CALL clRetainSemaphoreKHR(cl_semaphore_khr s) { return retainApi(s, CL_INVALID_SEMAPHORE_KHR); }
API cl_int CL_API_CALL clReleaseSemaphoreKHR(cl_semaphore_khr s) { @autoreleasepool { return releaseApi(s, CL_INVALID_SEMAPHORE_KHR); } }

API cl_int CL_API_CALL clGetSemaphoreInfoKHR(cl_semaphore_khr s, cl_semaphore_info_khr p, size_t size, void *value, size_t *ret) {
  if (!valid(s)) return CL_INVALID_SEMAPHORE_KHR;
  Info i{size, value, ret};
  switch (p) {
  case CL_SEMAPHORE_CONTEXT_KHR: return i.put<cl_context>(s->context.get());
  case CL_SEMAPHORE_REFERENCE_COUNT_KHR: return i.put<cl_uint>(s->api_refs);
  case CL_SEMAPHORE_PROPERTIES_KHR: return i.list(s->properties);
  case CL_SEMAPHORE_TYPE_KHR: return i.put<cl_semaphore_type_khr>(CL_SEMAPHORE_TYPE_BINARY_KHR);
  case CL_SEMAPHORE_PAYLOAD_KHR: return i.put<cl_semaphore_payload_khr>(s->shared->signaled());
  case CL_SEMAPHORE_DEVICE_HANDLE_LIST_KHR: return s->device ? i.put(s->device) : i.list(s->context->devices);
  case CL_SEMAPHORE_EXPORT_HANDLE_TYPES_KHR: return i.list(std::vector<cl_external_semaphore_handle_type_khr>(s->exportable, CL_SEMAPHORE_HANDLE_OPAQUE_FD_KHR));
  case CL_SEMAPHORE_EXPORTABLE_KHR: return i.put<cl_bool>(s->exportable);
  }
  return CL_INVALID_VALUE;
}
API cl_int CL_API_CALL clGetSemaphoreHandleForTypeKHR(cl_semaphore_khr s, cl_device_id d, cl_external_semaphore_handle_type_khr type, size_t size, void *value, size_t *ret) {
  if (!valid(s)) return CL_INVALID_SEMAPHORE_KHR;
  auto &all = s->context->devices;
  if (!valid(d) || std::find(all.begin(), all.end(), d) == all.end() || (s->device && s->device != d)) return CL_INVALID_DEVICE;
  if (!s->exportable || type != CL_SEMAPHORE_HANDLE_OPAQUE_FD_KHR || (value && size < sizeof(int))) return CL_INVALID_VALUE;
  if (ret) *ret = sizeof(int);
  if (!value) return CL_SUCCESS;
  int fd = s->shared->share();
  if (fd < 0) return CL_OUT_OF_RESOURCES;
  memcpy(value, &fd, sizeof fd);
  return CL_SUCCESS;
}

API cl_int CL_API_CALL clEnqueueSignalSemaphoresKHR(cl_command_queue q, cl_uint count, const cl_semaphore_khr *list, const cl_semaphore_payload_khr *, cl_uint n, const cl_event *l, cl_event *ev) {
  if (cl_int e = checkSemaphores(q, count, list, n, l)) return e;
  @autoreleasepool {
    Event e = newCommand(q, CL_COMMAND_SEMAPHORE_SIGNAL_KHR);
    auto signals = std::make_shared<std::vector<std::unique_ptr<Signal>>>();
    for (cl_uint i = 0; i < count; i++) {
      auto &s = list[i]->shared;
      signals->push_back(std::unique_ptr<Signal>(new Signal{s, s->signal()}));
    }
    e->keep.push_back(signals);
    e->publish = true;
    auto *v = signals.get(); // `keep` has it
    e->encode = [v](Queue &q, _cl_event &) -> cl_int {
      q.endEncoding();
      for (auto &s : *v)
        if (s->semaphore->encode(s->ticket)) [q.open->cb encodeSignalEvent:s->semaphore->gpuEvent() value:s->ticket];
      return CL_SUCCESS;
    };
    e->finish = e->direct = [v] { for (auto &s : *v) s->end(); };
    return submit(e, n, l, ev);
  }
}
API cl_int CL_API_CALL clEnqueueWaitSemaphoresKHR(cl_command_queue q, cl_uint count, const cl_semaphore_khr *list, const cl_semaphore_payload_khr *, cl_uint n, const cl_event *l, cl_event *ev) {
  if (cl_int e = checkSemaphores(q, count, list, n, l)) return e;
  @autoreleasepool {
    Event e = newCommand(q, CL_COMMAND_SEMAPHORE_WAIT_KHR);
    using Wait = std::pair<std::shared_ptr<SharedSemaphore>, uint64_t>;
    std::vector<Wait> waits;
    for (cl_uint i = 0; i < count; i++) {
      auto &s = list[i]->shared;
      uint64_t t = s->wait();
      auto state = s->state(t);
      if (state == SharedSemaphore::Done) continue;
      waits.push_back({s, t});
      if (state == SharedSemaphore::OnGpu) continue;
      // Nothing to wait for on the GPU yet. A wait there would also hold up what comes later
      // in the queue, which may be the signal.
      Event gate = Event::adopt(new _cl_event);
      gate->context = q->context;
      gate->type = CL_COMMAND_USER;
      gate->status = CL_SUBMITTED;
      e->host_deps.push_back(gate);
      s->whenReady(t, [gate] { @autoreleasepool { complete(gate.get(), CL_COMPLETE); } });
    }
    if (!waits.empty())
      e->encode = [waits = std::move(waits)](Queue &q, _cl_event &) -> cl_int {
        q.endEncoding();
        for (auto &[s, t] : waits)
          if (s->state(t) == SharedSemaphore::OnGpu) [q.open->cb encodeWaitForEvent:s->gpuEvent() value:t];
        return CL_SUCCESS;
      };
    return submit(e, n, l, ev);
  }
}
