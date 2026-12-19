// Coarse-grained shared virtual memory. Metal gives a buffer's memory one address for the CPU
// and another for the GPU. Mapping the memory a second time, at the GPU's address, gives the
// program pointers that mean the same on both.
#include "objects.h"
#include <mach/mach.h>
#include <TargetConditionals.h>
#if TARGET_OS_OSX
#include <mach/mach_vm.h>
#else
// iOS has the same calls under their older names; an address is as wide there.
#include <mach/vm_map.h>
static inline kern_return_t mach_vm_remap(vm_map_t target, mach_vm_address_t *address, mach_vm_size_t size, mach_vm_offset_t mask, int flags,
                                          vm_map_t source, mach_vm_address_t from, boolean_t copy, vm_prot_t *cur, vm_prot_t *max,
                                          vm_inherit_t inheritance) {
  vm_address_t at = (vm_address_t)*address;
  kern_return_t r = vm_remap(target, &at, (vm_size_t)size, (vm_address_t)mask, flags, source, (vm_address_t)from, copy, cur, max, inheritance);
  *address = at;
  return r;
}
static inline kern_return_t mach_vm_deallocate(vm_map_t target, mach_vm_address_t address, mach_vm_size_t size) {
  return vm_deallocate(target, (vm_address_t)address, (vm_size_t)size);
}
#endif

using namespace mcl;
using Svm = _cl_context::Svm;

// Address space that is already in use cannot be mapped over. A buffer that lands there is
// kept until another one fits, so that Metal does not hand out the same address again.
static std::optional<Svm> allocate(id<MTLDevice> d, size_t size) {
  const size_t page = vm_kernel_page_size;
  const size_t whole = (size + page - 1) & ~(page - 1);
  std::vector<id<MTLBuffer>> misfits;
  while (misfits.size() < 32) {
    id<MTLBuffer> b = [d newBufferWithLength:whole options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!b) return {};
    mach_vm_address_t at = b.gpuAddress;
    vm_prot_t cur, max;
    if (at % page == 0 && mach_vm_remap(mach_task_self(), &at, whole, 0, VM_FLAGS_FIXED, mach_task_self(), (mach_vm_address_t)b.contents, false, &cur,
                                        &max, VM_INHERIT_NONE) == KERN_SUCCESS)
      return Svm{b, (void *)at, size, 0};
    misfits.push_back(b);
  }
  logf("no address space for %zu bytes of shared virtual memory", size);
  return {};
}
// The mapping goes first: with the buffer gone, Metal may give its address to another.
static void unmap(const Svm &s) { mach_vm_deallocate(mach_task_self(), (mach_vm_address_t)s.base, s.buffer.length); }

void _cl_context::freeSvm(void *p) {
  Svm s;
  {
    std::lock_guard l(g_lock);
    auto i = svm.find((uintptr_t)p);
    if (i == svm.end()) return;
    s = i->second;
    svm.erase(i);
  }
  unmap(s);
  untrack(s.buffer);
}
void _cl_context::freeAllSvm() {
  for (auto &[p, s] : svm) unmap(s), untrack(s.buffer);
  svm.clear();
}
std::optional<Svm> _cl_context::findSvm(const void *p) {
  std::lock_guard l(g_lock);
  auto i = svm.upper_bound((uintptr_t)p);
  if (i == svm.begin()) return {};
  --i;
  if ((uintptr_t)p >= i->first + i->second.size) return {};
  return i->second;
}

// A 32-bit program cannot hold these addresses.
bool mcl::offersSvm(cl_device_id d) {
  std::call_once(d->svm_once, [&] {
    if (g_client.pointer_size != sizeof(void *)) return;
    @autoreleasepool {
      if (auto s = allocate(d->mtl, 1)) unmap(*s), d->svm = true;
    }
  });
  return d->svm;
}

API void *CL_API_CALL clSVMAlloc(cl_context c, cl_svm_mem_flags f, size_t size, cl_uint align) {
  if (!valid(c) || !offersSvm(c->devices[0])) return nullptr;
  const cl_svm_mem_flags rw = CL_MEM_READ_WRITE | CL_MEM_READ_ONLY | CL_MEM_WRITE_ONLY;
  // Fine-grained buffers are the same memory: it is always mapped, at one address for the CPU and
  // the GPU, and Apple silicon keeps the two coherent. Atomics that both use at once are not offered.
  if (f & ~(rw | CL_MEM_SVM_FINE_GRAIN_BUFFER) || __builtin_popcountll(f & rw) > 1) return nullptr;
  if (!size || size > c->devices[0]->max_alloc || align & (align - 1) || align > vm_kernel_page_size) return nullptr;
  @autoreleasepool {
    auto s = allocate(c->mtl(), size);
    if (!s) return nullptr;
    s->flags = f ? f : CL_MEM_READ_WRITE;
    c->track(s->buffer);
    std::lock_guard l(g_lock);
    c->svm[(uintptr_t)s->base] = *s;
    return s->base;
  }
}
API void CL_API_CALL clSVMFree(cl_context c, void *p) {
  @autoreleasepool { if (valid(c) && p) c->freeSvm(p); }
}

// --- Commands --------------------------------------------------------------------------

static cl_int check(cl_command_queue q, cl_uint n, const cl_event *list) {
  if (!hostQueue(q)) return CL_INVALID_COMMAND_QUEUE;
  if (!offersSvm(q->device)) return CL_INVALID_OPERATION;
  return checkWaitList(q->context.get(), n, list);
}

// The application's function must run before the command completes, and without the lock. So
// the command waits for an event that is completed once the function has returned, and the
// function is called by a marker that takes the command's place in the queue.
struct Free {
  Ref<_cl_command_queue> queue;
  std::vector<void *> pointers;
  void(CL_CALLBACK *fn)(cl_command_queue, cl_uint, void *[], void *);
  void *data;
  Event done;
};
static void CL_CALLBACK runFree(cl_event, cl_int status, void *data) {
  std::unique_ptr<Free> f((Free *)data);
  if (status == CL_COMPLETE) {
    if (f->fn) f->fn(f->queue.get(), f->pointers.size(), f->pointers.data(), f->data);
    else for (void *p : f->pointers) f->queue->context->freeSvm(p);
  }
  complete(f->done.get(), status);
}
API cl_int CL_API_CALL clEnqueueSVMFree(cl_command_queue q, cl_uint count, void *pointers[], void(CL_CALLBACK *fn)(cl_command_queue, cl_uint, void *[], void *),
                                        void *data, cl_uint n, const cl_event *l, cl_event *ev) {
  if (cl_int e = check(q, n, l)) return e;
  if (!count != !pointers) return CL_INVALID_VALUE;
  @autoreleasepool {
    auto done = Event::adopt(new _cl_event);
    done->context = q->context;
    done->type = CL_COMMAND_USER;
    done->status = CL_SUBMITTED;
    Event marker = newCommand(q, CL_COMMAND_MARKER);
    marker->hold = true; // do not leave it in an open batch
    marker->callbacks.push_back({CL_COMPLETE, runFree, new Free{Ref<_cl_command_queue>(q), std::vector<void *>(pointers, pointers + count), fn, data, done}});
    if (cl_int e = submit(marker, n, l, nullptr)) return e;
    Event e = newCommand(q, CL_COMMAND_SVM_FREE);
    e->host_deps.push_back(done);
    return submit(e, 0, nullptr, ev);
  }
}

API cl_int CL_API_CALL clEnqueueSVMMemcpy(cl_command_queue q, cl_bool block, void *dst, const void *src, size_t size, cl_uint n, const cl_event *l, cl_event *ev) {
  if (cl_int e = check(q, n, l)) return e;
  if (!dst || !src) return CL_INVALID_VALUE;
  auto d = (uint8_t *)dst;
  auto s = (const uint8_t *)src;
  if (d < s + size && s < d + size) return CL_MEM_COPY_OVERLAP;
  @autoreleasepool {
    Event e = newCommand(q, CL_COMMAND_SVM_MEMCPY);
    Block b = block ? Block::Done : Block::No;
    if (!size) return submit(e, n, l, ev, b);
    auto *c = q->context.get();
    auto from = c->findSvm(src), to = c->findSvm(dst); // either may be ordinary memory
    if ((from && size > from->size - (s - (uint8_t *)from->base)) || (to && size > to->size - (d - (uint8_t *)to->base))) return CL_INVALID_VALUE;
    if (!from) e->host_src = src, e->host_size = size;
    if (!to) e->host_dst = dst, e->host_size = size;
    if (!from || !to || size <= 64 << 10) e->direct = [=] { copyMemory(d, s, size); };
    if (!from && !to) { // no work for the GPU, only a place in the queue
      e->finish = e->direct, e->hold = true;
      return submit(e, n, l, ev, b);
    }
    id<MTLBuffer> sb = from ? from->buffer : nil, db = to ? to->buffer : nil;
    size_t so = from ? s - (uint8_t *)from->base : 0, dof = to ? d - (uint8_t *)to->base : 0;
    e->encode = [=](Queue &mq, _cl_event &self) -> cl_int {
      id<MTLBuffer> staging = sb && db ? nil : c->staging(size);
      if (!staging && !(sb && db)) return CL_OUT_OF_RESOURCES;
      if (!sb) copyMemory(staging.contents, s, size);
      [mq.blitEncoder() copyFromBuffer:sb ?: staging sourceOffset:so toBuffer:db ?: staging destinationOffset:dof size:size];
      if (staging) self.finish = [=] {
        if (!db) copyMemory(d, staging.contents, size);
        c->recycle(staging);
      };
      return CL_SUCCESS;
    };
    return submit(e, n, l, ev, b);
  }
}

API cl_int CL_API_CALL clEnqueueSVMMemFill(cl_command_queue q, void *p, const void *pattern, size_t ps, size_t size, cl_uint n, const cl_event *l, cl_event *ev) {
  if (cl_int e = check(q, n, l)) return e;
  if (!p || !pattern || !ps || ps > 128 || ps & (ps - 1) || (uintptr_t)p % ps || size % ps) return CL_INVALID_VALUE;
  @autoreleasepool {
    auto s = q->context->findSvm(p);
    if (!s) return CL_INVALID_VALUE;
    size_t at = (uint8_t *)p - (uint8_t *)s->base;
    if (size > s->size - at) return CL_INVALID_VALUE;
    Event e = newCommand(q, CL_COMMAND_SVM_MEMFILL);
    if (!size) return submit(e, n, l, ev);
    return fillBuffer(q, s->buffer, at, size, pattern, ps, e, n, l, ev);
  }
}

// The memory is always mapped, so these only take their place in the queue.
API cl_int CL_API_CALL clEnqueueSVMMap(cl_command_queue q, cl_bool block, cl_map_flags f, void *p, size_t size, cl_uint n, const cl_event *l, cl_event *ev) {
  if (cl_int e = check(q, n, l)) return e;
  if (!p || !size || f & ~(cl_map_flags)(CL_MAP_READ | CL_MAP_WRITE | CL_MAP_WRITE_INVALIDATE_REGION) ||
      (f & CL_MAP_WRITE_INVALIDATE_REGION && f & (CL_MAP_READ | CL_MAP_WRITE)))
    return CL_INVALID_VALUE;
  @autoreleasepool { return submit(newCommand(q, CL_COMMAND_SVM_MAP), n, l, ev, block ? Block::Done : Block::No); }
}
API cl_int CL_API_CALL clEnqueueSVMUnmap(cl_command_queue q, void *p, cl_uint n, const cl_event *l, cl_event *ev) {
  if (cl_int e = check(q, n, l)) return e;
  if (!p) return CL_INVALID_VALUE;
  @autoreleasepool { return submit(newCommand(q, CL_COMMAND_SVM_UNMAP), n, l, ev); }
}
API cl_int CL_API_CALL clEnqueueSVMMigrateMem(cl_command_queue q, cl_uint count, const void **pointers, const size_t *sizes, cl_mem_migration_flags f, cl_uint n,
                                              const cl_event *l, cl_event *ev) {
  if (cl_int e = check(q, n, l)) return e;
  if (!count || !pointers || f & ~(cl_mem_migration_flags)(CL_MIGRATE_MEM_OBJECT_HOST | CL_MIGRATE_MEM_OBJECT_CONTENT_UNDEFINED)) return CL_INVALID_VALUE;
  for (cl_uint i = 0; i < count; i++) {
    auto s = q->context->findSvm(pointers[i]);
    if (!s || (sizes && sizes[i] > s->size - ((uint8_t *)pointers[i] - (uint8_t *)s->base))) return CL_INVALID_VALUE;
  }
  @autoreleasepool { return submit(newCommand(q, CL_COMMAND_SVM_MIGRATE_MEM), n, l, ev); }
}

// --- Kernels ---------------------------------------------------------------------------

API cl_int CL_API_CALL clSetKernelArgSVMPointer(cl_kernel k, cl_uint i, const void *p) {
  if (!valid(k)) return CL_INVALID_KERNEL;
  if (!offersSvm(k->program->context->devices[0])) return CL_INVALID_OPERATION;
  if (i >= k->args.size()) return CL_INVALID_ARG_INDEX;
  ArgKind kind = k->info->args[i].kind;
  if (kind != ArgKind::Global && kind != ArgKind::Constant) return CL_INVALID_ARG_VALUE;
  ArgValue v;
  v.set = true, v.address = (uint64_t)p;
  std::lock_guard l(k->lock);
  k->args[i] = std::move(v);
  return CL_SUCCESS;
}
// All of a context's memory is within the GPU's reach, so there is nothing to note.
API cl_int CL_API_CALL clSetKernelExecInfo(cl_kernel k, cl_kernel_exec_info what, size_t size, const void *v) {
  if (!valid(k)) return CL_INVALID_KERNEL;
  if (!offersSvm(k->program->context->devices[0])) return CL_INVALID_OPERATION;
  switch (what) {
  case CL_KERNEL_EXEC_INFO_SVM_PTRS: return !size != !v || size % sizeof(void *) ? CL_INVALID_VALUE : CL_SUCCESS; // none: forget the last
  case CL_KERNEL_EXEC_INFO_SVM_FINE_GRAIN_SYSTEM:
    if (!v || size != sizeof(cl_bool)) return CL_INVALID_VALUE;
    return *(const cl_bool *)v ? CL_INVALID_OPERATION : CL_SUCCESS;
  }
  return CL_INVALID_VALUE;
}
