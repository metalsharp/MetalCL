// Buffers: creation, transfers, mapping. All memory is shared with the GPU, so a transfer is
// a CPU copy when nothing is ahead of it in the queue, and otherwise goes through staging
// memory in GPU order.
#include "objects.h"
#include <mach/mach.h>

using namespace mcl;

namespace mcl {

cl_int checkMemFlags(cl_mem_flags &f, const void *host_ptr) {
  const cl_mem_flags rw = CL_MEM_READ_WRITE | CL_MEM_READ_ONLY | CL_MEM_WRITE_ONLY;
  const cl_mem_flags host = CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_WRITE_ONLY | CL_MEM_HOST_NO_ACCESS;
  if (f & ~(rw | host | CL_MEM_USE_HOST_PTR | CL_MEM_ALLOC_HOST_PTR | CL_MEM_COPY_HOST_PTR | CL_MEM_KERNEL_READ_AND_WRITE)) return CL_INVALID_VALUE;
  if (__builtin_popcountll(f & rw) > 1 || __builtin_popcountll(f & host) > 1) return CL_INVALID_VALUE;
  if (f & CL_MEM_USE_HOST_PTR && f & (CL_MEM_ALLOC_HOST_PTR | CL_MEM_COPY_HOST_PTR)) return CL_INVALID_VALUE;
  if (!(f & rw)) f |= CL_MEM_READ_WRITE;
  if (!!(f & (CL_MEM_USE_HOST_PTR | CL_MEM_COPY_HOST_PTR)) != !!host_ptr) return CL_INVALID_HOST_PTR;
  return CL_SUCCESS;
}

// One core cannot use all of the memory's bandwidth.
void copyMemory(void *dst, const void *src, size_t size) {
  const size_t piece = 2 << 20;
  if (size < 4 * piece) { memcpy(dst, src, size); return; }
  dispatch_apply((size + piece - 1) / piece, DISPATCH_APPLY_AUTO, ^(size_t i) {
    memcpy((uint8_t *)dst + i * piece, (const uint8_t *)src + i * piece, std::min(piece, size - i * piece));
  });
}
void hostCopy(uint8_t *dst, size_t dr, size_t ds, const uint8_t *src, size_t sr, size_t ss, const size_t r[3]) {
  if (dr == r[0] && sr == r[0] && ds == dr * r[1] && ss == ds) { copyMemory(dst, src, r[0] * r[1] * r[2]); return; }
  for (size_t z = 0; z < r[2]; z++)
    for (size_t y = 0; y < r[1]; y++) memcpy(dst + z * ds + y * dr, src + z * ss + y * sr, r[0]);
}

} // namespace mcl

static constexpr MTLResourceOptions kOptions = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;

// Allocates `m->size` bytes, or wraps host_ptr. The GPU maps whole pages, so any host memory
// works if the pages around it can be mapped; the rest is copied at map and unmap.
static bool allocate(cl_mem m, void *host_ptr) {
  id<MTLDevice> d = m->context->mtl();
  if (m->flags & CL_MEM_USE_HOST_PTR) {
    m->host_ptr = host_ptr;
    if (auto s = m->context->findSvm(host_ptr)) {
      m->buffer = s->buffer, m->offset = (uint8_t *)host_ptr - (uint8_t *)s->base, m->svm = host_ptr;
      return true;
    }
    uintptr_t page = vm_kernel_page_size, p = (uintptr_t)host_ptr, start = p & ~(page - 1), end = (p + m->size + page - 1) & ~(page - 1);
    if (p % 16 == 0) m->buffer = [d newBufferWithBytesNoCopy:(void *)start length:end - start options:kOptions deallocator:nil];
    if (m->buffer) m->offset = p - start;
    else m->shadow = true;
  }
  if (!m->buffer) m->buffer = visibleBuffer(d, m->size);
  if (!m->buffer) return false;
  m->owns = true;
  m->context->track(m->buffer);
  if (m->shadow || m->flags & CL_MEM_COPY_HOST_PTR) copyMemory(m->contents(), host_ptr, m->size);
  return true;
}

ArgMem::ArgMem(cl_mem o) : m(o) { if (o) o->arg_refs++; }
ArgMem::~ArgMem() { if (m) m->arg_refs--; }

void _cl_mem::announce() {
  if (announced.exchange(true)) return;
  for (auto i = destructors.rbegin(); i != destructors.rend(); ++i) i->first(this, i->second);
}
// Keeps the latest few of these, and frees the memory of the others.
void _cl_mem::becomeStale() {
  std::vector<Ref<_cl_mem>> parents; // let go without the lock
  auto c = context.get();
  std::lock_guard l(c->stale_lock);
  if (stale || gone) return;
  stale = true;
  c->stale.push_back(this);
  size_t total = 0, limit = std::max<size_t>(64 << 20, c->devices[0]->global_mem / 32);
  for (auto i = c->stale.end(); i != c->stale.begin();) {
    cl_mem m = *--i;
    if ((total += m->size) <= limit) continue;
    i = c->stale.erase(i);
    m->stale = false;
    if (m->refs - (m == this) > m->arg_refs) { total -= m->size; continue; } // in use again
    m->gone = true;
    if (m->owns) c->untrack(m->buffer);
    if (m->texture) c->untrack(m->texture);
    if (m->descriptor) c->untrack(m->descriptor);
    if (m->external && m->external->copied) c->untrack(m->external->copied), m->external->copied = nil;
    m->owns = false, m->buffer = nil, m->texture = nil, m->descriptor = nil;
    parents.push_back(std::move(m->parent));
  }
}
_cl_mem::~_cl_mem() {
  announce();
  {
    std::lock_guard l(context->stale_lock);
    if (stale) std::erase(context->stale, this);
  }
  if (owns) context->untrack(buffer);
  if (external && external->copied) context->untrack(external->copied);
  if (texture) context->untrack(texture);
  if (descriptor) context->untrack(descriptor);
}

static cl_mem makeBuffer(cl_context c, const cl_mem_properties *props, cl_mem_flags flags, size_t size, void *host_ptr, cl_int *err) {
  auto fail = [&](cl_int e) { if (err) *err = e; return nullptr; };
  if (!valid(c)) return fail(CL_INVALID_CONTEXT);
  if (flags & CL_MEM_KERNEL_READ_AND_WRITE) return fail(CL_INVALID_VALUE);
  Import im;
  if (cl_int e = importOf(c, props, im)) return fail(e);
  if (im.any && flags & (CL_MEM_USE_HOST_PTR | CL_MEM_ALLOC_HOST_PTR | CL_MEM_COPY_HOST_PTR)) return fail(CL_INVALID_VALUE);
  cl_int e = checkMemFlags(flags, host_ptr);
  if (e == CL_INVALID_VALUE) return fail(e);
  if (!size || size > c->devices[0]->max_alloc) return fail(CL_INVALID_BUFFER_SIZE);
  if (e) return fail(e);
  if (flags & CL_MEM_USE_HOST_PTR)
    if (auto s = c->findSvm(host_ptr); s && size > s->size - ((uint8_t *)host_ptr - (uint8_t *)s->base)) return fail(CL_INVALID_BUFFER_SIZE);
  auto *m = new _cl_mem;
  m->context = Ref<_cl_context>(c);
  m->flags = flags, m->size = size;
  m->properties = std::move(im.list);
  if (im.d3d.version) m->d3d = std::make_unique<Direct3DObject>(im.d3d);
  @autoreleasepool {
    reclaim(c);
    if (im.any) {
      m->buffer = mapImport(c, im, size, &e);
      if (!m->buffer) return unref(m), fail(e);
      m->external = std::make_unique<External>();
      m->owns = true;
      c->track(m->buffer);
    } else if (!allocate(m, host_ptr)) return unref(m), fail(CL_MEM_OBJECT_ALLOCATION_FAILURE);
  }
  if (err) *err = CL_SUCCESS;
  return m;
}
API cl_mem CL_API_CALL clCreateBuffer(cl_context c, cl_mem_flags f, size_t size, void *p, cl_int *err) { return makeBuffer(c, nullptr, f, size, p, err); }
API cl_mem CL_API_CALL clCreateBufferWithProperties(cl_context c, const cl_mem_properties *props, cl_mem_flags f, size_t size, void *p, cl_int *err) {
  return makeBuffer(c, props, f, size, p, err);
}

API cl_mem CL_API_CALL clCreateSubBuffer(cl_mem b, cl_mem_flags flags, cl_buffer_create_type type, const void *info, cl_int *err) {
  auto fail = [&](cl_int e) { if (err) *err = e; return nullptr; };
  if (!valid(b) || b->type != CL_MEM_OBJECT_BUFFER || b->parent) return fail(CL_INVALID_MEM_OBJECT);
  if (type != CL_BUFFER_CREATE_TYPE_REGION || !info) return fail(CL_INVALID_VALUE);
  const cl_mem_flags rw = CL_MEM_READ_WRITE | CL_MEM_READ_ONLY | CL_MEM_WRITE_ONLY;
  const cl_mem_flags host = CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_WRITE_ONLY | CL_MEM_HOST_NO_ACCESS;
  if (flags & ~(rw | host) || __builtin_popcountll(flags & rw) > 1 || __builtin_popcountll(flags & host) > 1) return fail(CL_INVALID_VALUE);
  if ((b->flags & CL_MEM_WRITE_ONLY && flags & (CL_MEM_READ_WRITE | CL_MEM_READ_ONLY)) ||
      (b->flags & CL_MEM_READ_ONLY && flags & (CL_MEM_READ_WRITE | CL_MEM_WRITE_ONLY)) ||
      (b->flags & CL_MEM_HOST_WRITE_ONLY && flags & CL_MEM_HOST_READ_ONLY) || (b->flags & CL_MEM_HOST_READ_ONLY && flags & CL_MEM_HOST_WRITE_ONLY) ||
      (b->flags & CL_MEM_HOST_NO_ACCESS && flags & (CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_WRITE_ONLY)))
    return fail(CL_INVALID_VALUE);
  auto *r = (const cl_buffer_region *)info;
  if (!r->size) return fail(CL_INVALID_BUFFER_SIZE);
  if (r->origin > b->size || r->size > b->size - r->origin) return fail(CL_INVALID_VALUE);
  cl_uint align = 0;
  clGetDeviceInfo(b->context->devices[0], CL_DEVICE_MEM_BASE_ADDR_ALIGN, sizeof align, &align, nullptr);
  if (r->origin % (align / 8)) return fail(CL_MISALIGNED_SUB_BUFFER_OFFSET);
  auto *m = new _cl_mem;
  m->context = b->context;
  if (!(flags & rw)) flags |= b->flags & rw;
  if (!(flags & host)) flags |= b->flags & host;
  m->flags = flags | (b->flags & (CL_MEM_USE_HOST_PTR | CL_MEM_ALLOC_HOST_PTR | CL_MEM_COPY_HOST_PTR));
  m->size = r->size, m->origin = r->origin;
  m->parent = Ref<_cl_mem>(b);
  m->buffer = b->buffer, m->offset = b->offset + r->origin;
  m->shadow = b->shadow;
  if (b->host_ptr) m->host_ptr = (uint8_t *)b->host_ptr + r->origin;
  if (err) *err = CL_SUCCESS;
  return m;
}

API cl_int CL_API_CALL clRetainMemObject(cl_mem m) { return retainApi(m, CL_INVALID_MEM_OBJECT); }
API cl_int CL_API_CALL clReleaseMemObject(cl_mem m) {
  @autoreleasepool {
    if (valid(m) && m->api_refs == 1 && m->refs > 1 + m->arg_refs) m->context->released += m->size; // commands still use it
    return releaseApi(m, CL_INVALID_MEM_OBJECT);
  }
}
API cl_int CL_API_CALL clSetMemObjectDestructorCallback(cl_mem m, void(CL_CALLBACK *fn)(cl_mem, void *), void *data) {
  if (!valid(m)) return CL_INVALID_MEM_OBJECT;
  if (!fn) return CL_INVALID_VALUE;
  std::lock_guard l(g_lock);
  m->destructors.push_back({fn, data});
  return CL_SUCCESS;
}
API cl_int CL_API_CALL clGetMemObjectInfo(cl_mem m, cl_mem_info p, size_t size, void *value, size_t *ret) {
  if (!valid(m)) return CL_INVALID_MEM_OBJECT;
  Info i{size, value, ret};
  switch (p) {
  case CL_MEM_TYPE: return i.put(m->type);
  case CL_MEM_FLAGS: return i.put(m->flags);
  case CL_MEM_SIZE: return i.put(m->size);
  case CL_MEM_HOST_PTR: return i.put<void *>(m->flags & CL_MEM_USE_HOST_PTR ? m->host_ptr : nullptr);
  case CL_MEM_MAP_COUNT: { std::lock_guard l(g_lock); return i.put<cl_uint>(m->maps.size()); }
  case CL_MEM_REFERENCE_COUNT: return i.put<cl_uint>(m->api_refs);
  case CL_MEM_CONTEXT: return i.put<cl_context>(m->context.get());
  case CL_MEM_ASSOCIATED_MEMOBJECT: return i.put<cl_mem>(m->parent.get());
  case CL_MEM_OFFSET: return i.put(m->origin);
  case CL_MEM_USES_SVM_POINTER: return i.put<cl_bool>(m->svm != nullptr);
  case CL_MEM_PROPERTIES: return i.list(m->properties);
  case CL_MEM_D3D10_RESOURCE_KHR: case CL_MEM_D3D11_RESOURCE_KHR: return direct3DInfo(m, p, i);
  }
  return CL_INVALID_VALUE;
}

// --- Transfers -------------------------------------------------------------------------

static cl_int checkBuffer(cl_command_queue q, cl_mem m, cl_uint n, const cl_event *list, bool sub = true) {
  if (!hostQueue(q)) return CL_INVALID_COMMAND_QUEUE;
  if (!valid(m) || m->type != CL_MEM_OBJECT_BUFFER) return CL_INVALID_MEM_OBJECT;
  if (m->context.get() != q->context.get()) return CL_INVALID_CONTEXT;
  if (cl_int e = checkHeld(m)) return e;
  return checkWaitList(q->context.get(), n, list);
}
static bool inside(cl_mem m, size_t off, size_t size) { return off <= m->size && size <= m->size - off; }

// Copies rows between buffers on the GPU.
static void blitRows(Queue &q, id<MTLBuffer> src, size_t so, size_t sr, size_t ss, id<MTLBuffer> dst, size_t d, size_t dr, size_t ds, const size_t r[3]) {
  id<MTLBlitCommandEncoder> b = q.blitEncoder();
  if (sr == r[0] && dr == r[0] && ss == sr * r[1] && ds == ss) {
    [b copyFromBuffer:src sourceOffset:so toBuffer:dst destinationOffset:d size:r[0] * r[1] * r[2]];
    return;
  }
  for (size_t z = 0; z < r[2]; z++)
    for (size_t y = 0; y < r[1]; y++)
      [b copyFromBuffer:src sourceOffset:so + z * ss + y * sr toBuffer:dst destinationOffset:d + z * ds + y * dr size:r[0]];
}

struct Area { // a region of a buffer or of host memory
  size_t offset, row, slice;
};

static cl_int transfer(cl_command_queue q, cl_mem m, bool write, cl_bool blocking, Area buf, Area host, std::array<size_t, 3> r, void *ptr,
                       cl_uint n, const cl_event *list, cl_event *ev, cl_command_type type) {
  @autoreleasepool {
    Event e = newCommand(q, type);
    e->mems.push_back(Ref<_cl_mem>(m));
    auto *p = (uint8_t *)ptr + host.offset;
    uint8_t *at = m->contents() + buf.offset;
    (write ? e->host_src : e->host_dst) = p;
    e->host_size = host.slice * (r[2] - 1) + host.row * (r[1] - 1) + r[0];
    size_t bytes = r[0] * r[1] * r[2], mo = m->offset + buf.offset;
    id<MTLBuffer> mb = m->buffer;
    auto *c = q->context.get();
    e->direct = [=] {
      if (write) hostCopy(at, buf.row, buf.slice, p, host.row, host.slice, r.data());
      else hostCopy(p, host.row, host.slice, at, buf.row, buf.slice, r.data());
    };
    if (write) {
      e->encode = [=](Queue &mq, _cl_event &self) -> cl_int {
        id<MTLBuffer> s = c->staging(bytes);
        if (!s) return CL_OUT_OF_RESOURCES;
        hostCopy((uint8_t *)s.contents, r[0], r[0] * r[1], p, host.row, host.slice, r.data());
        blitRows(mq, s, 0, r[0], r[0] * r[1], mb, mo, buf.row, buf.slice, r.data());
        self.finish = [=] { c->recycle(s); };
        return CL_SUCCESS;
      };
      return submit(e, n, list, ev, blocking ? Block::Taken : Block::No);
    }
    if (blocking) { // straight from the buffer, which no later command may touch until then
      e->finish = e->direct;
      e->hold = true;
      return submit(e, n, list, ev, Block::Done);
    }
    e->encode = [=](Queue &mq, _cl_event &self) -> cl_int {
      id<MTLBuffer> s = c->staging(bytes);
      if (!s) return CL_OUT_OF_RESOURCES;
      blitRows(mq, mb, mo, buf.row, buf.slice, s, 0, r[0], r[0] * r[1], r.data());
      self.finish = [=] {
        hostCopy(p, host.row, host.slice, (const uint8_t *)s.contents, r[0], r[0] * r[1], r.data());
        c->recycle(s);
      };
      return CL_SUCCESS;
    };
    return submit(e, n, list, ev);
  }
}

API cl_int CL_API_CALL clEnqueueReadBuffer(cl_command_queue q, cl_mem m, cl_bool block, size_t off, size_t size, void *p, cl_uint n, const cl_event *l, cl_event *ev) {
  if (cl_int e = checkBuffer(q, m, n, l)) return e;
  if (!p || !inside(m, off, size) || !size) return CL_INVALID_VALUE;
  if (m->flags & (CL_MEM_HOST_WRITE_ONLY | CL_MEM_HOST_NO_ACCESS)) return CL_INVALID_OPERATION;
  return transfer(q, m, false, block, {off, size, size}, {0, size, size}, {size, 1, 1}, p, n, l, ev, CL_COMMAND_READ_BUFFER);
}
API cl_int CL_API_CALL clEnqueueWriteBuffer(cl_command_queue q, cl_mem m, cl_bool block, size_t off, size_t size, const void *p, cl_uint n, const cl_event *l, cl_event *ev) {
  if (cl_int e = checkBuffer(q, m, n, l)) return e;
  if (!p || !inside(m, off, size) || !size) return CL_INVALID_VALUE;
  if (m->flags & (CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_NO_ACCESS)) return CL_INVALID_OPERATION;
  return transfer(q, m, true, block, {off, size, size}, {0, size, size}, {size, 1, 1}, (void *)p, n, l, ev, CL_COMMAND_WRITE_BUFFER);
}

// Fills in default pitches, and checks a region against them. False if it is not valid.
static bool rect(const size_t *origin, const size_t *r, size_t row, size_t slice, Area &out) {
  if (!origin || !r || !r[0] || !r[1] || !r[2]) return false;
  if (!row) row = r[0];
  if (!slice) slice = r[1] * row;
  if (row < r[0] || slice < r[1] * row || slice % row) return false;
  out = {origin[2] * slice + origin[1] * row + origin[0], row, slice};
  return true;
}
static size_t extent(const Area &a, const size_t *r) { return a.offset + (r[2] - 1) * a.slice + (r[1] - 1) * a.row + r[0]; }

static cl_int rectTransfer(cl_command_queue q, cl_mem m, bool write, cl_bool block, const size_t *bo, const size_t *ho, const size_t *r, size_t br, size_t bs,
                           size_t hr, size_t hs, void *p, cl_uint n, const cl_event *l, cl_event *ev) {
  if (cl_int e = checkBuffer(q, m, n, l)) return e;
  Area b, h;
  if (!p || !rect(bo, r, br, bs, b) || !rect(ho, r, hr, hs, h) || extent(b, r) > m->size) return CL_INVALID_VALUE;
  if (m->flags & (CL_MEM_HOST_NO_ACCESS | (write ? CL_MEM_HOST_READ_ONLY : CL_MEM_HOST_WRITE_ONLY))) return CL_INVALID_OPERATION;
  return transfer(q, m, write, block, b, h, {r[0], r[1], r[2]}, p, n, l, ev, write ? CL_COMMAND_WRITE_BUFFER_RECT : CL_COMMAND_READ_BUFFER_RECT);
}
API cl_int CL_API_CALL clEnqueueReadBufferRect(cl_command_queue q, cl_mem m, cl_bool block, const size_t *bo, const size_t *ho, const size_t *r, size_t br, size_t bs,
                                               size_t hr, size_t hs, void *p, cl_uint n, const cl_event *l, cl_event *ev) {
  return rectTransfer(q, m, false, block, bo, ho, r, br, bs, hr, hs, p, n, l, ev);
}
API cl_int CL_API_CALL clEnqueueWriteBufferRect(cl_command_queue q, cl_mem m, cl_bool block, const size_t *bo, const size_t *ho, const size_t *r, size_t br, size_t bs,
                                                size_t hr, size_t hs, const void *p, cl_uint n, const cl_event *l, cl_event *ev) {
  return rectTransfer(q, m, true, block, bo, ho, r, br, bs, hr, hs, (void *)p, n, l, ev);
}

static cl_int copy(cl_command_queue q, cl_mem s, cl_mem d, Area sr, Area dr, std::array<size_t, 3> r, cl_uint n, const cl_event *l, cl_event *ev, cl_command_type type) {
  @autoreleasepool {
    Event e = newCommand(q, type);
    e->mems = {Ref<_cl_mem>(s), Ref<_cl_mem>(d)};
    id<MTLBuffer> sb = s->buffer, db = d->buffer;
    size_t so = s->offset + sr.offset, dof = d->offset + dr.offset;
    if (r[0] * r[1] * r[2] <= 64 << 10)
      e->direct = [=] { hostCopy((uint8_t *)db.contents + dof, dr.row, dr.slice, (uint8_t *)sb.contents + so, sr.row, sr.slice, r.data()); };
    e->encode = [=](Queue &mq, _cl_event &) -> cl_int { blitRows(mq, sb, so, sr.row, sr.slice, db, dof, dr.row, dr.slice, r.data()); return CL_SUCCESS; };
    return submit(e, n, l, ev);
  }
}
static bool sameMemory(cl_mem a, cl_mem b) { return a->buffer == b->buffer; }

API cl_int CL_API_CALL clEnqueueCopyBuffer(cl_command_queue q, cl_mem s, cl_mem d, size_t so, size_t dof, size_t size, cl_uint n, const cl_event *l, cl_event *ev) {
  if (cl_int e = checkBuffer(q, s, n, l)) return e;
  if (cl_int e = checkBuffer(q, d, n, l)) return e;
  if (!size || !inside(s, so, size) || !inside(d, dof, size)) return CL_INVALID_VALUE;
  size_t a = s->offset + so, b = d->offset + dof;
  if (sameMemory(s, d) && a < b + size && b < a + size) return CL_MEM_COPY_OVERLAP;
  return copy(q, s, d, {so, size, size}, {dof, size, size}, {size, 1, 1}, n, l, ev, CL_COMMAND_COPY_BUFFER);
}

// Whether two regions of one buffer overlap: the check in the specification's appendix.
static bool overlap(const size_t so[3], const size_t dof[3], const size_t r[3], size_t row, size_t slice) {
  size_t slice_size = (r[1] - 1) * row + r[0], block = (r[2] - 1) * slice + slice_size;
  size_t s = so[2] * slice + so[1] * row + so[0], d = dof[2] * slice + dof[1] * row + dof[0];
  if (s + block <= d || d + block <= s) return false;
  size_t sx = s % row, dx = d % row;
  if ((dx >= sx + r[0] && dx + r[0] <= sx + row) || (sx >= dx + r[0] && sx + r[0] <= dx + row)) return false;
  size_t sy = s % slice, dy = d % slice;
  if ((dy >= sy + slice_size && dy + slice_size <= sy + slice) || (sy >= dy + slice_size && sy + slice_size <= dy + slice)) return false;
  return true;
}
API cl_int CL_API_CALL clEnqueueCopyBufferRect(cl_command_queue q, cl_mem s, cl_mem d, const size_t *so, const size_t *dof, const size_t *r, size_t sr, size_t ss,
                                               size_t dr, size_t ds, cl_uint n, const cl_event *l, cl_event *ev) {
  if (cl_int e = checkBuffer(q, s, n, l)) return e;
  if (cl_int e = checkBuffer(q, d, n, l)) return e;
  Area a, b;
  if (!rect(so, r, sr, ss, a) || !rect(dof, r, dr, ds, b) || extent(a, r) > s->size || extent(b, r) > d->size) return CL_INVALID_VALUE;
  if (s == d && (a.row != b.row || a.slice != b.slice)) return CL_INVALID_VALUE;
  if (sameMemory(s, d)) {
    size_t x[3] = {s->origin + so[0], so[1], so[2]}, y[3] = {d->origin + dof[0], dof[1], dof[2]};
    if (a.row == b.row && a.slice == b.slice && overlap(x, y, r, a.row, a.slice)) return CL_MEM_COPY_OVERLAP;
  }
  return copy(q, s, d, a, b, {r[0], r[1], r[2]}, n, l, ev, CL_COMMAND_COPY_BUFFER_RECT);
}

static void fillHost(uint8_t *p, size_t size, const std::vector<uint8_t> &pat) {
  size_t k = std::min(size, pat.size());
  memcpy(p, pat.data(), k);
  for (; k < size; k *= 2) memcpy(p + k, p, std::min(k, size - k));
}
cl_int mcl::fillBuffer(cl_command_queue q, id<MTLBuffer> b, size_t at, size_t size, const void *pattern, size_t ps, const Event &e, cl_uint n, const cl_event *l, cl_event *ev) {
  std::vector<uint8_t> pat((const uint8_t *)pattern, (const uint8_t *)pattern + ps);
  auto *c = q->context.get();
  if (size <= 256 << 10) e->direct = [=] { fillHost((uint8_t *)b.contents + at, size, pat); };
  e->encode = [=](Queue &mq, _cl_event &self) -> cl_int {
    if (std::all_of(pat.begin(), pat.end(), [&](uint8_t v) { return v == pat[0]; })) {
      [mq.blitEncoder() fillBuffer:b range:NSMakeRange(at, size) value:pat[0]];
      return CL_SUCCESS;
    }
    size_t chunk = std::min<size_t>(size, 1 << 20); // a multiple of every pattern size
    id<MTLBuffer> s = c->staging(chunk);
    if (!s) return CL_OUT_OF_RESOURCES;
    fillHost((uint8_t *)s.contents, chunk, pat);
    id<MTLBlitCommandEncoder> enc = mq.blitEncoder();
    for (size_t i = 0; i < size; i += chunk) [enc copyFromBuffer:s sourceOffset:0 toBuffer:b destinationOffset:at + i size:std::min(chunk, size - i)];
    self.finish = [=] { c->recycle(s); };
    return CL_SUCCESS;
  };
  return submit(e, n, l, ev);
}
API cl_int CL_API_CALL clEnqueueFillBuffer(cl_command_queue q, cl_mem m, const void *p, size_t ps, size_t off, size_t size, cl_uint n, const cl_event *l, cl_event *ev) {
  if (cl_int e = checkBuffer(q, m, n, l)) return e;
  if (!p || !ps || ps > 128 || ps & (ps - 1) || off % ps || size % ps || !inside(m, off, size)) return CL_INVALID_VALUE;
  @autoreleasepool {
    Event e = newCommand(q, CL_COMMAND_FILL_BUFFER);
    e->mems.push_back(Ref<_cl_mem>(m));
    if (!size) return submit(e, n, l, ev);
    return fillBuffer(q, m->buffer, m->offset + off, size, p, ps, e, n, l, ev);
  }
}

// --- Mapping ---------------------------------------------------------------------------

API void *CL_API_CALL clEnqueueMapBuffer(cl_command_queue q, cl_mem m, cl_bool block, cl_map_flags f, size_t off, size_t size, cl_uint n, const cl_event *l, cl_event *ev, cl_int *err) {
  auto fail = [&](cl_int e) { if (err) *err = e; return nullptr; };
  if (cl_int e = checkBuffer(q, m, n, l)) return fail(e);
  if (!size || !inside(m, off, size) || f & ~(cl_map_flags)(CL_MAP_READ | CL_MAP_WRITE | CL_MAP_WRITE_INVALIDATE_REGION) ||
      (f & CL_MAP_WRITE_INVALIDATE_REGION && f & (CL_MAP_READ | CL_MAP_WRITE)))
    return fail(CL_INVALID_VALUE);
  if (m->flags & CL_MEM_HOST_NO_ACCESS || (f & CL_MAP_READ && m->flags & CL_MEM_HOST_WRITE_ONLY) ||
      (f & (CL_MAP_WRITE | CL_MAP_WRITE_INVALIDATE_REGION) && m->flags & CL_MEM_HOST_READ_ONLY))
    return fail(CL_INVALID_OPERATION);
  @autoreleasepool {
    Mapping map{};
    map.ptr = (m->host_ptr ? (uint8_t *)m->host_ptr : m->contents()) + off;
    map.offset = off, map.size = size, map.flags = f;
    {
      std::lock_guard lock(g_lock);
      m->maps.push_back(map);
    }
    Event e = newCommand(q, CL_COMMAND_MAP_BUFFER);
    e->mems.push_back(Ref<_cl_mem>(m));
    if (m->shadow && !(f & CL_MAP_WRITE_INVALIDATE_REGION)) {
      uint8_t *src = m->contents() + off;
      e->finish = [=] { copyMemory(map.ptr, src, size); };
      e->hold = true;
    }
    cl_int r = submit(e, n, l, ev, block ? Block::Done : Block::No);
    if (r) return fail(r);
    if (err) *err = CL_SUCCESS;
    return map.ptr;
  }
}

API cl_int CL_API_CALL clEnqueueUnmapMemObject(cl_command_queue q, cl_mem m, void *p, cl_uint n, const cl_event *l, cl_event *ev) {
  if (!hostQueue(q)) return CL_INVALID_COMMAND_QUEUE;
  if (!valid(m)) return CL_INVALID_MEM_OBJECT;
  if (m->context.get() != q->context.get()) return CL_INVALID_CONTEXT;
  if (cl_int e = checkWaitList(q->context.get(), n, l)) return e;
  @autoreleasepool {
    Mapping map;
    {
      std::lock_guard lock(g_lock);
      auto i = std::find_if(m->maps.begin(), m->maps.end(), [&](auto &x) { return x.ptr == p; });
      if (i == m->maps.end()) return CL_INVALID_VALUE;
      map = *i;
      m->maps.erase(i);
    }
    if (m->isImage()) return unmapImage(q, m, map, n, l, ev);
    Event e = newCommand(q, CL_COMMAND_UNMAP_MEM_OBJECT);
    e->mems.push_back(Ref<_cl_mem>(m));
    if (m->shadow && map.flags & (CL_MAP_WRITE | CL_MAP_WRITE_INVALIDATE_REGION)) {
      uint8_t *dst = m->contents() + map.offset;
      e->finish = [=] { copyMemory(dst, map.ptr, map.size); };
      e->hold = true;
    }
    return submit(e, n, l, ev);
  }
}

API cl_int CL_API_CALL clEnqueueMigrateMemObjects(cl_command_queue q, cl_uint c, const cl_mem *m, cl_mem_migration_flags f, cl_uint n, const cl_event *l, cl_event *ev) {
  if (!hostQueue(q)) return CL_INVALID_COMMAND_QUEUE;
  if (!c || !m || f & ~(cl_mem_migration_flags)(CL_MIGRATE_MEM_OBJECT_HOST | CL_MIGRATE_MEM_OBJECT_CONTENT_UNDEFINED)) return CL_INVALID_VALUE;
  for (cl_uint i = 0; i < c; i++) {
    if (!valid(m[i])) return CL_INVALID_MEM_OBJECT;
    if (m[i]->context.get() != q->context.get()) return CL_INVALID_CONTEXT;
  }
  if (cl_int e = checkWaitList(q->context.get(), n, l)) return e;
  @autoreleasepool { return submit(newCommand(q, CL_COMMAND_MIGRATE_MEM_OBJECTS), n, l, ev); }
}

// A pipe is a buffer that only kernels use: a header of 64 bytes (read and write counts, the
// number of packets and their size), then the packets, as kernellib/pipe.cl has them.
API cl_mem CL_API_CALL clCreatePipe(cl_context c, cl_mem_flags flags, cl_uint packet_size, cl_uint packets, const cl_pipe_properties *props, cl_int *err) {
  auto fail = [&](cl_int e) { if (err) *err = e; return nullptr; };
  if (!valid(c)) return fail(CL_INVALID_CONTEXT);
  if (flags & ~(cl_mem_flags)(CL_MEM_READ_WRITE | CL_MEM_HOST_NO_ACCESS) || (props && *props)) return fail(CL_INVALID_VALUE);
  if (!packet_size || packet_size > kPipeMaxPacket || !packets) return fail(CL_INVALID_PIPE_SIZE);
  size_t size = 64 + (size_t)packet_size * packets;
  if (size > c->devices[0]->max_alloc) return fail(CL_INVALID_PIPE_SIZE);
  cl_mem m = makeBuffer(c, nullptr, CL_MEM_READ_WRITE, size, nullptr, err);
  if (!m) return nullptr;
  m->type = CL_MEM_OBJECT_PIPE;
  m->flags = flags ? flags : CL_MEM_READ_WRITE | CL_MEM_HOST_NO_ACCESS;
  m->packet_size = packet_size, m->packets = packets;
  if (props) m->properties = {0};
  uint32_t header[16] = {0, 0, packets, packet_size};
  memcpy(m->contents(), header, sizeof header);
  return m;
}
API cl_int CL_API_CALL clGetPipeInfo(cl_mem m, cl_pipe_info p, size_t size, void *value, size_t *ret) {
  if (!valid(m) || m->type != CL_MEM_OBJECT_PIPE) return CL_INVALID_MEM_OBJECT;
  Info i{size, value, ret};
  switch (p) {
  case CL_PIPE_PACKET_SIZE: return i.put<cl_uint>(m->packet_size);
  case CL_PIPE_MAX_PACKETS: return i.put<cl_uint>(m->packets);
  case CL_PIPE_PROPERTIES: return i.list(m->properties);
  }
  return CL_INVALID_VALUE;
}
