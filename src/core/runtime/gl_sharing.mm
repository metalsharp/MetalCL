// cl_khr_gl_sharing with WineMetalGL. Its library, when the program uses it, is in this
// process and on the same Metal device, so an OpenCL memory object uses the Metal buffer or
// texture of the OpenGL object itself. WineMetalGL keeps that storage in place, and makes
// OpenGL wait for what OpenCL was given back late (winemetalgl/driver.h, "Objects shared
// with OpenCL").
#include "objects.h"
#include <dlfcn.h>
#include <mach-o/dyld.h>

using namespace mcl;

namespace {

// From winemetalgl/driver.h.
struct SharedInfo {
  void *storage;
  unsigned long long offset, size;
  unsigned target, internal_format, level, levels, slice, width, height, depth;
};
enum { kBuffer = 0x8892, kRenderbuffer = 0x8D41 };
enum { kNoObject = 1, kBadTarget, kBadLevel, kBadFormat, kMultisample, kNoContext };
enum : cl_GLenum { // OpenGL's
  kTexture1D = 0x0DE0, kTexture2D = 0x0DE1, kTexture3D = 0x806F, kRectangle = 0x84F5, kCubeFace = 0x8515, kCubeFaceLast = 0x851A,
  kTexture1DArray = 0x8C18, kTexture2DArray = 0x8C1A, kTextureBuffer = 0x8C2A
};

struct Driver {
  void *(*group_of)(void *context);
  void (*group_release)(void *group);
  void *(*create)(void *group, unsigned target, unsigned name, int level, SharedInfo *info, int *error);
  void (*release)(void *object);
  int (*acquire)(void *const *objects, unsigned n);
  unsigned long long (*give_back)(void *const *objects, unsigned n);
  void (*finished)(void *group, unsigned long long ticket);
};

// WineMetalGL's library, once the program has loaded it. This one never loads it.
const Driver *driver() {
  static std::mutex lock;
  static Driver d;
  static const Driver *found;
  static uint32_t seen;
  std::lock_guard l(lock);
  uint32_t n = _dyld_image_count();
  if (found || n == seen) return found;
  seen = n;
  for (uint32_t i = 0; i < n; i++) {
    const char *path = _dyld_get_image_name(i), *name = path ? strrchr(path, '/') : nullptr;
    if (!name || strcmp(name, "/libwinemetalgl.dylib")) continue;
    void *lib = dlopen(path, RTLD_LAZY | RTLD_NOLOAD);
    if (!lib) continue;
    auto get = [&](auto &f, const char *symbol) { return (f = (std::remove_reference_t<decltype(f)>)dlsym(lib, symbol)) != nullptr; };
    if (get(d.group_of, "wmgl_share_group_of") && get(d.group_release, "wmgl_share_group_release") && get(d.create, "wmgl_shared_create") &&
        get(d.release, "wmgl_shared_release") && get(d.acquire, "wmgl_shared_acquire") && get(d.give_back, "wmgl_shared_return") &&
        get(d.finished, "wmgl_shared_finished"))
      return found = &d;
    logf("%s is too old to share objects with OpenCL", path);
  }
  return nullptr;
}

void *groupOf(cl_context_properties context) {
  const Driver *d = driver();
  if (!d || !context) return nullptr;
  return g_client.gl_share_group ? g_client.gl_share_group((size_t)context) : d->group_of((void *)context);
}

cl_int errorFor(int e) {
  switch (e) {
  case kBadLevel: return CL_INVALID_MIP_LEVEL;
  case kBadFormat: return CL_INVALID_IMAGE_FORMAT_DESCRIPTOR;
  case kMultisample: case kNoContext: return CL_INVALID_OPERATION;
  default: return CL_INVALID_GL_OBJECT;
  }
}

// The memory objects of one storage may be several, and the residency set counts it once.
void keepResident(cl_context c, id<MTLResource> r, int by) {
  std::lock_guard l(c->gl_lock);
  int &n = c->gl_resident[(__bridge void *)r];
  if (!n) c->track(r);
  if (n += by) return;
  c->untrack(r);
  c->gl_resident.erase((__bridge void *)r);
}

std::unique_ptr<GlObject> open(cl_context c, cl_GLenum target, cl_GLuint name, cl_GLint level, SharedInfo &info, cl_int &err) {
  int e = 0;
  void *o = driver()->create(c->gl_group, target, name, level, &info, &e);
  if (!o) return err = errorFor(e), nullptr;
  auto g = std::make_unique<GlObject>();
  g->context = Ref<_cl_context>(c);
  g->object = o, g->storage = (__bridge id<MTLResource>)info.storage;
  g->name = name, g->target = target, g->level = level;
  keepResident(c, g->storage, 1);
  return g;
}

cl_int checkFlags(cl_mem_flags &f) {
  const cl_mem_flags rw = CL_MEM_READ_WRITE | CL_MEM_READ_ONLY | CL_MEM_WRITE_ONLY;
  if (f & ~rw || __builtin_popcountll(f) > 1) return CL_INVALID_VALUE;
  if (!f) f = CL_MEM_READ_WRITE;
  return CL_SUCCESS;
}

cl_mem bufferOver(cl_context c, cl_mem_flags flags, const SharedInfo &info) {
  auto *m = new _cl_mem;
  m->context = Ref<_cl_context>(c);
  m->flags = flags, m->size = info.size, m->offset = info.offset;
  m->buffer = (__bridge id<MTLBuffer>)info.storage;
  return m;
}

// A buffer texture's format, from OpenGL's sized one.
cl_image_format bufferFormat(unsigned gl) {
  static const struct { unsigned gl; cl_image_format cl; } formats[] = {
      {0x8229, {CL_R, CL_UNORM_INT8}}, {0x822A, {CL_R, CL_UNORM_INT16}}, {0x822D, {CL_R, CL_HALF_FLOAT}}, {0x822E, {CL_R, CL_FLOAT}},
      {0x8231, {CL_R, CL_SIGNED_INT8}}, {0x8232, {CL_R, CL_UNSIGNED_INT8}}, {0x8233, {CL_R, CL_SIGNED_INT16}}, {0x8234, {CL_R, CL_UNSIGNED_INT16}},
      {0x8235, {CL_R, CL_SIGNED_INT32}}, {0x8236, {CL_R, CL_UNSIGNED_INT32}},
      {0x822B, {CL_RG, CL_UNORM_INT8}}, {0x822C, {CL_RG, CL_UNORM_INT16}}, {0x822F, {CL_RG, CL_HALF_FLOAT}}, {0x8230, {CL_RG, CL_FLOAT}},
      {0x8237, {CL_RG, CL_SIGNED_INT8}}, {0x8238, {CL_RG, CL_UNSIGNED_INT8}}, {0x8239, {CL_RG, CL_SIGNED_INT16}}, {0x823A, {CL_RG, CL_UNSIGNED_INT16}},
      {0x823B, {CL_RG, CL_SIGNED_INT32}}, {0x823C, {CL_RG, CL_UNSIGNED_INT32}},
      {0x8058, {CL_RGBA, CL_UNORM_INT8}}, {0x805B, {CL_RGBA, CL_UNORM_INT16}}, {0x881A, {CL_RGBA, CL_HALF_FLOAT}}, {0x8814, {CL_RGBA, CL_FLOAT}},
      {0x8D8E, {CL_RGBA, CL_SIGNED_INT8}}, {0x8D7C, {CL_RGBA, CL_UNSIGNED_INT8}}, {0x8D88, {CL_RGBA, CL_SIGNED_INT16}}, {0x8D76, {CL_RGBA, CL_UNSIGNED_INT16}},
      {0x8D82, {CL_RGBA, CL_SIGNED_INT32}}, {0x8D70, {CL_RGBA, CL_UNSIGNED_INT32}}};
  for (auto &f : formats)
    if (f.gl == gl) return f.cl;
  return {};
}

cl_mem fromTexture(cl_context c, cl_mem_flags flags, cl_GLenum target, cl_GLint level, cl_GLuint name, cl_int *err) {
  auto fail = [&](cl_int e) { if (err) *err = e; return nullptr; };
  if (!valid(c) || !c->gl_group) return fail(CL_INVALID_CONTEXT);
  if (cl_int e = checkFlags(flags)) return fail(e);
  cl_image_desc d{};
  cl_gl_object_type type;
  switch (target) {
  case kTexture1D: type = CL_GL_OBJECT_TEXTURE1D, d.image_type = CL_MEM_OBJECT_IMAGE1D; break;
  case kTexture1DArray: type = CL_GL_OBJECT_TEXTURE1D_ARRAY, d.image_type = CL_MEM_OBJECT_IMAGE1D_ARRAY; break;
  case kTexture2DArray: type = CL_GL_OBJECT_TEXTURE2D_ARRAY, d.image_type = CL_MEM_OBJECT_IMAGE2D_ARRAY; break;
  case kTexture3D: type = CL_GL_OBJECT_TEXTURE3D, d.image_type = CL_MEM_OBJECT_IMAGE3D; break;
  case kTextureBuffer: type = CL_GL_OBJECT_TEXTURE_BUFFER, d.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER; break;
  case kRenderbuffer: type = CL_GL_OBJECT_RENDERBUFFER, d.image_type = CL_MEM_OBJECT_IMAGE2D; break;
  default:
    if (target != kTexture2D && target != kRectangle && (target < kCubeFace || target > kCubeFaceLast)) return fail(CL_INVALID_VALUE);
    type = CL_GL_OBJECT_TEXTURE2D, d.image_type = CL_MEM_OBJECT_IMAGE2D;
  }
  @autoreleasepool {
    SharedInfo info;
    cl_int e = CL_SUCCESS;
    const bool all = level < 0; // cl_khr_mipmap_image: every level
    auto g = open(c, target, name, all ? 0 : level, info, e);
    if (!g) return fail(e);
    g->type = type, g->level = level;
    cl_mem m;
    if (target == kTextureBuffer) {
      auto b = Ref<_cl_mem>::adopt(bufferOver(c, flags, info));
      cl_image_format f = bufferFormat(info.internal_format);
      size_t pixel = 0;
      if (!pixelFormat(f, &pixel)) return fail(CL_INVALID_IMAGE_FORMAT_DESCRIPTOR);
      d.image_width = info.size / pixel, d.mem_object = b.get();
      m = clCreateImage(c, flags, &f, &d, nullptr, &e);
    } else {
      auto t = (__bridge id<MTLTexture>)info.storage;
      d.image_width = info.width;
      d.num_mip_levels = all && info.levels > 1 ? info.levels : 0;
      MTLTextureType shape = MTLTextureType2D;
      NSRange slices = NSMakeRange(info.slice, 1);
      switch (d.image_type) {
      case CL_MEM_OBJECT_IMAGE2D: d.image_height = info.height; break;
      case CL_MEM_OBJECT_IMAGE3D: shape = MTLTextureType3D, d.image_height = info.height, d.image_depth = info.depth; break;
      case CL_MEM_OBJECT_IMAGE1D_ARRAY: shape = MTLTextureType2DArray, slices.length = d.image_array_size = info.height; break;
      case CL_MEM_OBJECT_IMAGE2D_ARRAY:
        shape = MTLTextureType2DArray, d.image_height = info.height, slices.length = d.image_array_size = info.depth;
        break;
      }
      t = [t newTextureViewWithPixelFormat:t.pixelFormat textureType:shape levels:NSMakeRange(info.level, all ? info.levels : 1) slices:slices];
      m = t ? imageFromTexture(c, flags, t, d, &e) : (e = CL_INVALID_GL_OBJECT, nullptr);
    }
    if (!m) return fail(e);
    m->gl = std::move(g);
    if (err) *err = CL_SUCCESS;
    return m;
  }
}

} // namespace

namespace mcl {

GlObject::~GlObject() {
  if (!object) return;
  keepResident(context.get(), storage, -1);
  driver()->release(object);
}

bool offersGlSharing() { return driver() != nullptr; }
cl_int shareGl(cl_context c, cl_context_properties context) {
  c->gl_group = groupOf(context);
  return c->gl_group ? CL_SUCCESS : CL_INVALID_GL_SHAREGROUP_REFERENCE_KHR;
}
void unshareGl(cl_context c) {
  if (void *g = std::exchange(c->gl_group, nullptr)) driver()->group_release(g);
}

} // namespace mcl

API cl_mem CL_API_CALL clCreateFromGLBuffer(cl_context c, cl_mem_flags flags, cl_GLuint name, cl_int *err) {
  auto fail = [&](cl_int e) { if (err) *err = e; return nullptr; };
  if (!valid(c) || !c->gl_group) return fail(CL_INVALID_CONTEXT);
  if (cl_int e = checkFlags(flags)) return fail(e);
  @autoreleasepool {
    SharedInfo info;
    cl_int e;
    auto g = open(c, kBuffer, name, 0, info, e);
    if (!g) return fail(e);
    g->type = CL_GL_OBJECT_BUFFER;
    cl_mem m = bufferOver(c, flags, info);
    m->gl = std::move(g);
    if (err) *err = CL_SUCCESS;
    return m;
  }
}
API cl_mem CL_API_CALL clCreateFromGLTexture(cl_context c, cl_mem_flags f, cl_GLenum target, cl_GLint level, cl_GLuint name, cl_int *err) {
  return fromTexture(c, f, target == kRenderbuffer ? 0 : target, level, name, err);
}
API cl_mem CL_API_CALL clCreateFromGLTexture2D(cl_context c, cl_mem_flags f, cl_GLenum target, cl_GLint level, cl_GLuint name, cl_int *err) {
  bool flat = target == kTexture2D || target == kRectangle || (target >= kCubeFace && target <= kCubeFaceLast);
  return fromTexture(c, f, flat ? target : 0, level, name, err);
}
API cl_mem CL_API_CALL clCreateFromGLTexture3D(cl_context c, cl_mem_flags f, cl_GLenum target, cl_GLint level, cl_GLuint name, cl_int *err) {
  return fromTexture(c, f, target == kTexture3D ? target : 0, level, name, err);
}
API cl_mem CL_API_CALL clCreateFromGLRenderbuffer(cl_context c, cl_mem_flags f, cl_GLuint name, cl_int *err) {
  return fromTexture(c, f, kRenderbuffer, 0, name, err);
}

API cl_int CL_API_CALL clGetGLObjectInfo(cl_mem m, cl_gl_object_type *type, cl_GLuint *name) {
  if (!valid(m)) return CL_INVALID_MEM_OBJECT;
  if (!m->gl) return CL_INVALID_GL_OBJECT;
  if (type) *type = m->gl->type;
  if (name) *name = m->gl->name;
  return CL_SUCCESS;
}
API cl_int CL_API_CALL clGetGLTextureInfo(cl_mem m, cl_gl_texture_info p, size_t size, void *value, size_t *ret) {
  if (!valid(m)) return CL_INVALID_MEM_OBJECT;
  if (!m->gl || m->gl->type == CL_GL_OBJECT_BUFFER) return CL_INVALID_GL_OBJECT;
  Info i{size, value, ret};
  switch (p) {
  case CL_GL_TEXTURE_TARGET: return i.put(m->gl->target);
  case CL_GL_MIPMAP_LEVEL: return i.put(m->gl->level);
  }
  return CL_INVALID_VALUE;
}

API cl_int CL_API_CALL clGetGLContextInfoKHR(const cl_context_properties *props, cl_gl_context_info p, size_t size, void *value, size_t *ret) {
  cl_context_properties context = 0;
  for (auto *q = props; q && *q; q += 2) {
    if (*q == CL_GL_CONTEXT_KHR) context = q[1];
    else if (*q == CL_CONTEXT_PLATFORM && !valid((cl_platform_id)q[1])) return CL_INVALID_PLATFORM;
  }
  void *g = groupOf(context);
  if (!g) return CL_INVALID_GL_SHAREGROUP_REFERENCE_KHR;
  driver()->group_release(g);
  Info i{size, value, ret};
  cl_device_id d = platform()->devices[0];
  switch (p) {
  case CL_CURRENT_DEVICE_FOR_GL_CONTEXT_KHR: return i.put(d);
  case CL_DEVICES_FOR_GL_CONTEXT_KHR: return i.list(std::vector<cl_device_id>{d});
  }
  return CL_INVALID_VALUE;
}

// Acquiring waits until OpenGL's work is done, releasing has OpenGL wait for OpenCL's.
static cl_int handOver(cl_command_queue q, cl_command_type type, cl_uint count, const cl_mem *mems, cl_uint n, const cl_event *l, cl_event *ev) {
  if (!hostQueue(q)) return CL_INVALID_COMMAND_QUEUE;
  cl_context c = q->context.get();
  if (!c->gl_group) return CL_INVALID_CONTEXT;
  if (!count != !mems) return CL_INVALID_VALUE;
  std::vector<void *> objects;
  for (cl_uint i = 0; i < count; i++) {
    if (!valid(mems[i])) return CL_INVALID_MEM_OBJECT;
    if (mems[i]->context.get() != c) return CL_INVALID_CONTEXT;
    if (!mems[i]->gl) return CL_INVALID_GL_OBJECT;
    objects.push_back(mems[i]->gl->object);
  }
  if (cl_int e = checkWaitList(c, n, l)) return e;
  @autoreleasepool {
    const Driver *d = driver();
    Event e = newCommand(q, type);
    for (cl_uint i = 0; i < count; i++) e->mems.push_back(Ref<_cl_mem>(mems[i]));
    if (type == CL_COMMAND_ACQUIRE_GL_OBJECTS) {
      if (!d->acquire(objects.data(), count)) return CL_INVALID_GL_OBJECT; // specified anew since
      return submit(e, n, l, ev);
    }
    if (count) {
      // `keep` ends with the command, however it ends. The context outlives its commands.
      auto *ticket = new unsigned long long(d->give_back(objects.data(), count));
      e->keep.push_back(std::shared_ptr<void>(ticket, [=, group = c->gl_group](void *) { d->finished(group, *ticket), delete ticket; }));
    }
    cl_int r = submit(e, n, l, ev);
    flush(q); // OpenGL may be waiting already
    return r;
  }
}
API cl_int CL_API_CALL clEnqueueAcquireGLObjects(cl_command_queue q, cl_uint count, const cl_mem *mems, cl_uint n, const cl_event *l, cl_event *ev) {
  return handOver(q, CL_COMMAND_ACQUIRE_GL_OBJECTS, count, mems, n, l, ev);
}
API cl_int CL_API_CALL clEnqueueReleaseGLObjects(cl_command_queue q, cl_uint count, const cl_mem *mems, cl_uint n, const cl_event *l, cl_event *ev) {
  return handOver(q, CL_COMMAND_RELEASE_GL_OBJECTS, count, mems, n, l, ev);
}
