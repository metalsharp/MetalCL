// Contexts, and the memory the GPU may reach.
#include "objects.h"
#include <cmath>

using namespace mcl;

_cl_context::~_cl_context() {
  for (auto i = destructors.rbegin(); i != destructors.rend(); ++i) i->first(this, i->second);
  freeAllSvm();
  unshareGl(this);
}

// What the GPU may reach is given to each command buffer, in residency sets that never change
// once they are made: when another process runs the GPU out of memory, the writes to what a
// set holds can be lost if that set has changed (docs/decisions/0005). Making a set takes
// time for each allocation in it, so there are two: `recent` is made again for every batch
// that needs something new, and what it holds moves to `settled` when there is much of it.
void _cl_context::track(id<MTLAllocation> a) {
  std::lock_guard l(residency_lock);
  resident[a] = true, young.insert(a);
  recent = nil;
}
void _cl_context::untrack(id<MTLAllocation> a) {
  std::lock_guard l(residency_lock);
  resident.erase(a);
  if (young.erase(a)) {
    recent_removed += a.allocatedSize;
    if (recent_removed >= kKeepRemoved) recent = nil;
  } else if ((settled_removed += a.allocatedSize) >= kKeepRemoved) {
    settled = nil;
  }
}
// The sets keep what they held, and so its memory, until they go.
void _cl_context::trimResidency() {
  std::lock_guard l(residency_lock);
  if (recent_removed) recent = nil;
}
Residency _cl_context::residency() {
  std::lock_guard l(residency_lock);
  auto make = [&](auto &&fill) {
    NSError *e = nil;
    id<MTLResidencySet> s = [mtl() newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&e];
    if (!s) logf("no residency set: %s", e.description.UTF8String);
    fill(s);
    [s commit];
    return s;
  };
  if (!recent && young.size() > std::max<size_t>(64, std::sqrt(resident.size()))) {
    for (id<MTLAllocation> a : young) resident[a] = false;
    young.clear();
    settled = nil;
  }
  if (!settled) {
    settled_removed = 0;
    settled = make([&](id<MTLResidencySet> s) { for (auto &[a, is_young] : resident) if (!is_young) [s addAllocation:a]; });
  }
  if (!recent) {
    recent_removed = 0;
    recent = make([&](id<MTLResidencySet> s) { for (id<MTLAllocation> a : young) [s addAllocation:a]; });
  }
  return {settled, recent};
}

// Staging buffers come in powers of two, and a few are kept.
// `visible` ones go to the program; in a 32-bit one they are not pooled, for address space.
id<MTLBuffer> _cl_context::staging(size_t size, bool visible) {
  if (visible && g_client.alloc) {
    id<MTLBuffer> b = visibleBuffer(mtl(), size);
    if (b) track(b);
    return b;
  }
  size = std::max<size_t>(size, 4096);
  size = size <= (64 << 20) ? size_t(1) << (64 - __builtin_clzll(size - 1)) : (size + 0xffff) & ~size_t(0xffff);
  {
    std::lock_guard l(pool_lock);
    auto i = pool.find(size);
    if (i != pool.end()) {
      id<MTLBuffer> b = i->second;
      pool.erase(i), pool_bytes -= size;
      return b;
    }
  }
  id<MTLBuffer> b = [mtl() newBufferWithLength:size options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
  if (b) track(b);
  return b;
}
void _cl_context::recycle(id<MTLBuffer> b) {
  if (g_client.alloc && (uintptr_t)b.contents >> 32 == 0) return untrack(b);
  std::lock_guard l(pool_lock);
  if (pool_bytes + b.length > (256 << 20)) return untrack(b);
  pool.insert({b.length, b}), pool_bytes += b.length;
}

static cl_context makeContext(const cl_context_properties *props, std::vector<cl_device_id> devices,
                              void(CL_CALLBACK *notify)(const char *, const void *, size_t, void *), void *data, cl_int *err) {
  auto fail = [&](cl_int e) { if (err) *err = e; return nullptr; };
  if (!notify && data) return fail(CL_INVALID_VALUE);
  std::vector<cl_context_properties> list;
  std::set<cl_context_properties> seen;
  cl_context_properties gl = 0;
  bool sharing = false;
  const cl_context_properties *d3d = nullptr;
  int apis = 0;
  for (auto *p = props; p; p += 2) {
    list.push_back(*p);
    if (!*p) break;
    list.push_back(p[1]);
    if (!seen.insert(*p).second) return fail(CL_INVALID_PROPERTY);
    if (*p == CL_CONTEXT_PLATFORM) {
      if (!valid((cl_platform_id)p[1])) return fail(CL_INVALID_PLATFORM);
    } else if (*p == CL_CONTEXT_INTEROP_USER_SYNC) {
      if (p[1] != CL_TRUE && p[1] != CL_FALSE) return fail(CL_INVALID_PROPERTY);
    } else if (*p == CL_GL_CONTEXT_KHR) {
      gl = p[1];
      apis += gl != 0;
    } else if (*p == CL_WGL_HDC_KHR) {
      sharing = p[1];
    } else if (g_client.direct3d && (*p == CL_CONTEXT_D3D10_DEVICE_KHR || *p == CL_CONTEXT_D3D11_DEVICE_KHR)) {
      d3d = p;
      apis++;
    } else {
      return fail(CL_INVALID_PROPERTY);
    }
  }
  if (sharing && !gl) return fail(CL_INVALID_GL_SHAREGROUP_REFERENCE_KHR);
  if (apis > 1) return fail(CL_INVALID_OPERATION);
  auto *c = new _cl_context;
  c->devices = std::move(devices);
  c->properties = std::move(list);
  c->notify = notify, c->notify_data = data;
  if (gl)
    if (cl_int e = shareGl(c, gl)) return delete c, fail(e);
  if (d3d)
    if (cl_int e = shareDirect3D(c, *d3d, d3d[1])) return delete c, fail(e);
  @autoreleasepool {
    c->track(c->devices[0]->samplers);
  }
  if (err) *err = CL_SUCCESS;
  return c;
}

API cl_context CL_API_CALL clCreateContext(const cl_context_properties *p, cl_uint n, const cl_device_id *d,
                                           void(CL_CALLBACK *notify)(const char *, const void *, size_t, void *), void *data, cl_int *err) {
  if (!n || !d) { if (err) *err = CL_INVALID_VALUE; return nullptr; }
  std::vector<cl_device_id> v;
  for (cl_uint i = 0; i < n; i++) {
    if (!valid(d[i])) { if (err) *err = CL_INVALID_DEVICE; return nullptr; }
    if (std::find(v.begin(), v.end(), d[i]) == v.end()) v.push_back(d[i]);
  }
  return makeContext(p, std::move(v), notify, data, err);
}
API cl_context CL_API_CALL clCreateContextFromType(const cl_context_properties *p, cl_device_type type,
                                                   void(CL_CALLBACK *notify)(const char *, const void *, size_t, void *), void *data, cl_int *err) {
  cl_device_id d;
  cl_uint n = 0;
  cl_int e = clGetDeviceIDs(nullptr, type, 1, &d, &n);
  if (e) { if (err) *err = e; return nullptr; }
  return makeContext(p, {d}, notify, data, err);
}
API cl_int CL_API_CALL clRetainContext(cl_context c) { return retainApi(c, CL_INVALID_CONTEXT); }
API cl_int CL_API_CALL clReleaseContext(cl_context c) { return releaseApi(c, CL_INVALID_CONTEXT); }
API cl_int CL_API_CALL clGetContextInfo(cl_context c, cl_context_info p, size_t size, void *value, size_t *ret) {
  if (!valid(c)) return CL_INVALID_CONTEXT;
  Info i{size, value, ret};
  switch (p) {
  case CL_CONTEXT_REFERENCE_COUNT: return i.put<cl_uint>(c->api_refs);
  case CL_CONTEXT_NUM_DEVICES: return i.put<cl_uint>(c->devices.size());
  case CL_CONTEXT_DEVICES: return i.list(c->devices);
  case CL_CONTEXT_PROPERTIES: return i.list(c->properties);
  case CL_CONTEXT_D3D10_PREFER_SHARED_RESOURCES_KHR: case CL_CONTEXT_D3D11_PREFER_SHARED_RESOURCES_KHR:
    if (g_client.direct3d) return i.put<cl_bool>(CL_FALSE);
    break;
  }
  return CL_INVALID_VALUE;
}
API cl_int CL_API_CALL clSetContextDestructorCallback(cl_context c, void(CL_CALLBACK *fn)(cl_context, void *), void *data) {
  if (!valid(c)) return CL_INVALID_CONTEXT;
  if (!fn) return CL_INVALID_VALUE;
  std::lock_guard l(g_lock);
  c->destructors.push_back({fn, data});
  return CL_SUCCESS;
}

// --- Samplers --------------------------------------------------------------------------

struct MipSampling {
  cl_filter_mode filter = CL_FILTER_NEAREST;
  float min = 0, max = MAXFLOAT;
};

// cl_khr_mipmap_image's settings, in the sampler's bits above the CLK_* ones
// (kernellib/image_common.h): the mip filter, and the range of levels of detail in 1/256ths.
static uint32_t mipBits(const MipSampling &m) {
  auto fixed = [](float v) { return (uint32_t)std::min(std::max(v, 0.0f) * 256.0f, 4095.0f); };
  uint32_t bits = (m.filter == CL_FILTER_LINEAR ? 0x40 : 0) | fixed(m.min) << 8;
  if (m.max < 4095.0f / 256.0f) bits |= (0xfff - fixed(m.max)) << 20;
  return bits;
}

static cl_sampler makeSampler(cl_context c, cl_bool norm, cl_addressing_mode a, cl_filter_mode f, std::vector<cl_sampler_properties> list, cl_int *err,
                              MipSampling mip = {}) {
  auto fail = [&](cl_int e) { if (err) *err = e; return nullptr; };
  if (!valid(c)) return fail(CL_INVALID_CONTEXT);
  if ((norm != CL_TRUE && norm != CL_FALSE) || a < CL_ADDRESS_NONE || a > CL_ADDRESS_MIRRORED_REPEAT || (f != CL_FILTER_NEAREST && f != CL_FILTER_LINEAR) ||
      (mip.filter != CL_FILTER_NEAREST && mip.filter != CL_FILTER_LINEAR) || !(mip.min <= mip.max))
    return fail(CL_INVALID_VALUE);
  if (!norm && (a == CL_ADDRESS_REPEAT || a == CL_ADDRESS_MIRRORED_REPEAT)) return fail(CL_INVALID_VALUE);
  auto *s = new _cl_sampler;
  s->context = Ref<_cl_context>(c);
  s->normalized = norm, s->addressing = a, s->filter = f;
  s->properties = std::move(list);
  s->mip_filter = mip.filter, s->lod_min = mip.min, s->lod_max = mip.max;
  static const uint32_t modes[] = {0, 2, 4, 6, 8}; // none, edge, clamp, repeat, mirrored
  s->bits = modes[a - CL_ADDRESS_NONE] | (norm ? 1 : 0) | (f == CL_FILTER_NEAREST ? 0x10 : 0x20) | mipBits(mip);
  if (err) *err = CL_SUCCESS;
  return s;
}
API cl_sampler CL_API_CALL clCreateSampler(cl_context c, cl_bool n, cl_addressing_mode a, cl_filter_mode f, cl_int *err) { return makeSampler(c, n, a, f, {}, err); }
API cl_sampler CL_API_CALL clCreateSamplerWithProperties(cl_context c, const cl_sampler_properties *p, cl_int *err) {
  cl_bool norm = CL_TRUE;
  cl_addressing_mode a = CL_ADDRESS_CLAMP;
  cl_filter_mode f = CL_FILTER_NEAREST;
  MipSampling mip;
  // A float property holds the float's bits.
  auto real = [](cl_sampler_properties v) { float x; uint32_t u = (uint32_t)v; memcpy(&x, &u, 4); return x; };
  std::vector<cl_sampler_properties> list;
  std::set<cl_sampler_properties> seen;
  for (; p; p += 2) {
    list.push_back(*p);
    if (!*p) break;
    list.push_back(p[1]);
    bool ok = seen.insert(*p).second;
    if (*p == CL_SAMPLER_NORMALIZED_COORDS) norm = p[1];
    else if (*p == CL_SAMPLER_ADDRESSING_MODE) a = p[1];
    else if (*p == CL_SAMPLER_FILTER_MODE) f = p[1];
    else if (*p == CL_SAMPLER_MIP_FILTER_MODE_KHR) mip.filter = p[1];
    else if (*p == CL_SAMPLER_LOD_MIN_KHR) mip.min = real(p[1]);
    else if (*p == CL_SAMPLER_LOD_MAX_KHR) mip.max = real(p[1]);
    else ok = false;
    if (!ok) { if (err) *err = CL_INVALID_VALUE; return nullptr; }
  }
  return makeSampler(c, norm, a, f, std::move(list), err, mip);
}
API cl_int CL_API_CALL clRetainSampler(cl_sampler s) { return retainApi(s, CL_INVALID_SAMPLER); }
API cl_int CL_API_CALL clReleaseSampler(cl_sampler s) { return releaseApi(s, CL_INVALID_SAMPLER); }
API cl_int CL_API_CALL clGetSamplerInfo(cl_sampler s, cl_sampler_info p, size_t size, void *value, size_t *ret) {
  if (!valid(s)) return CL_INVALID_SAMPLER;
  Info i{size, value, ret};
  switch (p) {
  case CL_SAMPLER_REFERENCE_COUNT: return i.put<cl_uint>(s->api_refs);
  case CL_SAMPLER_CONTEXT: return i.put<cl_context>(s->context.get());
  case CL_SAMPLER_NORMALIZED_COORDS: return i.put(s->normalized);
  case CL_SAMPLER_ADDRESSING_MODE: return i.put(s->addressing);
  case CL_SAMPLER_FILTER_MODE: return i.put(s->filter);
  case CL_SAMPLER_PROPERTIES: return i.list(s->properties);
  case CL_SAMPLER_MIP_FILTER_MODE_KHR: return i.put(s->mip_filter);
  case CL_SAMPLER_LOD_MIN_KHR: return i.put<cl_float>(s->lod_min);
  case CL_SAMPLER_LOD_MAX_KHR: return i.put<cl_float>(s->lod_max);
  }
  return CL_INVALID_VALUE;
}
