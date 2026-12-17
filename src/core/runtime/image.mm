// Images. 1D images are 2D textures of height 1, and 1D arrays 2D arrays of height 1. Images
// made from a buffer are linear textures over its memory, and their transfers are buffer
// transfers. The kernel reaches an image through its mcl::ImageDescriptor.
#include "objects.h"

using namespace mcl;

namespace mcl {

struct Format {
  cl_image_format cl;
  MTLPixelFormat mtl;
  size_t size;
  bool write, read_write; // Metal's tier 2 list has the formats a kernel may read and write
};
static const Format kFormats[] = {
#define F(o, t, m, s, rw) {{CL_##o, CL_##t}, MTLPixelFormat##m, s, true, rw}
    F(R, UNORM_INT8, R8Unorm, 1, true), F(R, SNORM_INT8, R8Snorm, 1, false), F(R, UNSIGNED_INT8, R8Uint, 1, true), F(R, SIGNED_INT8, R8Sint, 1, true),
    F(R, UNORM_INT16, R16Unorm, 2, false), F(R, SNORM_INT16, R16Snorm, 2, false), F(R, UNSIGNED_INT16, R16Uint, 2, true), F(R, SIGNED_INT16, R16Sint, 2, true),
    F(R, HALF_FLOAT, R16Float, 2, true), F(R, UNSIGNED_INT32, R32Uint, 4, true), F(R, SIGNED_INT32, R32Sint, 4, true), F(R, FLOAT, R32Float, 4, true),
    F(RG, UNORM_INT8, RG8Unorm, 2, false), F(RG, SNORM_INT8, RG8Snorm, 2, false), F(RG, UNSIGNED_INT8, RG8Uint, 2, false), F(RG, SIGNED_INT8, RG8Sint, 2, false),
    F(RG, UNORM_INT16, RG16Unorm, 4, false), F(RG, SNORM_INT16, RG16Snorm, 4, false), F(RG, UNSIGNED_INT16, RG16Uint, 4, false), F(RG, SIGNED_INT16, RG16Sint, 4, false),
    F(RG, HALF_FLOAT, RG16Float, 4, false), F(RG, UNSIGNED_INT32, RG32Uint, 8, false), F(RG, SIGNED_INT32, RG32Sint, 8, false), F(RG, FLOAT, RG32Float, 8, false),
    F(RGBA, UNORM_INT8, RGBA8Unorm, 4, true), F(RGBA, SNORM_INT8, RGBA8Snorm, 4, false), F(RGBA, UNSIGNED_INT8, RGBA8Uint, 4, true), F(RGBA, SIGNED_INT8, RGBA8Sint, 4, true),
    F(RGBA, UNORM_INT16, RGBA16Unorm, 8, false), F(RGBA, SNORM_INT16, RGBA16Snorm, 8, false), F(RGBA, UNSIGNED_INT16, RGBA16Uint, 8, true), F(RGBA, SIGNED_INT16, RGBA16Sint, 8, true),
    F(RGBA, HALF_FLOAT, RGBA16Float, 8, true), F(RGBA, UNSIGNED_INT32, RGBA32Uint, 16, true), F(RGBA, SIGNED_INT32, RGBA32Sint, 16, true), F(RGBA, FLOAT, RGBA32Float, 16, true),
    F(BGRA, UNORM_INT8, BGRA8Unorm, 4, false), F(DEPTH, UNORM_INT16, R16Unorm, 2, false), F(DEPTH, FLOAT, R32Float, 4, true),
#undef F
    {{CL_sRGBA, CL_UNORM_INT8}, MTLPixelFormatRGBA8Unorm_sRGB, 4, false, false},
    {{CL_sBGRA, CL_UNORM_INT8}, MTLPixelFormatBGRA8Unorm_sRGB, 4, false, false},
};

static const Format *findFormat(const cl_image_format &f) {
  for (auto &x : kFormats)
    if (x.cl.image_channel_order == f.image_channel_order && x.cl.image_channel_data_type == f.image_channel_data_type) return &x;
  return nullptr;
}
// Whether the order and the type make a format at all, supported or not.
static bool validFormat(const cl_image_format &f) {
  cl_channel_order o = f.image_channel_order;
  cl_channel_type t = f.image_channel_data_type;
  if (t < CL_SNORM_INT8 || t > CL_UNORM_INT_2_101010_EXT || o < CL_R || o > CL_ABGR) return false;
  bool packed = t == CL_UNORM_SHORT_565 || t == CL_UNORM_SHORT_555 || t == CL_UNORM_INT_101010 || t == CL_UNORM_INT_101010_2;
  if (o == CL_RGB || o == CL_RGBx) return packed && t != CL_UNORM_INT_101010_2;
  if (packed) return o == CL_RGBA && t == CL_UNORM_INT_101010_2;
  if (o == CL_LUMINANCE || o == CL_INTENSITY)
    return t == CL_UNORM_INT8 || t == CL_UNORM_INT16 || t == CL_SNORM_INT8 || t == CL_SNORM_INT16 || t == CL_HALF_FLOAT || t == CL_FLOAT;
  if (o == CL_BGRA || o == CL_ARGB || o == CL_ABGR) return t == CL_UNORM_INT8 || t == CL_SNORM_INT8 || t == CL_SIGNED_INT8 || t == CL_UNSIGNED_INT8;
  if (o >= CL_sRGB && o <= CL_sBGRA) return t == CL_UNORM_INT8;
  if (o == CL_DEPTH) return t == CL_UNORM_INT16 || t == CL_FLOAT;
  return true;
}
MTLPixelFormat pixelFormat(const cl_image_format &f, size_t *pixel) {
  auto *x = findFormat(f);
  if (x && pixel) *pixel = x->size;
  return x ? x->mtl : MTLPixelFormatInvalid;
}

} // namespace mcl

// --- Regions ---------------------------------------------------------------------------

// A region as OpenCL gives it, for any image type: rows and images are what the host sees.
struct Box {
  size_t o[3], r[3];
  bool layered_1d; // a 1D array: "rows" are array layers
  size_t level = 0; // of a mipmapped image
};

static bool linear(cl_mem m) { return m->buffer; } // an image's is what its texture is made from
static bool mipmapped(cl_mem m) { return m->desc.num_mip_levels > 1; }

// cl_khr_mipmap_image: the level of a mipmapped image follows the coordinates in the origin,
// in origin[3] for a 2D array or a 3D image.
static int levelAxis(cl_mem_object_type t) {
  switch (t) {
  case CL_MEM_OBJECT_IMAGE1D: return 1;
  case CL_MEM_OBJECT_IMAGE1D_ARRAY: case CL_MEM_OBJECT_IMAGE2D: return 2;
  default: return 3;
  }
}
static size_t atLevel(size_t n, size_t level) { return std::max<size_t>(n >> level, 1); }

static cl_int checkBox(cl_mem m, const size_t *origin, const size_t *region, Box &b) {
  if (!origin || !region) return CL_INVALID_VALUE;
  auto &d = m->desc;
  size_t at[3] = {origin[0], origin[1], origin[2]}, lv = 0;
  if (mipmapped(m)) {
    int ax = levelAxis(m->type);
    lv = origin[ax];
    if (lv >= d.num_mip_levels) return CL_INVALID_VALUE;
    if (ax < 3) at[ax] = 0;
  }
  size_t ext[3] = {atLevel(d.image_width, lv), 1, 1};
  switch (m->type) {
  case CL_MEM_OBJECT_IMAGE1D_ARRAY: ext[1] = d.image_array_size; break;
  case CL_MEM_OBJECT_IMAGE2D: ext[1] = atLevel(d.image_height, lv); break;
  case CL_MEM_OBJECT_IMAGE2D_ARRAY: ext[1] = atLevel(d.image_height, lv), ext[2] = d.image_array_size; break;
  case CL_MEM_OBJECT_IMAGE3D: ext[1] = atLevel(d.image_height, lv), ext[2] = atLevel(d.image_depth, lv); break;
  }
  for (int i = 0; i < 3; i++) {
    if (!region[i] || at[i] > ext[i] || region[i] > ext[i] - at[i]) return CL_INVALID_VALUE;
    b.o[i] = at[i], b.r[i] = region[i];
  }
  b.layered_1d = m->type == CL_MEM_OBJECT_IMAGE1D_ARRAY;
  b.level = lv;
  return CL_SUCCESS;
}

// Calls f(slice, origin, size, row, image) for each piece Metal can copy at once; row and
// image locate the piece in host memory.
template <class Fn> static void pieces(cl_mem m, const Box &b, Fn f) {
  if (b.layered_1d) {
    for (size_t i = 0; i < b.r[1]; i++) f(b.o[1] + i, MTLOriginMake(b.o[0], 0, 0), MTLSizeMake(b.r[0], 1, 1), i, size_t(0));
  } else if (m->type == CL_MEM_OBJECT_IMAGE3D) {
    f(size_t(0), MTLOriginMake(b.o[0], b.o[1], b.o[2]), MTLSizeMake(b.r[0], b.r[1], b.r[2]), size_t(0), size_t(0));
  } else {
    for (size_t i = 0; i < b.r[2]; i++) f(b.o[2] + i, MTLOriginMake(b.o[0], b.o[1], 0), MTLSizeMake(b.r[0], b.r[1], 1), size_t(0), i);
  }
}

struct Pitch { size_t row, slice; };

static Pitch tight(cl_mem m, const Box &b) { return {b.r[0] * m->pixel, b.r[0] * b.r[1] * m->pixel}; }

// Host memory to or from the image, now.
static void hostImage(cl_mem m, const Box &b, uint8_t *p, Pitch pitch, bool write) {
  if (linear(m)) {
    uint8_t *at = m->contents() + b.o[0] * m->pixel + b.o[1] * m->row_pitch;
    size_t r[3] = {b.r[0] * m->pixel, b.r[1], b.r[2]};
    if (write) hostCopy(at, m->row_pitch, m->slice_pitch, p, pitch.row, pitch.slice, r);
    else hostCopy(p, pitch.row, pitch.slice, at, m->row_pitch, m->slice_pitch, r);
    return;
  }
  bool is3d = m->type == CL_MEM_OBJECT_IMAGE3D;
  pieces(m, b, [&](size_t slice, MTLOrigin o, MTLSize s, size_t row, size_t image) {
    uint8_t *q = p + row * pitch.row + image * pitch.slice;
    MTLRegion reg = {o, s};
    if (write) [m->texture replaceRegion:reg mipmapLevel:b.level slice:slice withBytes:q bytesPerRow:pitch.row bytesPerImage:is3d ? pitch.slice : 0];
    else [m->texture getBytes:q bytesPerRow:pitch.row bytesPerImage:is3d ? pitch.slice : 0 fromRegion:reg mipmapLevel:b.level slice:slice];
  });
}

// A buffer to or from the image, on the GPU.
static void blitImage(Queue &q, cl_mem m, const Box &b, id<MTLBuffer> buf, size_t off, Pitch pitch, bool write) {
  id<MTLBlitCommandEncoder> e = q.blitEncoder();
  if (linear(m)) {
    for (size_t z = 0; z < b.r[2]; z++)
      for (size_t y = 0; y < b.r[1]; y++) {
        size_t at = m->offset + (b.o[0]) * m->pixel + (b.o[1] + y) * m->row_pitch, h = off + z * pitch.slice + y * pitch.row, n = b.r[0] * m->pixel;
        if (write) [e copyFromBuffer:buf sourceOffset:h toBuffer:m->buffer destinationOffset:at size:n];
        else [e copyFromBuffer:m->buffer sourceOffset:at toBuffer:buf destinationOffset:h size:n];
      }
    return;
  }
  bool is3d = m->type == CL_MEM_OBJECT_IMAGE3D;
  pieces(m, b, [&](size_t slice, MTLOrigin o, MTLSize s, size_t row, size_t image) {
    size_t at = off + row * pitch.row + image * pitch.slice, per = is3d ? pitch.slice : pitch.row * s.height;
    if (write) [e copyFromBuffer:buf sourceOffset:at sourceBytesPerRow:pitch.row sourceBytesPerImage:per sourceSize:s toTexture:m->texture destinationSlice:slice destinationLevel:b.level destinationOrigin:o];
    else [e copyFromTexture:m->texture sourceSlice:slice sourceLevel:b.level sourceOrigin:o sourceSize:s toBuffer:buf destinationOffset:at destinationBytesPerRow:pitch.row destinationBytesPerImage:per];
  });
}

// --- Creation --------------------------------------------------------------------------

static cl_int checkDesc(cl_context c, cl_mem_flags flags, const cl_image_desc *d, cl_mem &from) {
  if (!d) return CL_INVALID_IMAGE_DESCRIPTOR;
  cl_device_id dev = c->devices[0];
  from = d->mem_object;
  if (d->num_samples) return CL_INVALID_IMAGE_DESCRIPTOR;
  if (d->num_mip_levels > 1) { // cl_khr_mipmap_image: no more levels than halving the largest side gives
    size_t side = d->image_width;
    if (d->image_type == CL_MEM_OBJECT_IMAGE2D || d->image_type == CL_MEM_OBJECT_IMAGE2D_ARRAY || d->image_type == CL_MEM_OBJECT_IMAGE3D) side = std::max(side, d->image_height);
    if (d->image_type == CL_MEM_OBJECT_IMAGE3D) side = std::max(side, d->image_depth);
    cl_uint most = 1;
    while (side >> most) most++;
    if (d->image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER || d->mem_object || d->num_mip_levels > most) return CL_INVALID_IMAGE_DESCRIPTOR;
  }
  bool ok = false, big = false;
  auto range = [&](size_t v, size_t max) { if (!v) return false; if (v > max) big = true; return true; };
  switch (d->image_type) {
  case CL_MEM_OBJECT_IMAGE1D: ok = range(d->image_width, dev->max_2d); break;
  case CL_MEM_OBJECT_IMAGE1D_BUFFER: ok = range(d->image_width, dev->max_texels); break;
  case CL_MEM_OBJECT_IMAGE1D_ARRAY: ok = range(d->image_width, dev->max_2d) && range(d->image_array_size, dev->max_layers); break;
  case CL_MEM_OBJECT_IMAGE2D: ok = range(d->image_width, dev->max_2d) && range(d->image_height, dev->max_2d); break;
  case CL_MEM_OBJECT_IMAGE2D_ARRAY: ok = range(d->image_width, dev->max_2d) && range(d->image_height, dev->max_2d) && range(d->image_array_size, dev->max_layers); break;
  case CL_MEM_OBJECT_IMAGE3D: ok = range(d->image_width, dev->max_3d) && range(d->image_height, dev->max_3d) && range(d->image_depth, dev->max_3d); break;
  }
  if (!ok) return CL_INVALID_IMAGE_DESCRIPTOR;
  if (big) return CL_INVALID_IMAGE_SIZE;
  if (d->image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER && !from) return CL_INVALID_IMAGE_DESCRIPTOR;
  if (from) {
    if (d->image_type != CL_MEM_OBJECT_IMAGE1D_BUFFER && d->image_type != CL_MEM_OBJECT_IMAGE2D) return CL_INVALID_IMAGE_DESCRIPTOR;
    if (!valid(from)) return CL_INVALID_MEM_OBJECT;
    if (from->type != CL_MEM_OBJECT_BUFFER && !(d->image_type == CL_MEM_OBJECT_IMAGE2D && from->type == CL_MEM_OBJECT_IMAGE2D)) return CL_INVALID_IMAGE_DESCRIPTOR;
  }
  return CL_SUCCESS;
}

// Makes the descriptor of an image that has its texture.
static bool describe(cl_mem m, size_t height, size_t layers) {
  cl_context c = m->context.get();
  m->descriptor = [c->mtl() newBufferWithLength:sizeof(ImageDescriptor) options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
  if (!m->descriptor) return false;
  c->track(m->descriptor);
  ImageDescriptor id{};
  MTLResourceID rid = m->texture.gpuResourceID;
  memcpy(&id.texture, &rid, 8);
  id.width = m->desc.image_width, id.height = height, id.depth = m->type == CL_MEM_OBJECT_IMAGE3D ? layers : 1, id.array_size = layers;
  cl_channel_order o = m->format.image_channel_order;
  id.order = o, id.type = m->format.image_channel_data_type, id.samples = 1, id.levels = std::max(m->desc.num_mip_levels, 1u);
  id.flags = o == CL_RGBA || o == CL_BGRA || o == CL_sRGBA || o == CL_sBGRA ? 0 : kImageNoAlpha;
  memcpy(m->descriptor.contents, &id, sizeof id);
  return true;
}

cl_mem mcl::imageFromTexture(cl_context c, cl_mem_flags flags, id<MTLTexture> t, const cl_image_desc &d, cl_int *err) {
  const Format *f = nullptr;
  for (auto &x : kFormats)
    if (x.mtl == t.pixelFormat && x.cl.image_channel_order != CL_DEPTH) f = &x;
  if (!f) return *err = CL_INVALID_IMAGE_FORMAT_DESCRIPTOR, nullptr;
  size_t h = std::max<size_t>(d.image_height, 1), layers = std::max<size_t>({d.image_array_size, d.image_depth, 1});
  auto *m = new _cl_mem;
  m->context = Ref<_cl_context>(c);
  m->type = d.image_type, m->flags = flags, m->format = f->cl, m->desc = d, m->pixel = f->size;
  m->row_pitch = d.image_width * f->size, m->slice_pitch = m->row_pitch * h;
  m->size = m->slice_pitch * layers;
  m->texture = t;
  c->track(t);
  if (!describe(m, h, layers)) return unref(m), *err = CL_MEM_OBJECT_ALLOCATION_FAILURE, nullptr;
  return m;
}

// The layout of an image in shared memory, if its maker did not say otherwise: rows aligned for
// a linear texture, then slices, then the smaller levels. MetalVulkan's MoltenVK has the same.
static size_t sharedRow(id<MTLDevice> d, MTLPixelFormat f, size_t row) {
  size_t align = f == MTLPixelFormatDepth32Float || f == MTLPixelFormatDepth16Unorm ? 256 : [d minimumLinearTextureAlignmentForPixelFormat:f];
  return (row + align - 1) / align * align;
}
struct Level { size_t offset, row, slice; };
static Level sharedLevel(cl_mem m, cl_uint level) {
  auto &d = m->desc;
  bool deep = m->type == CL_MEM_OBJECT_IMAGE3D, tall = m->type != CL_MEM_OBJECT_IMAGE1D && m->type != CL_MEM_OBJECT_IMAGE1D_ARRAY;
  size_t layers = deep ? d.image_depth : m->type == CL_MEM_OBJECT_IMAGE1D_ARRAY || m->type == CL_MEM_OBJECT_IMAGE2D_ARRAY ? d.image_array_size : 1;
  Level v{0, m->row_pitch, m->slice_pitch};
  for (cl_uint l = 1; l <= level; l++) {
    v.offset += v.slice * (deep ? atLevel(layers, l - 1) : layers);
    v.row = sharedRow(m->context->mtl(), m->texture ? m->texture.pixelFormat : findFormat(m->format)->mtl, atLevel(d.image_width, l) * m->pixel);
    v.slice = v.row * (tall ? atLevel(d.image_height, l) : 1);
  }
  return v;
}
void mcl::exchangeImage(Queue &q, cl_mem m, bool acquire) {
  if (!m->external->copied) return;
  auto &d = m->desc;
  bool tall = m->type != CL_MEM_OBJECT_IMAGE1D && m->type != CL_MEM_OBJECT_IMAGE1D_ARRAY;
  for (cl_uint l = 0; l < std::max<cl_uint>(d.num_mip_levels, 1); l++) {
    Level v = sharedLevel(m, l);
    Box b{{0, 0, 0}, {atLevel(d.image_width, l), tall ? atLevel(d.image_height, l) : 1, 1}, m->type == CL_MEM_OBJECT_IMAGE1D_ARRAY, l};
    if (b.layered_1d) b.r[1] = d.image_array_size;
    else if (m->type == CL_MEM_OBJECT_IMAGE2D_ARRAY) b.r[2] = d.image_array_size;
    else if (m->type == CL_MEM_OBJECT_IMAGE3D) b.r[2] = atLevel(d.image_depth, l);
    blitImage(q, m, b, m->external->copied, v.offset, b.layered_1d ? Pitch{v.slice, v.slice} : Pitch{v.row, v.slice}, acquire);
  }
}

static cl_mem makeImage(cl_context c, const cl_mem_properties *props, cl_mem_flags flags, const cl_image_format *f, const cl_image_desc *d, void *host, cl_int *err) {
  auto fail = [&](cl_int e) { if (err) *err = e; return nullptr; };
  if (!valid(c)) return fail(CL_INVALID_CONTEXT);
  Import im;
  if (cl_int e = importOf(c, props, im)) return fail(e);
  if (!f || !validFormat(*f)) return fail(CL_INVALID_IMAGE_FORMAT_DESCRIPTOR);
  cl_mem from = nullptr;
  if (cl_int e = checkDesc(c, flags, d, from)) return fail(e);
  const cl_mem_flags rw = CL_MEM_READ_WRITE | CL_MEM_READ_ONLY | CL_MEM_WRITE_ONLY, hf = CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_WRITE_ONLY | CL_MEM_HOST_NO_ACCESS;
  if (from) {
    if (host) return fail(CL_INVALID_HOST_PTR);
    if ((from->flags & CL_MEM_WRITE_ONLY && flags & (CL_MEM_READ_WRITE | CL_MEM_READ_ONLY)) || (from->flags & CL_MEM_READ_ONLY && flags & (CL_MEM_READ_WRITE | CL_MEM_WRITE_ONLY)) ||
        flags & (CL_MEM_USE_HOST_PTR | CL_MEM_ALLOC_HOST_PTR | CL_MEM_COPY_HOST_PTR))
      return fail(CL_INVALID_VALUE);
    if (!(flags & rw)) flags |= from->flags & rw;
    if (!(flags & hf)) flags |= from->flags & hf;
  }
  if (flags & CL_MEM_KERNEL_READ_AND_WRITE) return fail(CL_INVALID_VALUE); // only for clGetSupportedImageFormats
  if (im.any && from) return fail(CL_INVALID_PROPERTY);
  if (im.any && flags & (CL_MEM_USE_HOST_PTR | CL_MEM_ALLOC_HOST_PTR | CL_MEM_COPY_HOST_PTR)) return fail(CL_INVALID_VALUE);
  cl_int e = checkMemFlags(flags, host);
  if (e) return fail(e);
  const Format *fmt = findFormat(*f);
  if (!fmt) return fail(CL_IMAGE_FORMAT_NOT_SUPPORTED);
  if (f->image_channel_order == CL_DEPTH && d->image_type != CL_MEM_OBJECT_IMAGE2D && d->image_type != CL_MEM_OBJECT_IMAGE2D_ARRAY) return fail(CL_IMAGE_FORMAT_NOT_SUPPORTED);
  cl_uint levels = d->num_mip_levels > 1 ? d->num_mip_levels : 1;
  if (levels > 1 && host) return fail(CL_INVALID_HOST_PTR); // a host pointer has room for one level

  size_t row = d->image_width * fmt->size, h = 1, layers = 1;
  if (d->image_type == CL_MEM_OBJECT_IMAGE2D || d->image_type == CL_MEM_OBJECT_IMAGE2D_ARRAY || d->image_type == CL_MEM_OBJECT_IMAGE3D) h = d->image_height;
  if (d->image_type == CL_MEM_OBJECT_IMAGE1D_ARRAY || d->image_type == CL_MEM_OBJECT_IMAGE2D_ARRAY) layers = d->image_array_size;
  if (d->image_type == CL_MEM_OBJECT_IMAGE3D) layers = d->image_depth;
  size_t hr = d->image_row_pitch, hs = d->image_slice_pitch;
  if (!host && !from && !im.any && (hr || hs)) return fail(CL_INVALID_IMAGE_DESCRIPTOR);
  if (hr && (hr < row || hr % fmt->size)) return fail(CL_INVALID_IMAGE_DESCRIPTOR);
  if (!hr) hr = im.any ? sharedRow(c->mtl(), fmt->mtl, row) : row;
  bool sliced = d->image_type == CL_MEM_OBJECT_IMAGE3D || d->image_type == CL_MEM_OBJECT_IMAGE1D_ARRAY || d->image_type == CL_MEM_OBJECT_IMAGE2D_ARRAY;
  if (sliced && hs && (hs < hr * h || hs % hr)) return fail(CL_INVALID_IMAGE_DESCRIPTOR);
  if (!sliced || !hs) hs = hr * h;

  auto *m = new _cl_mem;
  m->context = Ref<_cl_context>(c);
  m->type = d->image_type, m->flags = flags, m->format = *f, m->desc = *d, m->pixel = fmt->size;
  m->properties = std::move(im.list);
  if (im.d3d.version) m->d3d = std::make_unique<Direct3DObject>(im.d3d);
  m->row_pitch = hr, m->slice_pitch = hs;
  m->size = hs * layers;
  for (cl_uint l = 1; l < levels; l++) { // the smaller levels
    bool deep = d->image_type == CL_MEM_OBJECT_IMAGE3D;
    m->size += atLevel(d->image_width, l) * fmt->size * atLevel(h, l) * (deep ? atLevel(layers, l) : layers);
  }
  auto bad = [&](cl_int e) { unref(m); return fail(e); };
  id<MTLDevice> dev = c->mtl();
  @autoreleasepool {
    reclaim(c);
    auto td = [MTLTextureDescriptor new];
    td.pixelFormat = fmt->mtl;
    td.width = d->image_width, td.height = h;
    td.storageMode = MTLStorageModeShared, td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    td.mipmapLevelCount = levels;
    // Copying into part of a GPU-optimized texture sometimes leaves whole tiles undefined when
    // the GPU is busy (docs/decisions/0005-metal-workarounds.md).
    td.allowGPUOptimizedContents = NO;
    // A kernel may be handed any image as write_only, so the flags only exclude formats.
    td.usage = MTLTextureUsageShaderRead | (fmt->write ? MTLTextureUsageShaderWrite : 0);
    td.textureType = MTLTextureType2D;
    if (d->image_type == CL_MEM_OBJECT_IMAGE3D) td.textureType = MTLTextureType3D, td.depth = layers;
    else if (sliced) td.textureType = MTLTextureType2DArray, td.arrayLength = layers;
    if (from && from->type == CL_MEM_OBJECT_BUFFER) {
      if (d->image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER) {
        if (row > from->size) return bad(CL_INVALID_IMAGE_SIZE);
        td.textureType = MTLTextureTypeTextureBuffer;
        size_t align = [dev minimumTextureBufferAlignmentForPixelFormat:fmt->mtl];
        hr = (row + align - 1) / align * align;
      } else {
        size_t align = [dev minimumLinearTextureAlignmentForPixelFormat:fmt->mtl];
        if (hr % align) return bad(CL_INVALID_IMAGE_FORMAT_DESCRIPTOR);
        if (hr * h > from->size) return bad(CL_INVALID_IMAGE_SIZE);
      }
      m->parent = Ref<_cl_mem>(from);
      m->buffer = from->buffer, m->offset = from->offset;
      m->shadow = from->shadow, m->host_ptr = from->host_ptr;
      td.hazardTrackingMode = from->buffer.hazardTrackingMode; // OpenGL's are tracked
      m->texture = [from->buffer newTextureWithDescriptor:td offset:from->offset bytesPerRow:hr];
    } else if (from) { // another view of a 2D image, such as sRGB
      if (from->desc.image_width != d->image_width || from->desc.image_height != d->image_height) return bad(CL_INVALID_IMAGE_DESCRIPTOR);
      if (from->pixel != fmt->size || from->format.image_channel_data_type != f->image_channel_data_type) return bad(CL_INVALID_IMAGE_FORMAT_DESCRIPTOR);
      m->parent = Ref<_cl_mem>(from);
      m->texture = [from->texture newTextureViewWithPixelFormat:fmt->mtl];
    } else if (im.any) {
      size_t size = hs * layers;
      for (cl_uint l = 1; l < levels; l++) {
        Level v = sharedLevel(m, l);
        size = v.offset + v.slice * (d->image_type == CL_MEM_OBJECT_IMAGE3D ? atLevel(layers, l) : layers);
      }
      cl_int e;
      id<MTLBuffer> shared = mapImport(c, im, size, &e);
      if (!shared) return bad(e == CL_INVALID_BUFFER_SIZE ? CL_INVALID_IMAGE_SIZE : e);
      m->external = std::make_unique<External>();
      c->track(shared);
      bool view = !sliced && levels == 1 && f->image_channel_order != CL_DEPTH && hr % [dev minimumLinearTextureAlignmentForPixelFormat:fmt->mtl] == 0;
      if (view) {
        m->buffer = shared, m->owns = true;
        m->texture = [shared newTextureWithDescriptor:td offset:0 bytesPerRow:hr];
      } else {
        m->external->copied = shared;
        m->texture = [dev newTextureWithDescriptor:td];
      }
    } else {
      if (f->image_channel_data_type == CL_UNORM_INT8) td.usage |= MTLTextureUsagePixelFormatView;
      m->texture = [dev newTextureWithDescriptor:td];
    }
    if (!m->texture) return bad(CL_MEM_OBJECT_ALLOCATION_FAILURE);
    c->track(m->texture);
    if (host) {
      if (flags & CL_MEM_USE_HOST_PTR) m->host_ptr = host;
      Box b{{0, 0, 0}, {d->image_width, 1, 1}, d->image_type == CL_MEM_OBJECT_IMAGE1D_ARRAY};
      if (b.layered_1d) b.r[1] = layers;
      else b.r[1] = h, b.r[2] = layers;
      hostImage(m, b, (uint8_t *)host, b.layered_1d ? Pitch{hs, hs} : Pitch{hr, hs}, true);
    }
    if (!describe(m, h, layers)) return bad(CL_MEM_OBJECT_ALLOCATION_FAILURE);
  }
  if (err) *err = CL_SUCCESS;
  return m;
}

API cl_mem CL_API_CALL clCreateImage(cl_context c, cl_mem_flags f, const cl_image_format *fmt, const cl_image_desc *d, void *p, cl_int *err) { return makeImage(c, nullptr, f, fmt, d, p, err); }
API cl_mem CL_API_CALL clCreateImageWithProperties(cl_context c, const cl_mem_properties *props, cl_mem_flags f, const cl_image_format *fmt, const cl_image_desc *d, void *p, cl_int *err) {
  return makeImage(c, props, f, fmt, d, p, err);
}
static cl_int legacyError(cl_int e) { return e == CL_INVALID_IMAGE_DESCRIPTOR ? CL_INVALID_IMAGE_SIZE : e; }
API cl_mem CL_API_CALL clCreateImage2D(cl_context c, cl_mem_flags f, const cl_image_format *fmt, size_t w, size_t h, size_t row, void *p, cl_int *err) {
  cl_image_desc d{};
  d.image_type = CL_MEM_OBJECT_IMAGE2D, d.image_width = w, d.image_height = h, d.image_row_pitch = row;
  cl_int e;
  cl_mem m = makeImage(c, nullptr, f, fmt, &d, p, &e);
  if (err) *err = legacyError(e);
  return m;
}
API cl_mem CL_API_CALL clCreateImage3D(cl_context c, cl_mem_flags f, const cl_image_format *fmt, size_t w, size_t h, size_t depth, size_t row, size_t slice, void *p, cl_int *err) {
  cl_image_desc d{};
  d.image_type = CL_MEM_OBJECT_IMAGE3D, d.image_width = w, d.image_height = h, d.image_depth = depth, d.image_row_pitch = row, d.image_slice_pitch = slice;
  cl_int e;
  cl_mem m = makeImage(c, nullptr, f, fmt, &d, p, &e);
  if (err) *err = legacyError(e);
  return m;
}

API cl_int CL_API_CALL clGetSupportedImageFormats(cl_context c, cl_mem_flags flags, cl_mem_object_type type, cl_uint n, cl_image_format *out, cl_uint *count) {
  if (!valid(c)) return CL_INVALID_CONTEXT;
  if (type < CL_MEM_OBJECT_IMAGE2D || type > CL_MEM_OBJECT_IMAGE1D_BUFFER || (!n && out)) return CL_INVALID_VALUE;
  int dummy;
  cl_mem_flags f = flags;
  if (checkMemFlags(f, flags & (CL_MEM_USE_HOST_PTR | CL_MEM_COPY_HOST_PTR) ? &dummy : nullptr)) return CL_INVALID_VALUE;
  std::vector<cl_image_format> v;
  for (auto &x : kFormats) {
    if (x.cl.image_channel_order == CL_DEPTH && type != CL_MEM_OBJECT_IMAGE2D && type != CL_MEM_OBJECT_IMAGE2D_ARRAY) continue;
    if (!x.write && (type == CL_MEM_OBJECT_IMAGE1D_BUFFER || f & (CL_MEM_WRITE_ONLY | CL_MEM_READ_WRITE))) continue;
    if (f & CL_MEM_KERNEL_READ_AND_WRITE && !x.read_write) continue;
    v.push_back(x.cl);
  }
  if (out) std::copy_n(v.begin(), std::min<size_t>(n, v.size()), out);
  if (count) *count = v.size();
  return CL_SUCCESS;
}

API cl_int CL_API_CALL clGetImageInfo(cl_mem m, cl_image_info p, size_t size, void *value, size_t *ret) {
  if (!valid(m) || !m->isImage()) return CL_INVALID_MEM_OBJECT;
  Info i{size, value, ret};
  bool sliced = m->type == CL_MEM_OBJECT_IMAGE3D || m->type == CL_MEM_OBJECT_IMAGE1D_ARRAY || m->type == CL_MEM_OBJECT_IMAGE2D_ARRAY;
  bool tall = m->type == CL_MEM_OBJECT_IMAGE2D || m->type == CL_MEM_OBJECT_IMAGE2D_ARRAY || m->type == CL_MEM_OBJECT_IMAGE3D;
  bool array = m->type == CL_MEM_OBJECT_IMAGE1D_ARRAY || m->type == CL_MEM_OBJECT_IMAGE2D_ARRAY;
  switch (p) {
  case CL_IMAGE_FORMAT: return i.put(m->format);
  case CL_IMAGE_ELEMENT_SIZE: return i.put(m->pixel);
  case CL_IMAGE_ROW_PITCH: return i.put(m->row_pitch);
  case CL_IMAGE_SLICE_PITCH: return i.put<size_t>(sliced ? m->slice_pitch : 0);
  case CL_IMAGE_WIDTH: return i.put(m->desc.image_width);
  case CL_IMAGE_HEIGHT: return i.put<size_t>(tall ? m->desc.image_height : 0);
  case CL_IMAGE_DEPTH: return i.put<size_t>(m->type == CL_MEM_OBJECT_IMAGE3D ? m->desc.image_depth : 0);
  case CL_IMAGE_ARRAY_SIZE: return i.put<size_t>(array ? m->desc.image_array_size : 0);
  case CL_IMAGE_BUFFER: return i.put<cl_mem>(m->parent && m->parent->type == CL_MEM_OBJECT_BUFFER ? m->parent.get() : nullptr);
  case CL_IMAGE_NUM_MIP_LEVELS: return i.put<cl_uint>(m->desc.num_mip_levels);
  case CL_IMAGE_NUM_SAMPLES: return i.put<cl_uint>(0);
  case CL_IMAGE_D3D10_SUBRESOURCE_KHR: case CL_IMAGE_D3D11_SUBRESOURCE_KHR: return direct3DInfo(m, p, i);
  }
  return CL_INVALID_VALUE;
}

// --- Transfers -------------------------------------------------------------------------

static cl_int checkImage(cl_command_queue q, cl_mem m, cl_uint n, const cl_event *l) {
  if (!hostQueue(q)) return CL_INVALID_COMMAND_QUEUE;
  if (!valid(m) || !m->isImage()) return CL_INVALID_MEM_OBJECT;
  if (m->context.get() != q->context.get()) return CL_INVALID_CONTEXT;
  if (cl_int e = checkHeld(m)) return e;
  return checkWaitList(q->context.get(), n, l);
}

static bool pitches(cl_mem m, const Box &b, size_t row, size_t slice, Pitch &out) {
  size_t min = b.r[0] * m->pixel;
  if (row && row < min) return false;
  if (!row) row = min;
  bool sliced = m->type == CL_MEM_OBJECT_IMAGE3D || m->type == CL_MEM_OBJECT_IMAGE2D_ARRAY || b.layered_1d;
  if (slice && !sliced) return false;
  if (b.layered_1d) { // layers are spaced by the slice pitch
    if (slice && slice < row) return false;
    out = {slice ? slice : row, 0};
    out.slice = out.row * b.r[1];
    return true;
  }
  if (slice && slice < row * b.r[1]) return false;
  out = {row, slice ? slice : row * b.r[1]};
  return true;
}

static cl_int transferImage(cl_command_queue q, cl_mem m, bool write, cl_bool blocking, const size_t *origin, const size_t *region, size_t row, size_t slice, void *p,
                            cl_uint n, const cl_event *l, cl_event *ev) {
  if (cl_int e = checkImage(q, m, n, l)) return e;
  Box b;
  Pitch pitch;
  if (!p) return CL_INVALID_VALUE;
  if (cl_int e = checkBox(m, origin, region, b)) return e;
  if (!pitches(m, b, row, slice, pitch)) return CL_INVALID_VALUE;
  if (m->flags & (CL_MEM_HOST_NO_ACCESS | (write ? CL_MEM_HOST_READ_ONLY : CL_MEM_HOST_WRITE_ONLY))) return CL_INVALID_OPERATION;
  @autoreleasepool {
    Event e = newCommand(q, write ? CL_COMMAND_WRITE_IMAGE : CL_COMMAND_READ_IMAGE);
    e->mems.push_back(Ref<_cl_mem>(m));
    (write ? e->host_src : e->host_dst) = p;
    e->host_size = pitch.slice * (b.r[2] - 1) + pitch.row * (b.r[1] - 1) + b.r[0] * m->pixel;
    auto *host = (uint8_t *)p;
    auto *c = q->context.get();
    Pitch t = tight(m, b);
    size_t rows[3] = {t.row, b.r[1], b.r[2]};
    std::array<size_t, 3> rr{rows[0], rows[1], rows[2]};
    e->direct = [=] { hostImage(m, b, host, pitch, write); };
    if (write) {
      e->encode = [=](Queue &mq, _cl_event &self) -> cl_int {
        id<MTLBuffer> s = c->staging(t.slice * b.r[2]);
        if (!s) return CL_OUT_OF_RESOURCES;
        hostCopy((uint8_t *)s.contents, t.row, t.slice, host, pitch.row, pitch.slice, rr.data());
        blitImage(mq, m, b, s, 0, t, true);
        self.finish = [=] { c->recycle(s); };
        return CL_SUCCESS;
      };
      return submit(e, n, l, ev, blocking ? Block::Taken : Block::No);
    }
    if (blocking) {
      e->finish = e->direct;
      e->hold = true;
      return submit(e, n, l, ev, Block::Done);
    }
    e->encode = [=](Queue &mq, _cl_event &self) -> cl_int {
      id<MTLBuffer> s = c->staging(t.slice * b.r[2]);
      if (!s) return CL_OUT_OF_RESOURCES;
      blitImage(mq, m, b, s, 0, t, false);
      self.finish = [=] {
        hostCopy(host, pitch.row, pitch.slice, (const uint8_t *)s.contents, t.row, t.slice, rr.data());
        c->recycle(s);
      };
      return CL_SUCCESS;
    };
    return submit(e, n, l, ev);
  }
}
API cl_int CL_API_CALL clEnqueueReadImage(cl_command_queue q, cl_mem m, cl_bool b, const size_t *o, const size_t *r, size_t row, size_t slice, void *p, cl_uint n, const cl_event *l, cl_event *ev) {
  return transferImage(q, m, false, b, o, r, row, slice, p, n, l, ev);
}
API cl_int CL_API_CALL clEnqueueWriteImage(cl_command_queue q, cl_mem m, cl_bool b, const size_t *o, const size_t *r, size_t row, size_t slice, const void *p, cl_uint n, const cl_event *l, cl_event *ev) {
  return transferImage(q, m, true, b, o, r, row, slice, (void *)p, n, l, ev);
}

static bool sameFormat(cl_mem a, cl_mem b) {
  return a->format.image_channel_order == b->format.image_channel_order && a->format.image_channel_data_type == b->format.image_channel_data_type;
}

API cl_int CL_API_CALL clEnqueueCopyImage(cl_command_queue q, cl_mem s, cl_mem d, const size_t *so, const size_t *dof, const size_t *r, cl_uint n, const cl_event *l, cl_event *ev) {
  if (cl_int e = checkImage(q, s, n, l)) return e;
  if (cl_int e = checkImage(q, d, n, l)) return e;
  if (!sameFormat(s, d)) return CL_IMAGE_FORMAT_MISMATCH;
  Box a, b;
  if (cl_int e = checkBox(s, so, r, a)) return e;
  if (cl_int e = checkBox(d, dof, r, b)) return e;
  if (s == d && a.level == b.level) {
    bool over = true;
    for (int i = 0; i < 3; i++) over &= so[i] < dof[i] + r[i] && dof[i] < so[i] + r[i];
    if (over) return CL_MEM_COPY_OVERLAP;
  }
  @autoreleasepool {
    Event e = newCommand(q, CL_COMMAND_COPY_IMAGE);
    e->mems = {Ref<_cl_mem>(s), Ref<_cl_mem>(d)};
    auto *c = q->context.get();
    // Through a buffer: the two images may be of different kinds.
    e->encode = [=](Queue &mq, _cl_event &self) -> cl_int {
      Pitch t = tight(s, a);
      id<MTLBuffer> tmp = c->staging(t.slice * a.r[2]);
      if (!tmp) return CL_OUT_OF_RESOURCES;
      blitImage(mq, s, a, tmp, 0, t, false);
      blitImage(mq, d, b, tmp, 0, t, true);
      self.finish = [=] { c->recycle(tmp); };
      return CL_SUCCESS;
    };
    return submit(e, n, l, ev);
  }
}

static cl_int imageBuffer(cl_command_queue q, cl_mem im, cl_mem buf, const size_t *o, const size_t *r, size_t off, bool to_image, cl_uint n, const cl_event *l, cl_event *ev) {
  if (cl_int e = checkImage(q, im, n, l)) return e;
  if (!valid(buf) || buf->type != CL_MEM_OBJECT_BUFFER) return CL_INVALID_MEM_OBJECT;
  if (buf->context.get() != q->context.get()) return CL_INVALID_CONTEXT;
  Box b;
  if (cl_int e = checkBox(im, o, r, b)) return e;
  Pitch t = tight(im, b);
  size_t bytes = t.slice * b.r[2];
  if (off > buf->size || bytes > buf->size - off) return CL_INVALID_VALUE;
  @autoreleasepool {
    Event e = newCommand(q, to_image ? CL_COMMAND_COPY_BUFFER_TO_IMAGE : CL_COMMAND_COPY_IMAGE_TO_BUFFER);
    e->mems = {Ref<_cl_mem>(im), Ref<_cl_mem>(buf)};
    e->encode = [=](Queue &mq, _cl_event &) -> cl_int { blitImage(mq, im, b, buf->buffer, buf->offset + off, t, to_image); return CL_SUCCESS; };
    return submit(e, n, l, ev);
  }
}
API cl_int CL_API_CALL clEnqueueCopyImageToBuffer(cl_command_queue q, cl_mem s, cl_mem d, const size_t *o, const size_t *r, size_t off, cl_uint n, const cl_event *l, cl_event *ev) {
  return imageBuffer(q, s, d, o, r, off, false, n, l, ev);
}
API cl_int CL_API_CALL clEnqueueCopyBufferToImage(cl_command_queue q, cl_mem s, cl_mem d, size_t off, const size_t *o, const size_t *r, cl_uint n, const cl_event *l, cl_event *ev) {
  return imageBuffer(q, d, s, o, r, off, true, n, l, ev);
}

// --- Fill ------------------------------------------------------------------------------

static uint16_t toHalf(float f) { __fp16 h = f; uint16_t u; memcpy(&u, &h, 2); return u; }

// One pixel of the image's format from clEnqueueFillImage's colour.
static std::vector<uint8_t> pixelOf(cl_mem m, const void *color) {
  const float *f = (const float *)color;
  const int32_t *i = (const int32_t *)color;
  const uint32_t *u = (const uint32_t *)color;
  cl_channel_order o = m->format.image_channel_order;
  int order[4] = {0, 1, 2, 3}, count = 4;
  if (o == CL_R || o == CL_DEPTH) count = 1;
  if (o == CL_RG) count = 2;
  if (o == CL_BGRA || o == CL_sBGRA) order[0] = 2, order[2] = 0;
  bool srgb = o == CL_sRGBA || o == CL_sBGRA;
  std::vector<uint8_t> out;
  auto put = [&](auto v) { out.insert(out.end(), (uint8_t *)&v, (uint8_t *)&v + sizeof v); };
  auto norm = [](float v, float lo, float s) { return rintf((v != v ? 0 : fminf(fmaxf(v, lo), 1)) * s); };
  for (int k = 0; k < count; k++) {
    int c = order[k];
    float v = f[c];
    if (srgb && c < 3) v = v != v ? 0 : v <= 0.0031308f ? 12.92f * v : 1.055f * powf(fminf(v, 1), 1 / 2.4f) - 0.055f;
    auto clamp = [](int64_t x, int64_t lo, int64_t hi) { return std::min(std::max(x, lo), hi); };
    switch (m->format.image_channel_data_type) {
    case CL_UNORM_INT8: put((uint8_t)norm(v, 0, 255)); break;
    case CL_SNORM_INT8: put((int8_t)norm(v, -1, 127)); break;
    case CL_UNORM_INT16: put((uint16_t)norm(v, 0, 65535)); break;
    case CL_SNORM_INT16: put((int16_t)norm(v, -1, 32767)); break;
    case CL_HALF_FLOAT: put(toHalf(v)); break;
    case CL_FLOAT: put(v); break;
    case CL_SIGNED_INT8: put((int8_t)clamp(i[c], -128, 127)); break;
    case CL_SIGNED_INT16: put((int16_t)clamp(i[c], -32768, 32767)); break;
    case CL_SIGNED_INT32: put(i[c]); break;
    case CL_UNSIGNED_INT8: put((uint8_t)std::min(u[c], 255u)); break;
    case CL_UNSIGNED_INT16: put((uint16_t)std::min(u[c], 65535u)); break;
    case CL_UNSIGNED_INT32: put(u[c]); break;
    }
  }
  return out;
}
API cl_int CL_API_CALL clEnqueueFillImage(cl_command_queue q, cl_mem m, const void *color, const size_t *o, const size_t *r, cl_uint n, const cl_event *l, cl_event *ev) {
  if (cl_int e = checkImage(q, m, n, l)) return e;
  if (!color) return CL_INVALID_VALUE;
  Box b;
  if (cl_int e = checkBox(m, o, r, b)) return e;
  @autoreleasepool {
    Event e = newCommand(q, CL_COMMAND_FILL_IMAGE);
    e->mems.push_back(Ref<_cl_mem>(m));
    auto px = pixelOf(m, color);
    auto *c = q->context.get();
    e->encode = [=](Queue &mq, _cl_event &self) -> cl_int {
      Pitch t = tight(m, b);
      size_t bytes = t.slice * b.r[2];
      id<MTLBuffer> s = c->staging(bytes);
      if (!s) return CL_OUT_OF_RESOURCES;
      auto *p = (uint8_t *)s.contents;
      size_t k = std::min(bytes, px.size());
      memcpy(p, px.data(), k);
      for (; k < bytes; k *= 2) memcpy(p + k, p, std::min(k, bytes - k));
      blitImage(mq, m, b, s, 0, t, true);
      self.finish = [=] { c->recycle(s); };
      return CL_SUCCESS;
    };
    return submit(e, n, l, ev);
  }
}

// --- Mapping ---------------------------------------------------------------------------

API void *CL_API_CALL clEnqueueMapImage(cl_command_queue q, cl_mem m, cl_bool block, cl_map_flags f, const size_t *o, const size_t *r, size_t *row, size_t *slice,
                                        cl_uint n, const cl_event *l, cl_event *ev, cl_int *err) {
  auto fail = [&](cl_int e) { if (err) *err = e; return nullptr; };
  if (cl_int e = checkImage(q, m, n, l)) return fail(e);
  bool sliced = m->type == CL_MEM_OBJECT_IMAGE3D || m->type == CL_MEM_OBJECT_IMAGE1D_ARRAY || m->type == CL_MEM_OBJECT_IMAGE2D_ARRAY;
  Box b;
  if (cl_int e = checkBox(m, o, r, b)) return fail(e);
  if (!row || (sliced && !slice) || f & ~(cl_map_flags)(CL_MAP_READ | CL_MAP_WRITE | CL_MAP_WRITE_INVALIDATE_REGION) || (f & CL_MAP_WRITE_INVALIDATE_REGION && f & (CL_MAP_READ | CL_MAP_WRITE)))
    return fail(CL_INVALID_VALUE);
  if (m->flags & CL_MEM_HOST_NO_ACCESS || (f & CL_MAP_READ && m->flags & CL_MEM_HOST_WRITE_ONLY) || (f & (CL_MAP_WRITE | CL_MAP_WRITE_INVALIDATE_REGION) && m->flags & CL_MEM_HOST_READ_ONLY))
    return fail(CL_INVALID_OPERATION);
  @autoreleasepool {
    Mapping map{};
    map.flags = f;
    for (int i = 0; i < 3; i++) map.origin[i] = b.o[i], map.region[i] = b.r[i];
    map.level = b.level;
    Event e = newCommand(q, CL_COMMAND_MAP_IMAGE);
    e->mems.push_back(Ref<_cl_mem>(m));
    bool fetch = !(f & CL_MAP_WRITE_INVALIDATE_REGION);
    uint8_t *base = linear(m) ? (m->shadow ? (uint8_t *)m->host_ptr : m->contents()) : (uint8_t *)m->host_ptr;
    if (base) { // in place: the buffer's memory, or the application's
      map.row_pitch = m->row_pitch, map.slice_pitch = m->slice_pitch;
      size_t rp = b.layered_1d ? m->slice_pitch : m->row_pitch;
      map.ptr = base + b.o[0] * m->pixel + b.o[1] * rp + b.o[2] * m->slice_pitch;
      if (fetch && (!linear(m) || m->shadow)) {
        Pitch p{rp, m->slice_pitch};
        auto *ptr = (uint8_t *)map.ptr;
        e->finish = [=] { hostImage(m, b, ptr, p, false); };
        e->hold = true;
      }
    } else {
      Pitch t = tight(m, b);
      map.row_pitch = t.row, map.slice_pitch = b.layered_1d ? t.row : t.slice;
      id<MTLBuffer> s = map.staging = q->context->staging(t.slice * b.r[2], true);
      if (!s) return fail(CL_MAP_FAILURE);
      map.ptr = s.contents;
      auto *ptr = (uint8_t *)map.ptr;
      if (fetch) {
        e->direct = [=] { hostImage(m, b, ptr, t, false); };
        e->encode = [=](Queue &mq, _cl_event &) -> cl_int { blitImage(mq, m, b, s, 0, t, false); return CL_SUCCESS; };
      }
    }
    *row = map.row_pitch;
    if (slice) *slice = sliced ? map.slice_pitch : 0;
    {
      std::lock_guard lock(g_lock);
      m->maps.push_back(map);
    }
    if (cl_int x = submit(e, n, l, ev, block ? Block::Done : Block::No)) return fail(x);
    if (err) *err = CL_SUCCESS;
    return map.ptr;
  }
}

cl_int mcl::unmapImage(cl_command_queue q, cl_mem m, const Mapping &map, cl_uint n, const cl_event *l, cl_event *ev) {
  Event e = newCommand(q, CL_COMMAND_UNMAP_MEM_OBJECT);
  e->mems.push_back(Ref<_cl_mem>(m));
  Box b{{map.origin[0], map.origin[1], map.origin[2]}, {map.region[0], map.region[1], map.region[2]}, m->type == CL_MEM_OBJECT_IMAGE1D_ARRAY, map.level};
  bool store = map.flags & (CL_MAP_WRITE | CL_MAP_WRITE_INVALIDATE_REGION);
  auto *ptr = (uint8_t *)map.ptr;
  if (id<MTLBuffer> s = map.staging) {
    auto *c = q->context.get();
    Pitch t = tight(m, b);
    if (store) {
      e->direct = [=] { hostImage(m, b, ptr, t, true); c->recycle(s); };
      e->encode = [=](Queue &mq, _cl_event &) -> cl_int { blitImage(mq, m, b, s, 0, t, true); return CL_SUCCESS; };
    }
    e->finish = [=] { c->recycle(s); };
  } else if (store && (!linear(m) || m->shadow)) {
    Pitch p{b.layered_1d ? m->slice_pitch : m->row_pitch, m->slice_pitch};
    e->finish = [=] { hostImage(m, b, ptr, p, true); };
    e->hold = true;
  }
  return submit(e, n, l, ev);
}
