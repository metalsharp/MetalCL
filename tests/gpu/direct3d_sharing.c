// cl_khr_d3d11_sharing, as a Windows program:
//   x86_64-w64-mingw32-clang -I vendor/opencl-headers direct3d_sharing.c -lopencl -ld3d11 -ldxguid
// Kernels and Direct3D use the same resources in turns, and the errors that the extension
// specifies, which the conformance tests leave out.
#define COBJMACROS
#define INITGUID
#include <windows.h>
#include <d3d11.h>
#define CL_TARGET_OPENCL_VERSION 310
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <CL/cl_d3d11.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int bad;
#define CL(x) do { cl_int e_ = (x); if (e_) { printf("line %d: OpenCL error %d\n", __LINE__, e_); exit(1); } } while (0)
#define DX(x) do { HRESULT h_ = (x); if (FAILED(h_)) { printf("line %d: Direct3D error %08lx\n", __LINE__, h_); exit(1); } } while (0)
#define CHECK(x) do { if (!(x)) printf("line %d: %s\n", __LINE__, #x), bad++; } while (0)
#define ERR(want, x) do { cl_int e_ = (x); if (e_ != (want)) printf("line %d: %d, not %s\n", __LINE__, e_, #want), bad++; } while (0)
#define FN(name) name##_fn p_##name = (name##_fn)clGetExtensionFunctionAddressForPlatform(platform, #name); CHECK(p_##name)

static const char *source =
    "kernel void add(global uint *p, uint n) { p[get_global_id(0)] = p[get_global_id(0)] * 3 + n; }\n"
    "kernel void invert(read_only image2d_t s, write_only image2d_t d) { int2 p = (int2)(get_global_id(0), get_global_id(1)); write_imageui(d, p, 255 - read_imageui(s, p)); }\n"
    "kernel void fill(write_only image3d_t d) { int4 p = (int4)(get_global_id(0), get_global_id(1), get_global_id(2), 0); write_imagef(d, p, (float4)(p.x + p.y * 100 + p.z * 10000)); }\n";

static ID3D11Device *make_device(ID3D11DeviceContext **dc) {
  ID3D11Device *d = NULL;
  DX(D3D11CreateDevice(NULL, D3D_DRIVER_TYPE_HARDWARE, NULL, 0, NULL, 0, D3D11_SDK_VERSION, &d, NULL, dc));
  return d;
}

int main(void) {
  ID3D11DeviceContext *dc, *dc2;
  ID3D11Device *dev = make_device(&dc), *other = make_device(&dc2);
  cl_platform_id platform; cl_device_id device; cl_int e; cl_uint n;
  CL(clGetPlatformIDs(1, &platform, NULL)); CL(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL));
  char ext[8192]; CL(clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, sizeof ext, ext, NULL));
  CHECK(strstr(ext, "cl_khr_d3d11_sharing")); CHECK(strstr(ext, "cl_khr_d3d10_sharing"));
  FN(clGetDeviceIDsFromD3D11KHR); FN(clCreateFromD3D11BufferKHR); FN(clCreateFromD3D11Texture2DKHR); FN(clCreateFromD3D11Texture3DKHR);
  FN(clEnqueueAcquireD3D11ObjectsKHR); FN(clEnqueueReleaseD3D11ObjectsKHR);

  // Devices
  ERR(CL_SUCCESS, p_clGetDeviceIDsFromD3D11KHR(platform, CL_D3D11_DEVICE_KHR, dev, CL_PREFERRED_DEVICES_FOR_D3D11_KHR, 0, NULL, &n)); CHECK(n == 1);
  ERR(CL_INVALID_VALUE, p_clGetDeviceIDsFromD3D11KHR(platform, 1, dev, CL_PREFERRED_DEVICES_FOR_D3D11_KHR, 0, NULL, &n));
  ERR(CL_INVALID_VALUE, p_clGetDeviceIDsFromD3D11KHR(platform, CL_D3D11_DEVICE_KHR, dev, 1, 0, NULL, &n));

  // Contexts
  cl_context_properties none[] = {CL_CONTEXT_D3D11_DEVICE_KHR, 0, 0}, props[] = {CL_CONTEXT_D3D11_DEVICE_KHR, (cl_context_properties)dev, 0};
  cl_context_properties two[] = {CL_CONTEXT_D3D11_DEVICE_KHR, (cl_context_properties)dev, 0x4014 /* CL_CONTEXT_D3D10_DEVICE_KHR */, (cl_context_properties)dev, 0};
  clCreateContext(none, 1, &device, NULL, NULL, &e); ERR(CL_INVALID_D3D11_DEVICE_KHR, e);
  clCreateContext(two, 1, &device, NULL, NULL, &e); ERR(CL_INVALID_OPERATION, e);
  cl_context c = clCreateContext(props, 1, &device, NULL, NULL, &e); CL(e);
  cl_context plain = clCreateContext(NULL, 1, &device, NULL, NULL, &e); CL(e);
  cl_bool prefer = 7; CL(clGetContextInfo(c, CL_CONTEXT_D3D11_PREFER_SHARED_RESOURCES_KHR, sizeof prefer, &prefer, NULL)); CHECK(prefer == CL_FALSE);
  cl_command_queue q = clCreateCommandQueueWithProperties(c, device, NULL, &e); CL(e);
  cl_queue_properties ooo[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, 0};
  cl_command_queue q2 = clCreateCommandQueueWithProperties(c, device, ooo, &e); CL(e);
  cl_program p = clCreateProgramWithSource(c, 1, &source, NULL, &e); CL(e); CL(clBuildProgram(p, 0, NULL, NULL, NULL, NULL));
  cl_kernel add = clCreateKernel(p, "add", &e), invert = clCreateKernel(p, "invert", &e), fill = clCreateKernel(p, "fill", &e); CL(e);

  // A buffer, in an ordered and an unordered queue
  enum { N = 100000 };
  UINT *data = malloc(N * 4);
  for (int i = 0; i < N; i++) data[i] = i;
  D3D11_BUFFER_DESC bd = {N * 4, D3D11_USAGE_DEFAULT, D3D11_BIND_VERTEX_BUFFER, 0, 0, 0};
  D3D11_SUBRESOURCE_DATA init = {data, 0, 0};
  ID3D11Buffer *b, *b2, *frozen, *back; DX(ID3D11Device_CreateBuffer(dev, &bd, &init, &b)); DX(ID3D11Device_CreateBuffer(other, &bd, &init, &b2));
  bd.Usage = D3D11_USAGE_IMMUTABLE; DX(ID3D11Device_CreateBuffer(dev, &bd, &init, &frozen));
  bd.Usage = D3D11_USAGE_STAGING; bd.BindFlags = 0; bd.CPUAccessFlags = D3D11_CPU_ACCESS_READ; DX(ID3D11Device_CreateBuffer(dev, &bd, NULL, &back));
  p_clCreateFromD3D11BufferKHR(c, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, b, &e); ERR(CL_INVALID_VALUE, e);
  p_clCreateFromD3D11BufferKHR(c, CL_MEM_READ_WRITE, frozen, &e); ERR(CL_INVALID_D3D11_RESOURCE_KHR, e);
  p_clCreateFromD3D11BufferKHR(c, CL_MEM_READ_WRITE, b2, &e); ERR(CL_INVALID_D3D11_RESOURCE_KHR, e);
  p_clCreateFromD3D11BufferKHR(c, CL_MEM_READ_WRITE, NULL, &e); ERR(CL_INVALID_D3D11_RESOURCE_KHR, e);
  p_clCreateFromD3D11BufferKHR(plain, CL_MEM_READ_WRITE, b, &e); ERR(CL_INVALID_CONTEXT, e);
  p_clCreateFromD3D11BufferKHR(NULL, CL_MEM_READ_WRITE, b, &e); ERR(CL_INVALID_CONTEXT, e);
  cl_mem m = p_clCreateFromD3D11BufferKHR(c, CL_MEM_READ_WRITE, b, &e); CL(e);
  p_clCreateFromD3D11BufferKHR(c, CL_MEM_READ_WRITE, b, &e); ERR(CL_INVALID_D3D11_RESOURCE_KHR, e);
  ID3D11Resource *res = NULL; CL(clGetMemObjectInfo(m, CL_MEM_D3D11_RESOURCE_KHR, sizeof res, &res, NULL)); CHECK(res == (ID3D11Resource *)b);
  cl_mem own = clCreateBuffer(c, 0, 64, NULL, &e); CL(e);
  ERR(CL_INVALID_D3D11_RESOURCE_KHR, clGetMemObjectInfo(own, CL_MEM_D3D11_RESOURCE_KHR, sizeof res, &res, NULL));
  ERR(CL_INVALID_MEM_OBJECT, p_clEnqueueAcquireD3D11ObjectsKHR(q, 1, &own, 0, NULL, NULL));
  ERR(CL_INVALID_VALUE, p_clEnqueueAcquireD3D11ObjectsKHR(q, 1, NULL, 0, NULL, NULL));
  ERR(CL_INVALID_VALUE, p_clEnqueueAcquireD3D11ObjectsKHR(q, 0, &m, 0, NULL, NULL));
  ERR(CL_SUCCESS, p_clEnqueueAcquireD3D11ObjectsKHR(q, 0, NULL, 0, NULL, NULL));
  size_t g = N; cl_uint k = 7, x;
  CL(clSetKernelArg(add, 0, sizeof m, &m)); CL(clSetKernelArg(add, 1, sizeof k, &k));
  ERR(CL_D3D11_RESOURCE_NOT_ACQUIRED_KHR, clEnqueueNDRangeKernel(q, add, 1, NULL, &g, NULL, 0, NULL, NULL));
  ERR(CL_D3D11_RESOURCE_NOT_ACQUIRED_KHR, clEnqueueReadBuffer(q, m, CL_TRUE, 0, 4, &x, 0, NULL, NULL));
  clEnqueueMapBuffer(q, m, CL_TRUE, CL_MAP_READ, 0, 4, 0, NULL, NULL, &e); ERR(CL_D3D11_RESOURCE_NOT_ACQUIRED_KHR, e);
  ERR(CL_D3D11_RESOURCE_NOT_ACQUIRED_KHR, clEnqueueCopyBuffer(q, own, m, 0, 0, 4, 0, NULL, NULL));
  ERR(CL_D3D11_RESOURCE_NOT_ACQUIRED_KHR, clEnqueueFillBuffer(q, m, &k, 4, 0, 4, 0, NULL, NULL));
  ERR(CL_D3D11_RESOURCE_NOT_ACQUIRED_KHR, p_clEnqueueReleaseD3D11ObjectsKHR(q, 1, &m, 0, NULL, NULL));
  UINT expect[2] = {5, N - 1};
  // A predicate of the program's that says "skip": the copies must happen all the same.
  ID3D11Predicate *pred; D3D11_QUERY_DESC qd = {D3D11_QUERY_OCCLUSION_PREDICATE, 0}; DX(ID3D11Device_CreatePredicate(dev, &qd, &pred));
  ID3D11DeviceContext_Begin(dc, (ID3D11Asynchronous *)pred); ID3D11DeviceContext_End(dc, (ID3D11Asynchronous *)pred);
  for (int round = 0; round < 20; round++) {
    cl_command_queue use = round & 1 ? q2 : q;
    cl_event ev[4], rel; cl_command_type type;
    if (round > 9) ID3D11DeviceContext_SetPredication(dc, pred, FALSE);
    CL(p_clEnqueueAcquireD3D11ObjectsKHR(use, 1, &m, 0, NULL, &ev[0]));
    ERR(CL_D3D11_RESOURCE_ALREADY_ACQUIRED_KHR, p_clEnqueueAcquireD3D11ObjectsKHR(use, 1, &m, 0, NULL, NULL));
    for (int i = 0; i < 3; i++) {
      CL(clEnqueueNDRangeKernel(use, add, 1, NULL, &g, NULL, 1, &ev[i], &ev[i + 1]));
      for (int j = 0; j < 2; j++) expect[j] = expect[j] * 3 + k;
    }
    CL(p_clEnqueueReleaseD3D11ObjectsKHR(use, 1, &m, 1, &ev[3], &rel));
    CL(clGetEventInfo(ev[0], CL_EVENT_COMMAND_TYPE, sizeof type, &type, NULL)); CHECK(type == CL_COMMAND_ACQUIRE_D3D11_OBJECTS_KHR);
    CL(clGetEventInfo(rel, CL_EVENT_COMMAND_TYPE, sizeof type, &type, NULL)); CHECK(type == CL_COMMAND_RELEASE_D3D11_OBJECTS_KHR);
    for (int i = 0; i < 4; i++) clReleaseEvent(ev[i]);
    clReleaseEvent(rel);
    ID3D11Predicate *now = NULL; BOOL v; ID3D11DeviceContext_GetPredication(dc, &now, &v); CHECK(now == (round > 9 ? pred : NULL));
    if (now) ID3D11Predicate_Release(now);
    ID3D11DeviceContext_SetPredication(dc, NULL, FALSE);
    ID3D11DeviceContext_CopyResource(dc, (ID3D11Resource *)back, (ID3D11Resource *)b);
    D3D11_MAPPED_SUBRESOURCE map; DX(ID3D11DeviceContext_Map(dc, (ID3D11Resource *)back, 0, D3D11_MAP_READ, 0, &map));
    CHECK(((UINT *)map.pData)[5] == expect[0]); CHECK(((UINT *)map.pData)[N - 1] == expect[1]);
    ID3D11DeviceContext_Unmap(dc, (ID3D11Resource *)back, 0);
  }

  // Kernels read one subresource of a texture array with mipmaps, and write another
  D3D11_TEXTURE2D_DESC td = {301, 155, 3, 4, DXGI_FORMAT_R8G8B8A8_UINT, {1, 0}, D3D11_USAGE_DEFAULT, D3D11_BIND_SHADER_RESOURCE, 0, 0};
  ID3D11Texture2D *t, *tb, *odd; DX(ID3D11Device_CreateTexture2D(dev, &td, NULL, &t));
  UINT from = 1 + 2 * 3, to = 1, w = 150, h = 77;
  UCHAR *px = malloc(w * h * 4);
  for (UINT i = 0; i < w * h * 4; i++) px[i] = i * 7 + i / 600;
  ID3D11DeviceContext_UpdateSubresource(dc, (ID3D11Resource *)t, from, NULL, px, w * 4, 0);
  p_clCreateFromD3D11Texture2DKHR(c, CL_MEM_READ_ONLY, t, 12, &e); ERR(CL_INVALID_VALUE, e);
  cl_mem im[2] = {p_clCreateFromD3D11Texture2DKHR(c, CL_MEM_READ_ONLY, t, from, &e), p_clCreateFromD3D11Texture2DKHR(c, CL_MEM_WRITE_ONLY, t, to, &e)}; CL(e);
  UINT sub = 0; size_t width; CL(clGetImageInfo(im[0], CL_IMAGE_D3D11_SUBRESOURCE_KHR, sizeof sub, &sub, NULL)); CHECK(sub == from);
  CL(clGetImageInfo(im[0], CL_IMAGE_WIDTH, sizeof width, &width, NULL)); CHECK(width == w);
  size_t g2[2] = {w, h}, o3[3] = {0, 0, 0}, r3[3] = {1, 1, 1};
  ERR(CL_D3D11_RESOURCE_NOT_ACQUIRED_KHR, clEnqueueReadImage(q, im[0], CL_TRUE, o3, r3, 0, 0, &x, 0, NULL, NULL));
  CL(clSetKernelArg(invert, 0, sizeof m, &im[0])); CL(clSetKernelArg(invert, 1, sizeof m, &im[1]));
  cl_mem mixed[2] = {im[0], m};
  CL(p_clEnqueueAcquireD3D11ObjectsKHR(q, 1, &m, 0, NULL, NULL));
  ERR(CL_D3D11_RESOURCE_ALREADY_ACQUIRED_KHR, p_clEnqueueAcquireD3D11ObjectsKHR(q, 2, mixed, 0, NULL, NULL)); // and im[0] stays Direct3D's
  ERR(CL_D3D11_RESOURCE_NOT_ACQUIRED_KHR, clEnqueueNDRangeKernel(q, invert, 2, NULL, g2, NULL, 0, NULL, NULL));
  CL(p_clEnqueueReleaseD3D11ObjectsKHR(q, 1, &m, 0, NULL, NULL));
  CL(p_clEnqueueAcquireD3D11ObjectsKHR(q, 2, im, 0, NULL, NULL));
  CL(clEnqueueNDRangeKernel(q, invert, 2, NULL, g2, NULL, 0, NULL, NULL));
  CL(p_clEnqueueReleaseD3D11ObjectsKHR(q, 2, im, 0, NULL, NULL));
  td.Width = w; td.Height = h; td.MipLevels = td.ArraySize = 1; td.Usage = D3D11_USAGE_STAGING; td.BindFlags = 0; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
  DX(ID3D11Device_CreateTexture2D(dev, &td, NULL, &tb));
  D3D11_MAPPED_SUBRESOURCE map; int wrong = 0;
  ID3D11DeviceContext_CopySubresourceRegion(dc, (ID3D11Resource *)tb, 0, 0, 0, 0, (ID3D11Resource *)t, to, NULL);
  DX(ID3D11DeviceContext_Map(dc, (ID3D11Resource *)tb, 0, D3D11_MAP_READ, 0, &map));
  for (UINT y = 0; y < h; y++) for (UINT i = 0; i < w * 4; i++) wrong += ((UCHAR *)map.pData)[y * map.RowPitch + i] != 255 - px[y * w * 4 + i];
  CHECK(!wrong); ID3D11DeviceContext_Unmap(dc, (ID3D11Resource *)tb, 0);
  D3D11_TEXTURE2D_DESC od = {64, 64, 1, 1, DXGI_FORMAT_BC1_UNORM, {1, 0}, D3D11_USAGE_DEFAULT, D3D11_BIND_SHADER_RESOURCE, 0, 0};
  DX(ID3D11Device_CreateTexture2D(dev, &od, NULL, &odd));
  p_clCreateFromD3D11Texture2DKHR(c, CL_MEM_READ_ONLY, odd, 0, &e); ERR(CL_INVALID_IMAGE_FORMAT_DESCRIPTOR, e);
  od.Format = DXGI_FORMAT_R8G8B8A8_UNORM; od.SampleDesc.Count = 4; od.BindFlags = D3D11_BIND_RENDER_TARGET;
  DX(ID3D11Device_CreateTexture2D(dev, &od, NULL, &odd));
  p_clCreateFromD3D11Texture2DKHR(c, CL_MEM_READ_ONLY, odd, 0, &e); ERR(CL_INVALID_D3D11_RESOURCE_KHR, e);

  // A level of a 3D texture
  D3D11_TEXTURE3D_DESC vd = {66, 34, 18, 2, DXGI_FORMAT_R32_FLOAT, D3D11_USAGE_DEFAULT, D3D11_BIND_SHADER_RESOURCE, 0, 0};
  ID3D11Texture3D *v, *vb; DX(ID3D11Device_CreateTexture3D(dev, &vd, NULL, &v));
  cl_mem vm = p_clCreateFromD3D11Texture3DKHR(c, CL_MEM_READ_WRITE, v, 1, &e); CL(e);
  size_t g3[3] = {33, 17, 9};
  CL(clSetKernelArg(fill, 0, sizeof vm, &vm)); CL(p_clEnqueueAcquireD3D11ObjectsKHR(q, 1, &vm, 0, NULL, NULL));
  CL(clEnqueueNDRangeKernel(q, fill, 3, NULL, g3, NULL, 0, NULL, NULL)); CL(p_clEnqueueReleaseD3D11ObjectsKHR(q, 1, &vm, 0, NULL, NULL));
  vd.Width = 33; vd.Height = 17; vd.Depth = 9; vd.MipLevels = 1; vd.Usage = D3D11_USAGE_STAGING; vd.BindFlags = 0; vd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
  DX(ID3D11Device_CreateTexture3D(dev, &vd, NULL, &vb));
  ID3D11DeviceContext_CopySubresourceRegion(dc, (ID3D11Resource *)vb, 0, 0, 0, 0, (ID3D11Resource *)v, 1, NULL);
  DX(ID3D11DeviceContext_Map(dc, (ID3D11Resource *)vb, 0, D3D11_MAP_READ, 0, &map));
  for (int z = wrong = 0; z < 9; z++) for (int y = 0; y < 17; y++) for (int i = 0; i < 33; i++)
    wrong += ((float *)((char *)map.pData + z * map.DepthPitch + y * map.RowPitch))[i] != i + y * 100 + z * 10000;
  CHECK(!wrong); ID3D11DeviceContext_Unmap(dc, (ID3D11Resource *)vb, 0);

  // Releasing the memory object gives the resource back, and it can be shared again
  ID3D11Buffer_AddRef(b); ULONG before = ID3D11Buffer_Release(b);
  CL(clRetainMemObject(m)); CL(clReleaseMemObject(m)); p_clCreateFromD3D11BufferKHR(c, CL_MEM_READ_WRITE, b, &e); ERR(CL_INVALID_D3D11_RESOURCE_KHR, e);
  CL(clReleaseMemObject(m)); ID3D11Buffer_AddRef(b); ULONG after = ID3D11Buffer_Release(b); CHECK(after == before - 1);
  m = p_clCreateFromD3D11BufferKHR(c, CL_MEM_READ_ONLY, b, &e); CL(e); CL(clReleaseMemObject(m));
  puts(bad ? "FAILED" : "PASSED");
  return bad != 0;
}
