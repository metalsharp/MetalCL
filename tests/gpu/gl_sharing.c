// cl_khr_gl_sharing with WineMetalGL's library, natively:
//   gl_sharing libwinemetalgl.dylib
// Kernels and OpenGL use the same buffers and images in turns. Nothing calls clFinish before
// OpenGL goes on, so this also tests that OpenGL waits.
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <CL/cl_gl.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef unsigned GLuint, GLenum;
static void *lib, *(*proc)(const char *);
#define GL(ret, name, ...) ret (*name)(__VA_ARGS__) = (ret (*)(__VA_ARGS__))proc(#name)
#define CL(x) do { cl_int e_ = (x); if (e_) { printf("line %d: OpenCL error %d\n", __LINE__, e_); exit(1); } } while (0)
static int bad;
#define CHECK(x) do { if (!(x)) printf("line %d: %s\n", __LINE__, #x), bad++; } while (0)

static const char *source =
    "kernel void add(global uint *p, uint n) { uint v = p[get_global_id(0)]; for (uint i = 0; i < n; i++) v = v * 3 + 1; p[get_global_id(0)] = v; }\n"
    "kernel void paint(write_only image2d_t d, int k) { int2 p = (int2)(get_global_id(0), get_global_id(1)); write_imageui(d, p, (uint4)(p.x & 255, p.y, k, p.x >> 8)); }\n"
    "kernel void invert(read_only image2d_t s, global uchar4 *d) { int2 p = (int2)(get_global_id(0), get_global_id(1)); d[p.y * get_image_width(s) + p.x] = convert_uchar4_sat(read_imagef(s, p) * 255.0f); }\n"
    "kernel void sum(read_only image1d_buffer_t s, global float *d) { float4 v = read_imagef(s, (int)get_global_id(0)); d[get_global_id(0)] = v.x + v.y * 2 + v.z * 3 + v.w * 4; }\n"
    "kernel void layers(write_only image2d_array_t d) { write_imagef(d, (int4)(get_global_id(0), get_global_id(1), get_global_id(2), 0), (float4)(get_global_id(2), get_global_id(0), get_global_id(1), 1)); }\n";

int main(int argc, char **argv) {
  if (argc < 2 || !(lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL))) return puts("usage: gl_sharing libwinemetalgl.dylib"), 2;
  int (*initialize)(unsigned) = (int (*)(unsigned))dlsym(lib, "wmgl_initialize");
  void *(*create_surface)(int, int, int) = (void *(*)(int, int, int))dlsym(lib, "wmgl_surface_create_pbuffer");
  void *(*create_context)(int, void *, const int *, int *) = (void *(*)(int, void *, const int *, int *))dlsym(lib, "wmgl_context_create");
  int (*make_current)(void *, void *, void *) = (int (*)(void *, void *, void *))dlsym(lib, "wmgl_make_current");
  proc = (void *(*)(const char *))dlsym(lib, "wmgl_get_proc_address");
  int error = 0, version[] = {0x2091, 4, 0x2092, 3, 0};
  initialize(1);
  void *surface = create_surface(1, 64, 64), *gl = create_context(1, NULL, version, &error);
  if (!surface || !gl || !make_current(gl, surface, surface)) return printf("no OpenGL context: %d\n", error), 2;
  GL(void, glGenBuffers, int, GLuint *); GL(void, glBindBuffer, GLenum, GLuint); GL(void, glBufferData, GLenum, long, const void *, GLenum);
  GL(void, glBufferSubData, GLenum, long, long, const void *); GL(void, glGetBufferSubData, GLenum, long, long, void *);
  GL(void, glCopyBufferSubData, GLenum, GLenum, long, long, long);
  GL(void, glGenTextures, int, GLuint *); GL(void, glBindTexture, GLenum, GLuint);
  GL(void, glTexImage2D, GLenum, int, int, int, int, int, GLenum, GLenum, const void *);
  GL(void, glTexImage3D, GLenum, int, int, int, int, int, int, GLenum, GLenum, const void *);
  GL(void, glTexSubImage2D, GLenum, int, int, int, int, int, GLenum, GLenum, const void *); GL(void, glGetTexImage, GLenum, int, GLenum, GLenum, void *);
  GL(void, glTexBuffer, GLenum, GLenum, GLuint);
  GL(void, glGenFramebuffers, int, GLuint *); GL(void, glBindFramebuffer, GLenum, GLuint); GL(void, glFramebufferTexture2D, GLenum, GLenum, GLenum, GLuint, int);
  GL(void, glClearColor, float, float, float, float); GL(void, glClear, unsigned); GL(GLenum, glGetError, void); GL(void, glDeleteTextures, int, const GLuint *);
  GL(void, glGenRenderbuffers, int, GLuint *); GL(void, glBindRenderbuffer, GLenum, GLuint); GL(void, glRenderbufferStorage, GLenum, GLenum, int, int);
  GL(void, glFramebufferRenderbuffer, GLenum, GLenum, GLenum, GLuint);
  enum { ARRAY = 0x8892, COPY_WRITE = 0x8F37, TEX2D = 0x0DE1, ARRAY2D = 0x8C1A, TEXBUF = 0x8C2A, FBO = 0x8D40, RB = 0x8D41, COLOR0 = 0x8CE0, RGBA = 0x1908, RGBA_INT = 0x8D99, UBYTE = 0x1401, FLOAT = 0x1406 };

  cl_platform_id platform; cl_device_id device, same; cl_int e;
  CL(clGetPlatformIDs(1, &platform, NULL)); CL(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL));
  char extensions[4096]; CL(clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, sizeof extensions, extensions, NULL));
  CHECK(strstr(extensions, "cl_khr_gl_sharing"));
  cl_context_properties props[] = {CL_GL_CONTEXT_KHR, (cl_context_properties)gl, CL_CONTEXT_PLATFORM, (cl_context_properties)platform, 0};
  clGetGLContextInfoKHR_fn info = (clGetGLContextInfoKHR_fn)clGetExtensionFunctionAddressForPlatform(platform, "clGetGLContextInfoKHR");
  CL(info(props, CL_CURRENT_DEVICE_FOR_GL_CONTEXT_KHR, sizeof same, &same, NULL)); CHECK(same == device);
  cl_context c = clCreateContext(props, 1, &device, NULL, NULL, &e); CL(e);
  cl_context plain = clCreateContext(NULL, 1, &device, NULL, NULL, &e); CL(e);
  cl_command_queue q = clCreateCommandQueue(c, device, 0, &e); CL(e);
  cl_program p = clCreateProgramWithSource(c, 1, &source, NULL, &e); CL(e); CL(clBuildProgram(p, 1, &device, "-cl-std=CL3.0", NULL, NULL));

  // A buffer, many times to and fro.
  enum { N = 1 << 16 };
  static cl_uint data[N], got[N];
  for (int i = 0; i < N; i++) data[i] = i;
  GLuint buffer, copy; glGenBuffers(1, &buffer); glGenBuffers(1, &copy);
  glBindBuffer(COPY_WRITE, copy); glBufferData(COPY_WRITE, sizeof data, NULL, 0x88E8);
  glBindBuffer(ARRAY, buffer); glBufferData(ARRAY, sizeof data, data, 0x88E8);
  clCreateFromGLBuffer(plain, CL_MEM_READ_WRITE, buffer, &e); CHECK(e == CL_INVALID_CONTEXT);
  clCreateFromGLBuffer(c, CL_MEM_READ_WRITE, 999, &e); CHECK(e == CL_INVALID_GL_OBJECT);
  cl_mem m = clCreateFromGLBuffer(c, CL_MEM_READ_WRITE, buffer, &e); CL(e);
  cl_mem again = clCreateFromGLBuffer(c, CL_MEM_READ_ONLY, buffer, &e); CL(e); CL(clReleaseMemObject(again));
  size_t size; CL(clGetMemObjectInfo(m, CL_MEM_SIZE, sizeof size, &size, NULL)); CHECK(size == sizeof data);
  cl_gl_object_type type; cl_GLuint name; CL(clGetGLObjectInfo(m, &type, &name)); CHECK(type == CL_GL_OBJECT_BUFFER && name == buffer);
  cl_kernel add = clCreateKernel(p, "add", &e); CL(e);
  size_t g[3] = {N, 1, 1};
  for (cl_uint round = 0; round < 50; round++) {
    cl_uint n = 20000 + round;
    CL(clEnqueueAcquireGLObjects(q, 1, &m, 0, NULL, NULL));
    CL(clSetKernelArg(add, 0, sizeof m, &m)); CL(clSetKernelArg(add, 1, 4, &n));
    CL(clEnqueueNDRangeKernel(q, add, 1, NULL, g, NULL, 0, NULL, NULL));
    CL(clEnqueueReleaseGLObjects(q, 1, &m, 0, NULL, NULL));
    for (int i = 0; i < N; i += 997) for (cl_uint k = 0; k < n; k++) data[i] = data[i] * 3 + 1;
    if (round & 1) glGetBufferSubData(ARRAY, 0, sizeof got, got); // read by the CPU, or copied by the GPU first
    else glCopyBufferSubData(ARRAY, COPY_WRITE, 0, 0, sizeof got), glGetBufferSubData(COPY_WRITE, 0, sizeof got, got);
    int wrong = 0;
    for (int i = 0; i < N; i += 997) wrong += got[i] != data[i];
    if (wrong) printf("round %u: %d wrong\n", round, wrong), bad++;
    data[0] = round; glBufferSubData(ARRAY, 0, 4, data); // and OpenGL writes
  }

  // A texture: kernels write it, then OpenGL clears it and a kernel reads that.
  enum { W = 300, H = 200 };
  static unsigned char texels[H][W][4], back[H][W][4];
  for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) for (int k = 0; k < 4; k++) texels[y][x][k] = x * 7 + y * 13 + k * 50;
  GLuint t[3]; glGenTextures(3, t);
  glBindTexture(TEX2D, t[0]); glTexImage2D(TEX2D, 0, 0x8D7C /* RGBA8UI */, W, H, 0, RGBA_INT, UBYTE, texels);
  glBindTexture(TEX2D, t[1]); glTexImage2D(TEX2D, 0, 0x8058 /* RGBA8 */, W, H, 0, RGBA, UBYTE, texels);
  cl_mem ui = clCreateFromGLTexture(c, CL_MEM_READ_WRITE, TEX2D, 0, t[0], &e); CL(e);
  cl_mem un = clCreateFromGLTexture(c, CL_MEM_READ_WRITE, TEX2D, 0, t[1], &e); CL(e);
  clCreateFromGLTexture(c, CL_MEM_READ_WRITE, TEX2D, 3, t[1], &e); CHECK(e == CL_INVALID_MIP_LEVEL);
  cl_image_format f; CL(clGetImageInfo(un, CL_IMAGE_FORMAT, sizeof f, &f, NULL)); CHECK(f.image_channel_order == CL_RGBA && f.image_channel_data_type == CL_UNORM_INT8);
  size_t o[3] = {0}, r[3] = {W, H, 1};
  cl_mem both[] = {ui, un};
  CL(clEnqueueAcquireGLObjects(q, 2, both, 0, NULL, NULL));
  CL(clEnqueueReadImage(q, un, CL_TRUE, o, r, 0, 0, back, 0, NULL, NULL)); CHECK(!memcmp(back, texels, sizeof back));
  cl_kernel paint = clCreateKernel(p, "paint", &e), invert = clCreateKernel(p, "invert", &e); CL(e);
  cl_int k = 77; CL(clSetKernelArg(paint, 0, sizeof ui, &ui)); CL(clSetKernelArg(paint, 1, 4, &k));
  CL(clEnqueueNDRangeKernel(q, paint, 2, NULL, r, NULL, 0, NULL, NULL));
  CL(clEnqueueReleaseGLObjects(q, 2, both, 0, NULL, NULL));
  glBindTexture(TEX2D, t[0]); glGetTexImage(TEX2D, 0, RGBA_INT, UBYTE, back);
  int wrong = 0;
  for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) wrong += back[y][x][0] != (x & 255) || back[y][x][1] != y || back[y][x][2] != 77 || back[y][x][3] != x >> 8;
  CHECK(!wrong);
  GLuint fbo; glGenFramebuffers(1, &fbo); glBindFramebuffer(FBO, fbo); glFramebufferTexture2D(FBO, COLOR0, TEX2D, t[1], 0);
  glClearColor(0.2f, 0.4f, 0.6f, 0.8f); glClear(0x4000);
  cl_mem out = clCreateBuffer(c, 0, sizeof back, NULL, &e); CL(e);
  CL(clSetKernelArg(invert, 0, sizeof un, &un)); CL(clSetKernelArg(invert, 1, sizeof out, &out));
  CL(clEnqueueAcquireGLObjects(q, 1, &un, 0, NULL, NULL)); CL(clEnqueueNDRangeKernel(q, invert, 2, NULL, r, NULL, 0, NULL, NULL));
  CL(clEnqueueReleaseGLObjects(q, 1, &un, 0, NULL, NULL)); CL(clEnqueueReadBuffer(q, out, CL_TRUE, 0, sizeof back, back, 0, NULL, NULL));
  wrong = 0;
  for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) wrong += memcmp(back[y][x], "\x33\x66\x99\xcc", 4) != 0;
  CHECK(!wrong);

  // An array's layers, a renderbuffer, and a buffer texture.
  static float texel[4][16][32][4];
  glBindTexture(ARRAY2D, t[2]); glTexImage3D(ARRAY2D, 0, 0x8814 /* RGBA32F */, 32, 16, 4, 0, RGBA, FLOAT, NULL);
  cl_mem arr = clCreateFromGLTexture(c, CL_MEM_WRITE_ONLY, ARRAY2D, 0, t[2], &e); CL(e);
  cl_kernel layers = clCreateKernel(p, "layers", &e); CL(e); CL(clSetKernelArg(layers, 0, sizeof arr, &arr));
  size_t g3[3] = {32, 16, 4}; CL(clEnqueueAcquireGLObjects(q, 1, &arr, 0, NULL, NULL));
  CL(clEnqueueNDRangeKernel(q, layers, 3, NULL, g3, NULL, 0, NULL, NULL)); CL(clEnqueueReleaseGLObjects(q, 1, &arr, 0, NULL, NULL));
  glGetTexImage(ARRAY2D, 0, RGBA, FLOAT, texel); wrong = 0;
  for (int z = 0; z < 4; z++) for (int y = 0; y < 16; y++) for (int x = 0; x < 32; x++) wrong += texel[z][y][x][0] != z || texel[z][y][x][1] != x || texel[z][y][x][2] != y;
  CHECK(!wrong);
  GLuint rb; glGenRenderbuffers(1, &rb); glBindRenderbuffer(RB, rb); glRenderbufferStorage(RB, 0x8058, W, H); glFramebufferRenderbuffer(FBO, COLOR0, RB, rb);
  glClear(0x4000);
  cl_mem rbm = clCreateFromGLRenderbuffer(c, CL_MEM_READ_WRITE, rb, &e); CL(e); CL(clEnqueueAcquireGLObjects(q, 1, &rbm, 0, NULL, NULL));
  CL(clEnqueueReadImage(q, rbm, CL_TRUE, o, r, 0, 0, back, 0, NULL, NULL)); CHECK(!memcmp(back[H - 1][W - 1], "\x33\x66\x99\xcc", 4));
  CL(clEnqueueReleaseGLObjects(q, 1, &rbm, 0, NULL, NULL));
  static float values[1024], sums[256];
  for (int i = 0; i < 1024; i++) values[i] = i * 0.5f;
  GLuint vb, bt; glGenBuffers(1, &vb); glBindBuffer(TEXBUF, vb); glBufferData(TEXBUF, sizeof values, values, 0x88E8);
  glGenTextures(1, &bt); glBindTexture(TEXBUF, bt); glTexBuffer(TEXBUF, 0x8814, vb);
  cl_mem tb = clCreateFromGLTexture(c, CL_MEM_READ_ONLY, TEXBUF, 0, bt, &e); CL(e);
  cl_kernel sum = clCreateKernel(p, "sum", &e); CL(e); CL(clSetKernelArg(sum, 0, sizeof tb, &tb)); CL(clSetKernelArg(sum, 1, sizeof out, &out));
  g[0] = 256; CL(clEnqueueAcquireGLObjects(q, 1, &tb, 0, NULL, NULL)); CL(clEnqueueNDRangeKernel(q, sum, 1, NULL, g, NULL, 0, NULL, NULL));
  CL(clEnqueueReleaseGLObjects(q, 1, &tb, 0, NULL, NULL)); CL(clEnqueueReadBuffer(q, out, CL_TRUE, 0, sizeof sums, sums, 0, NULL, NULL)); wrong = 0;
  for (int i = 0; i < 256; i++) wrong += sums[i] != (40.0f * i + 20.0f) * 0.5f;
  CHECK(!wrong);

  // OpenCL's objects outlive OpenGL's names.
  glDeleteTextures(1, &t[1]); CL(clEnqueueReadImage(q, un, CL_TRUE, o, r, 0, 0, back, 0, NULL, NULL)); CHECK(!memcmp(back[5][5], "\x33\x66\x99\xcc", 4));
  CHECK(glGetError() == 0);
  cl_mem all[] = {m, ui, un, arr, rbm, tb, out};
  for (int i = 0; i < 7; i++) CL(clReleaseMemObject(all[i]));
  puts(bad ? "FAILED" : "PASS");
  return bad != 0;
}
