// The same work on two OpenCL implementations:  bench LIBRARY [filter]
//   bench /System/Library/Frameworks/OpenCL.framework/OpenCL
//   bench build/arm64/lib/libMetalCL.dylib
// Prints "name value unit" lines; compare.py runs both and compares them. Times are the best
// of several runs. Every kernel's result is reduced to a checksum, printed to standard error,
// so that a fast but wrong answer shows.
#define CL_TARGET_OPENCL_VERSION 120
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#include <CL/cl.h>
#include <dlfcn.h>
#include <mach/mach_time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FUNCS(X) X(clGetPlatformIDs) X(clGetDeviceIDs) X(clGetDeviceInfo) X(clCreateContext) X(clCreateCommandQueue) \
  X(clCreateProgramWithSource) X(clBuildProgram) X(clGetProgramBuildInfo) X(clCreateKernel) X(clSetKernelArg) \
  X(clCreateBuffer) X(clCreateImage) X(clCreateSampler) X(clEnqueueNDRangeKernel) X(clEnqueueReadBuffer) X(clEnqueueWriteBuffer) \
  X(clEnqueueCopyBuffer) X(clEnqueueFillBuffer) X(clEnqueueMapBuffer) X(clEnqueueUnmapMemObject) X(clFinish) X(clFlush) \
  X(clReleaseMemObject) X(clReleaseProgram) X(clReleaseKernel) X(clEnqueueWriteImage) X(clReleaseEvent) X(clWaitForEvents)
#define DECL(f) static __typeof__(&f) p_##f;
FUNCS(DECL)

static cl_context ctx;
static cl_command_queue q;
static cl_device_id dev;
static const char *filter;

static double now(void) {
  static mach_timebase_info_data_t tb;
  if (!tb.denom) mach_timebase_info(&tb);
  return mach_absolute_time() * (double)tb.numer / tb.denom * 1e-9;
}
static void check(cl_int e, const char *what) {
  if (e) { fprintf(stderr, "%s: error %d\n", what, e); exit(1); }
}
static int wanted(const char *n) { return !filter || strstr(n, filter); }
static void report(const char *name, double v, const char *unit) { printf("%-28s %12.4g %s\n", name, v, unit); fflush(stdout); }

static cl_kernel build(const char *src, const char *name, const char *opts) {
  cl_int e;
  cl_program p = p_clCreateProgramWithSource(ctx, 1, &src, NULL, &e);
  check(e, "create program");
  if ((e = p_clBuildProgram(p, 1, &dev, opts, NULL, NULL))) {
    static char log[65536];
    p_clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
    fprintf(stderr, "%s\n%s\n", name, log);
    exit(1);
  }
  cl_kernel k = p_clCreateKernel(p, name, &e);
  check(e, name);
  return k;
}
static cl_mem buffer(size_t n, int random) {
  cl_int e;
  cl_mem m = p_clCreateBuffer(ctx, CL_MEM_READ_WRITE, n, NULL, &e);
  check(e, "create buffer");
  unsigned *d = malloc(n), s = 12345;
  for (size_t i = 0; i < n / 4; i++) {
    s = s * 1664525u + 1013904223u;
    float f = (s >> 8) / 16777216.0f;
    if (random == 1) memcpy(&d[i], &f, 4); else d[i] = random ? s : 0;
  }
  check(p_clEnqueueWriteBuffer(q, m, CL_TRUE, 0, n, d, 0, NULL, NULL), "write");
  free(d);
  return m;
}
static void checksum(const char *name, cl_mem m, size_t n) {
  float *d = malloc(n);
  check(p_clEnqueueReadBuffer(q, m, CL_TRUE, 0, n, d, 0, NULL, NULL), "read");
  double s = 0; unsigned x = 0;
  for (size_t i = 0; i < n / 4; i++) { if (d[i] == d[i] && d[i] < 1e30f && d[i] > -1e30f) s += d[i]; x = x * 31 + ((unsigned *)d)[i]; }
  fprintf(stderr, "# %-26s sum %.6g bits %08x\n", name, s, x);
  free(d);
}
static double run(cl_kernel k, int dims, const size_t *g, const size_t *l, int reps) {
  double best = 1e9;
  for (int i = 0; i < reps; i++) {
    double t = now();
    check(p_clEnqueueNDRangeKernel(q, k, dims, NULL, g, l, 0, NULL, NULL), "enqueue");
    check(p_clFinish(q), "finish");
    t = now() - t;
    if (t < best) best = t;
  }
  return best;
}
#define ARG(k, i, v) check(p_clSetKernelArg(k, i, sizeof(v), &v), "set arg")

static const char *kernels =
"__kernel void empty(__global uint *a) { if (get_global_id(0) == 0xffffffffu) a[0] = 1; }\n"
"__kernel void bump(__global uint *a) { a[get_global_id(0)]++; }\n"
"#define M4 y = mad(x, y, b); x = mad(y, x, b); y = mad(x, y, b); x = mad(y, x, b);\n"
"#define M16 M4 M4 M4 M4\n"
"__kernel void flops(__global float *o, float b) { float x = b, y = (float)get_global_id(0) * 1e-7f;\n"
" for (int i = 0; i < 64; i++) { M16 } o[get_global_id(0)] = x + y; }\n"
"__kernel void flops4(__global float4 *o, float b) { float4 x = b, y = (float4)((float)get_global_id(0)) * 1e-7f;\n"
" for (int i = 0; i < 64; i++) { M16 } o[get_global_id(0)] = x + y; }\n"
"#undef M4\n#define M4 y = x * y + b; x = y * x + b; y = x * y + b; x = y * x + b;\n"
"__kernel void iops(__global int *o, int b) { int x = b, y = get_global_id(0);\n"
" for (int i = 0; i < 64; i++) { M16 } o[get_global_id(0)] = x + y; }\n"
"__kernel void lops(__global long *o, int b) { long x = b, y = get_global_id(0);\n"
" for (int i = 0; i < 16; i++) { M16 } o[get_global_id(0)] = x + y; }\n"
"__kernel void readbw(__global const float4 *a, __global float4 *o) { float4 s = 0; size_t i = get_global_id(0) * 64;\n"
" for (int k = 0; k < 64; k++) s += a[i + k]; o[get_global_id(0)] = s; }\n"
"__kernel void triad(__global const float *a, __global const float *b, __global float *c, float s) { size_t i = get_global_id(0); c[i] = a[i] + s * b[i]; }\n"
"__kernel void randread(__global const uint *a, __global uint *o, uint mask) { uint s = get_global_id(0) * 2654435761u, t = 0;\n"
" for (int k = 0; k < 64; k++) { uint v = a[(s >> 4) & mask]; t += v; s = s * 1664525u + v + 1u; } o[get_global_id(0)] = t; }\n"
"__kernel void math(__global const float *a, __global float *o) { size_t i = get_global_id(0); float x = a[i];\n"
" for (int k = 0; k < 8; k++) x = sin(x) * cos(x + 1.0f) + exp(-x * x) + sqrt(fabs(x)) + log(x * x + 1.5f) + pow(fabs(x) + 0.5f, 1.3f); o[i] = x; }\n"
"__kernel void nmath(__global const float *a, __global float *o) { size_t i = get_global_id(0); float x = a[i];\n"
" for (int k = 0; k < 8; k++) x = native_sin(x) * native_cos(x + 1.0f) + native_exp(-x * x) + native_sqrt(fabs(x)) + native_log(x * x + 1.5f) + native_powr(fabs(x) + 0.5f, 1.3f); o[i] = x; }\n"
"__kernel void divide(__global const float *a, __global float *o) { size_t i = get_global_id(0); float x = a[i] + 1.0f, y = 1.1f;\n"
" for (int k = 0; k < 64; k++) { y = x / y + 1.0f; x = y / x + 0.5f; } o[i] = x; }\n"
"__kernel void nbody(__global const float4 *p, __global float4 *o, int n) { size_t i = get_global_id(0); float4 me = p[i]; float3 f = 0;\n"
" for (int j = 0; j < n; j++) { float4 b = p[j]; float3 d = b.xyz - me.xyz; float r = rsqrt(dot(d, d) + 0.01f); f += d * (b.w * r * r * r); } o[i] = (float4)(f, 0); }\n"
"__kernel void matmul(__global const float *a, __global const float *b, __global float *c, int n) { int x = get_global_id(0), y = get_global_id(1); float s = 0;\n"
" for (int k = 0; k < n; k++) s += a[y * n + k] * b[k * n + x]; c[y * n + x] = s; }\n"
"__kernel void reduce(__global const float *a, __global float *o, __local float *t) { size_t l = get_local_id(0), n = get_local_size(0); t[l] = a[get_global_id(0)];\n"
" barrier(CLK_LOCAL_MEM_FENCE); for (size_t h = n / 2; h; h >>= 1) { if (l < h) t[l] += t[l + h]; barrier(CLK_LOCAL_MEM_FENCE); } if (!l) o[get_group_id(0)] = t[0]; }\n"
"__kernel void localsum(__global float *o) { __local float t[256]; size_t l = get_local_id(0); t[l] = l; barrier(CLK_LOCAL_MEM_FENCE); float s = 0;\n"
" for (int r = 0; r < 4; r++) for (int i = 0; i < 256; i++) s += t[(i + l) & 255]; o[get_global_id(0)] = s; }\n"
"__kernel void histogram(__global const uint *a, __global uint *h) { atomic_inc(&h[a[get_global_id(0)] >> 24]); }\n"
"__kernel void blur(__read_only image2d_t s, __write_only image2d_t d, sampler_t m) { int2 p = (int2)(get_global_id(0), get_global_id(1)); float4 c = 0;\n"
" for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) c += read_imagef(s, m, p + (int2)(x, y)); write_imagef(d, p, c / 25.0f); }\n"
"__kernel void stencil(__global const float *a, __global float *o, int w) { int x = get_global_id(0) + 1, y = get_global_id(1) + 1; int i = y * w + x;\n"
" o[i] = 0.5f * a[i] + 0.125f * (a[i - 1] + a[i + 1] + a[i - w] + a[i + w]); }\n"
"__kernel void mandel(__global uint *o, int w) { int px = get_global_id(0), py = get_global_id(1); float cx = px * 3.0f / w - 2.0f, cy = py * 3.0f / w - 1.5f, x = 0, y = 0; uint n = 0;\n"
" while (n < 512 && x * x + y * y < 4.0f) { float t = x * x - y * y + cx; y = 2 * x * y + cy; x = t; n++; } o[py * w + px] = n; }\n"
"#define ROR(x, n) rotate(x, (uint)(32 - (n)))\n"
"__constant uint K[64] = {0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};\n"
"__kernel void sha256(__global uint *o) { uint w[16]; for (int i = 0; i < 16; i++) w[i] = 0; w[0] = get_global_id(0); w[1] = 0x80000000u; w[15] = 32;\n"
" uint a = 0x6a09e667, b = 0xbb67ae85, c = 0x3c6ef372, d = 0xa54ff53a, e = 0x510e527f, f = 0x9b05688c, g = 0x1f83d9ab, h = 0x5be0cd19;\n"
" for (int i = 0; i < 64; i++) { if (i >= 16) { uint x = w[(i + 1) & 15], y = w[(i + 14) & 15]; w[i & 15] += (ROR(x, 7) ^ ROR(x, 18) ^ (x >> 3)) + w[(i + 9) & 15] + (ROR(y, 17) ^ ROR(y, 19) ^ (y >> 10)); }\n"
"  uint t = h + (ROR(e, 6) ^ ROR(e, 11) ^ ROR(e, 25)) + bitselect(g, f, e) + K[i] + w[i & 15], u = (ROR(a, 2) ^ ROR(a, 13) ^ ROR(a, 22)) + bitselect(a, b, a ^ c);\n"
"  h = g; g = f; f = e; e = d + t; d = c; c = b; b = a; a = t + u; } o[get_global_id(0)] = a ^ h; }\n";

int main(int argc, char **argv) {
  if (argc < 2) return fprintf(stderr, "usage: bench LIBRARY [filter]\n"), 2;
  void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!lib) return fprintf(stderr, "%s\n", dlerror()), 1;
#define LOAD(f) if (!(p_##f = (__typeof__(p_##f))dlsym(lib, #f))) return fprintf(stderr, "no %s\n", #f), 1;
  FUNCS(LOAD)
  filter = argc > 2 ? argv[2] : NULL;
  cl_platform_id plat; cl_int e; char name[256];
  check(p_clGetPlatformIDs(1, &plat, NULL), "platform");
  check(p_clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL), "device");
  p_clGetDeviceInfo(dev, CL_DEVICE_VERSION, sizeof name, name, NULL);
  fprintf(stderr, "# %s\n", name);
  ctx = p_clCreateContext(NULL, 1, &dev, NULL, NULL, &e); check(e, "context");
  q = p_clCreateCommandQueue(ctx, dev, 0, &e); check(e, "queue");

  // Building: a source the cache has not seen, then (for a driver with a cache) one it has.
  if (wanted("build")) {
    size_t n = strlen(kernels) + 64; char *src = malloc(n);
    snprintf(src, n, "// %llu\n%s", (unsigned long long)mach_absolute_time(), kernels);
    double t = now(); cl_kernel k = build(src, "sha256", ""); report("build.first", (now() - t) * 1e3, "ms");
    (void)k;
    t = now(); build(src, "sha256", ""); report("build.again", (now() - t) * 1e3, "ms");
    const char *small = "__kernel void f(__global int *a) { a[get_global_id(0)] = 1; }\n";
    snprintf(src, n, "// %llu\n%s", (unsigned long long)mach_absolute_time(), small);
    t = now(); build(src, "f", ""); report("build.small", (now() - t) * 1e3, "ms");
  }
  size_t g1 = 1 << 20;
  cl_mem small = buffer(4096, 0);
  if (wanted("dispatch")) {
    cl_kernel k = build(kernels, "empty", ""), b = build(kernels, "bump", ""); size_t one = 1, some = 64; double t, best = 1e9;
    ARG(k, 0, small); ARG(b, 0, small);
    run(k, 1, &one, NULL, 100);
    for (int r = 0; r < 20; r++) { t = now(); for (int i = 0; i < 50; i++) { p_clEnqueueNDRangeKernel(q, k, 1, NULL, &one, NULL, 0, NULL, NULL); p_clFinish(q); } t = (now() - t) / 50; if (t < best) best = t; }
    report("dispatch.roundtrip", best * 1e6, "us");
    best = 1e9;
    for (int r = 0; r < 10; r++) { t = now(); for (int i = 0; i < 5000; i++) { ARG(b, 0, small); p_clEnqueueNDRangeKernel(q, b, 1, NULL, &some, NULL, 0, NULL, NULL); } p_clFinish(q); t = (now() - t) / 5000; if (t < best) best = t; }
    report("dispatch.batched", best * 1e6, "us");
    checksum("dispatch", small, 256);
  }
  if (wanted("transfer")) {
    size_t n = 256 << 20; cl_mem a = buffer(n, 2), b = buffer(n, 0); void *h = malloc(n); memset(h, 1, n); double t, w = 1e9, r = 1e9, c = 1e9, f = 1e9, s = 1e9, m = 1e9; cl_uint pat = 7;
    for (int i = 0; i < 8; i++) {
      t = now(); p_clEnqueueWriteBuffer(q, a, CL_TRUE, 0, n, h, 0, NULL, NULL); t = now() - t; if (t < w) w = t;
      t = now(); p_clEnqueueReadBuffer(q, a, CL_TRUE, 0, n, h, 0, NULL, NULL); t = now() - t; if (t < r) r = t;
      t = now(); p_clEnqueueCopyBuffer(q, a, b, 0, 0, n, 0, NULL, NULL); p_clFinish(q); t = now() - t; if (t < c) c = t;
      t = now(); p_clEnqueueFillBuffer(q, b, &pat, 4, 0, n, 0, NULL, NULL); p_clFinish(q); t = now() - t; if (t < f) f = t;
      t = now(); for (int j = 0; j < 100; j++) p_clEnqueueReadBuffer(q, a, CL_TRUE, j * 64, 64, h, 0, NULL, NULL); t = (now() - t) / 100; if (t < s) s = t;
      t = now(); for (int j = 0; j < 100; j++) { void *p = p_clEnqueueMapBuffer(q, a, CL_TRUE, CL_MAP_WRITE, 0, n, 0, NULL, NULL, NULL); p_clEnqueueUnmapMemObject(q, a, p, 0, NULL, NULL); } p_clFinish(q); t = (now() - t) / 100; if (t < m) m = t;
    }
    report("transfer.write", n / w * 1e-9, "GB/s"); report("transfer.read", n / r * 1e-9, "GB/s");
    report("transfer.copy", n / c * 1e-9, "GB/s"); report("transfer.fill", n / f * 1e-9, "GB/s");
    report("transfer.read64", s * 1e6, "us"); report("transfer.map", m * 1e6, "us");
    free(h); p_clReleaseMemObject(a); p_clReleaseMemObject(b);
  }
  cl_mem in = buffer(64 << 20, 1), in2 = buffer(64 << 20, 1), ints = buffer(64 << 20, 2), out = buffer(64 << 20, 0);
  float fb = 0.999f; int ib = 3;
  struct { const char *name, *kernel, *opts; double flop; } alu[] = {
    {"alu.float", "flops", "", 64 * 16 * 2}, {"alu.float.fast", "flops", "-cl-fast-relaxed-math", 64 * 16 * 2}, {"alu.float4", "flops4", "", 64 * 16 * 8},
    {"alu.int", "iops", "", 64 * 16 * 2}, {"alu.long", "lops", "", 16 * 16 * 2}};
  for (int i = 0; i < 5; i++) if (wanted(alu[i].name)) {
    cl_kernel k = build(kernels, alu[i].kernel, alu[i].opts); size_t g = 4 << 20; ARG(k, 0, out); if (i < 3) ARG(k, 1, fb); else ARG(k, 1, ib);
    report(alu[i].name, g * alu[i].flop / run(k, 1, &g, NULL, 10) * 1e-9, "Gop/s"); checksum(alu[i].name, out, 16 << 20);
  }
#define BENCH1(NAME, KERNEL, OPTS, G, L, VALUE, UNIT, BYTES, ...) \
  if (wanted(NAME)) { cl_kernel k = build(kernels, KERNEL, OPTS); size_t g = G, l = L; __VA_ARGS__; \
    double t = run(k, 1, &g, l ? &l : NULL, 10); report(NAME, VALUE, UNIT); checksum(NAME, out, BYTES); }
#define BENCH2(NAME, KERNEL, OPTS, W, H, VALUE, UNIT, BYTES, ...) \
  if (wanted(NAME)) { cl_kernel k = build(kernels, KERNEL, OPTS); size_t g[2] = {W, H}; __VA_ARGS__; \
    double t = run(k, 2, g, NULL, 10); report(NAME, VALUE, UNIT); checksum(NAME, out, BYTES); }
  BENCH1("memory.read", "readbw", "", 65536, 0, (64 << 20) / t * 1e-9, "GB/s", 1 << 20, ARG(k, 0, in); ARG(k, 1, out))
  BENCH1("memory.triad", "triad", "", 16 << 20, 0, (192 << 20) / t * 1e-9, "GB/s", 64 << 20, ARG(k, 0, in); ARG(k, 1, in2); ARG(k, 2, out); ARG(k, 3, fb))
  cl_uint mask = (16 << 20) - 1;
  BENCH1("memory.random", "randread", "", g1, 0, g1 * 64 / t * 1e-9, "Gread/s", 4 << 20, ARG(k, 0, ints); ARG(k, 1, out); ARG(k, 2, mask))
  BENCH1("memory.local", "localsum", "", g1, 256, g1 * 4096. / t * 1e-9, "GB/s", 4 << 20, ARG(k, 0, out))
  BENCH1("math.precise", "math", "", 4 << 20, 0, g1 * 4 * 8 * 6 / t * 1e-9, "Gcall/s", 16 << 20, ARG(k, 0, in); ARG(k, 1, out))
  BENCH1("math.fast", "math", "-cl-fast-relaxed-math", 4 << 20, 0, g1 * 4 * 8 * 6 / t * 1e-9, "Gcall/s", 16 << 20, ARG(k, 0, in); ARG(k, 1, out))
  BENCH1("math.native", "nmath", "", 4 << 20, 0, g1 * 4 * 8 * 6 / t * 1e-9, "Gcall/s", 16 << 20, ARG(k, 0, in); ARG(k, 1, out))
  BENCH1("math.divide", "divide", "", 4 << 20, 0, g1 * 4 * 128. / t * 1e-9, "Gdiv/s", 16 << 20, ARG(k, 0, in); ARG(k, 1, out))
  cl_int nb = 16384;
  BENCH1("app.nbody", "nbody", "", 16384, 0, 16384. * 16384 / t * 1e-9, "Ginter/s", 16384 * 16, ARG(k, 0, in); ARG(k, 1, out); ARG(k, 2, nb))
  BENCH1("app.nbody.fast", "nbody", "-cl-fast-relaxed-math", 16384, 0, 16384. * 16384 / t * 1e-9, "Ginter/s", 16384 * 16, ARG(k, 0, in); ARG(k, 1, out); ARG(k, 2, nb))
  cl_int mn = 1024, mw = 2048;
  BENCH2("app.matmul", "matmul", "", 1024, 1024, 2. * 1024 * 1024 * 1024 / t * 1e-9, "Gflop/s", 4 << 20, ARG(k, 0, in); ARG(k, 1, in2); ARG(k, 2, out); ARG(k, 3, mn))
  BENCH1("app.reduce", "reduce", "", 16 << 20, 256, (64 << 20) / t * 1e-9, "GB/s", 256 << 10, ARG(k, 0, in); ARG(k, 1, out); p_clSetKernelArg(k, 2, 1024, NULL))
  BENCH2("app.stencil", "stencil", "", 2046, 2046, 2046. * 2046 / t * 1e-9, "Gcell/s", 16 << 20, ARG(k, 0, in); ARG(k, 1, out); ARG(k, 2, mw))
  BENCH2("app.mandelbrot", "mandel", "", 2048, 2048, 2048. * 2048 / t * 1e-9, "Gpixel/s", 16 << 20, ARG(k, 0, out); ARG(k, 1, mw))
  BENCH1("app.sha256", "sha256", "", 16 << 20, 0, (16 << 20) / t * 1e-9, "Ghash/s", 64 << 20, ARG(k, 0, out))
  if (wanted("app.histogram")) {
    cl_kernel k = build(kernels, "histogram", ""); size_t g = 16 << 20; cl_mem h = buffer(1024, 0); ARG(k, 0, ints); ARG(k, 1, h);
    report("app.histogram", g / run(k, 1, &g, NULL, 10) * 1e-9, "Gatomic/s"); checksum("app.histogram", h, 1024);
  }
  if (wanted("app.blur")) {
    cl_kernel k = build(kernels, "blur", ""); size_t g[2] = {2048, 2048}, o[3] = {0, 0, 0}, r[3] = {2048, 2048, 1};
    cl_image_format f = {CL_RGBA, CL_UNORM_INT8}; cl_image_desc d = {.image_type = CL_MEM_OBJECT_IMAGE2D, .image_width = 2048, .image_height = 2048};
    cl_mem a = p_clCreateImage(ctx, CL_MEM_READ_ONLY, &f, &d, NULL, &e), b = p_clCreateImage(ctx, CL_MEM_WRITE_ONLY, &f, &d, NULL, &e); check(e, "image");
    unsigned char *px = malloc(16 << 20); for (int i = 0; i < 16 << 20; i++) px[i] = i * 7 >> 3;
    check(p_clEnqueueWriteImage(q, a, CL_TRUE, o, r, 0, 0, px, 0, NULL, NULL), "write image");
    cl_sampler s = p_clCreateSampler(ctx, CL_FALSE, CL_ADDRESS_CLAMP_TO_EDGE, CL_FILTER_NEAREST, &e); check(e, "sampler");
    ARG(k, 0, a); ARG(k, 1, b); ARG(k, 2, s);
    report("app.blur", 2048. * 2048 / run(k, 2, g, NULL, 10) * 1e-9, "Gpixel/s");
  }
  return 0;
}
