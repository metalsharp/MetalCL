// How fast double precision is, which the compiler makes of integers (src/core/kernellib/softfloat.cl):
//   doubles LIBMETALCL [filter]
// Prints a line for each test: its name, the rate, the unit, and a checksum of the results. doubles.py runs
// this with two builds of MetalCL in turns, compares the rates, and checks that the results are the same.
// A kernel that cannot be made has the rate 0 and "failed" for a checksum.
// Times are the GPU's own, from profiling events, the best of at least ten runs of a kernel; build.* is
// the processor's time. The operands are ordinary numbers, as programs have them.
#define CL_TARGET_OPENCL_VERSION 120
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#include <CL/cl.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define FUNCS(X) X(clGetPlatformIDs) X(clGetDeviceIDs) X(clGetDeviceInfo) X(clCreateContext) X(clCreateCommandQueue) \
  X(clCreateProgramWithSource) X(clBuildProgram) X(clGetProgramBuildInfo) X(clCreateKernel) X(clSetKernelArg) \
  X(clCreateBuffer) X(clEnqueueNDRangeKernel) X(clEnqueueReadBuffer) X(clWaitForEvents) X(clGetEventProfilingInfo) \
  X(clReleaseEvent) X(clReleaseKernel) X(clReleaseProgram)
#define DECLARE(f) static __typeof__(&f) p_##f;
FUNCS(DECLARE)

static cl_context ctx; static cl_command_queue q; static cl_device_id dev; static const char *filter;
static void check(cl_int e, const char *what) { if (e) { fprintf(stderr, "%s: error %d\n", what, e); exit(1); } }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

// 2^20 numbers of magnitudes from 2^-8 to 2^8, all different.
#define COUNT (1 << 20)
// Each operation 64 times in an item, on other operands each time, and what comes out combined as
// integers, so that no operation waits for another one, and none can be left out.
#define EACH(NAME, EXPRESSION) \
  "kernel void " NAME "(global const double *in, global ulong *out) { size_t i = get_global_id(0); ulong r = 0;\n" \
  " for (uint k = 0; k < 64; k++) { double a = in[(i + k * 977) & 1048575], b = in[(i + k * 1409 + 5) & 1048575], c = in[(i + k * 353 + 11) & 1048575]; r = r * 3 + as_ulong(" EXPRESSION "); } out[i] = r; }\n"
static const char *const kernels =
"#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#pragma OPENCL FP_CONTRACT OFF\n"
EACH("add", "a + b") EACH("mul", "a * b") EACH("fma_", "fma(a, b, c)") EACH("div_", "a / b") EACH("sqrt_", "sqrt(fabs(a))")
EACH("narrow", "(double)(float)a") EACH("less", "a < b ? a : c")
EACH("exp_", "exp(a * 0.1)") EACH("log_", "log(fabs(a))") EACH("sin_", "sin(a)") EACH("pow_", "pow(fabs(a), b * 0.01)")
// No doubles: how much two runs of the same code differ.
"kernel void control(global const float2 *in, global ulong *out) { size_t i = get_global_id(0); float x = (float)i * 1e-6f, y = 0.5f;\n"
" for (int k = 0; k < 2048; k++) { x = fma(x, 0.99f, y); y = fma(y, 0.98f, 0.01f); } out[i] = as_uint(x + y); }\n"
// Gravity, all of it in double.
"kernel void nbody(global const double *in, global ulong *out) { size_t i = get_global_id(0) * 4; double3 me = (double3)(in[i], in[i + 1], in[i + 2]), f = 0;\n"
" for (uint j = 0; j < 4096; j += 4) { double3 d = (double3)(in[j], in[j + 1], in[j + 2]) - me; double r = 1.0 / sqrt(d.x * d.x + d.y * d.y + d.z * d.z + 0.01); f += d * (in[j + 3] * r * r * r); }\n"
" out[get_global_id(0)] = as_ulong(f.x) ^ as_ulong(f.y) * 3 ^ as_ulong(f.z) * 5; }\n"
// The three distances of a water molecule put right after a step (SHAKE), as molecular dynamics does in
// mixed precision: products, sums and a division, until all are right to 1e-10.
"kernel void constraints(global const double *in, global ulong *out) { size_t i = get_global_id(0);\n"
" const double3 old[3] = {(double3)(0, 0, 0), (double3)(0.09572, 0, 0), (double3)(-0.0239987, 0.0926627, 0)}; double3 x[3];\n"
" for (int a = 0; a < 3; a++) x[a] = old[a] + 1e-5 * (double3)(in[(i * 9 + a * 3) & 1048575], in[(i * 9 + a * 3 + 1) & 1048575], in[(i * 9 + a * 3 + 2) & 1048575]);\n"
" const int from[3] = {0, 0, 1}, to[3] = {1, 2, 2}; const double w[3] = {1 / 15.99943, 1 / 1.007947, 1 / 1.007947};\n"
" for (int n = 0, done = 0; n < 50 && !done; n++) { done = 1; for (int c = 0; c < 3; c++) { int a = from[c], b = to[c]; double3 r = old[a] - old[b], s = x[a] - x[b];\n"
"  double want = r.x * r.x + r.y * r.y + r.z * r.z, off = want - (s.x * s.x + s.y * s.y + s.z * s.z); if (fabs(off) > 2e-10 * want) { done = 0;\n"
"   double g = off / (2.0 * (w[a] + w[b]) * (s.x * r.x + s.y * r.y + s.z * r.z)); x[a] += r * (g * w[a]); x[b] -= r * (g * w[b]); } } }\n"
" ulong h = 0; for (int a = 0; a < 3; a++) h = (((h * 3) ^ as_ulong(x[a].x)) * 3 ^ as_ulong(x[a].y)) * 3 ^ as_ulong(x[a].z); out[i] = h; }\n"
// Velocities in double from forces in float, 16 steps.
"kernel void integrate(global const double *in, global ulong *out) { size_t i = get_global_id(0); double4 v = (double4)(in[i], in[(i + 1) & 1048575], in[(i + 2) & 1048575], 0), x = v * 0.5;\n"
" for (int k = 0; k < 16; k++) { float4 f = -convert_float4(x) * 0.3f; v = v * 0.996 + 0.002 * convert_double4(f); x += v * 0.002; } out[i] = as_ulong(x.x) ^ as_ulong(x.y) * 3 ^ as_ulong(x.z) * 5; }\n"
"kernel void mandelbrot(global const double *in, global ulong *out) { size_t i = get_global_id(0); double cx = -0.743643887037151 + (i & 511) * 1e-14, cy = 0.13182590420533 + (i >> 9) * 1e-14, x = 0, y = 0; uint n = 0;\n"
" while (n < 512 && x * x + y * y < 4.0) { double t = x * x - y * y + cx; y = 2 * x * y + cy; x = t; n++; } out[i] = n + (as_ulong(x) << 16); }\n";

static cl_program build(double *took) {
  char nonce[64]; cl_int e; snprintf(nonce, sizeof nonce, "// %.9f\n", now()); // nothing from a cache
  const char *source[] = {nonce, kernels}; double t = now();
  cl_program p = p_clCreateProgramWithSource(ctx, 2, source, NULL, &e); check(e, "program");
  if (p_clBuildProgram(p, 1, &dev, "", NULL, NULL)) { static char log[65536]; p_clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL); fprintf(stderr, "%s\n", log); exit(1); }
  *took = now() - t;
  return p;
}

int main(int argc, char **argv) {
  if (argc < 2) return fprintf(stderr, "usage: doubles LIBMETALCL [filter]\n"), 2;
  void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!lib) return fprintf(stderr, "%s\n", dlerror()), 1;
#define LOAD(f) if (!(p_##f = (__typeof__(p_##f))dlsym(lib, #f))) return fprintf(stderr, "no %s\n", #f), 1;
  FUNCS(LOAD)
  filter = argc > 2 ? argv[2] : NULL;
  cl_platform_id plat; cl_int e; char name[256] = "", version[256] = "";
  check(p_clGetPlatformIDs(1, &plat, NULL), "platform");
  check(p_clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL), "device");
  p_clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof name, name, NULL); p_clGetDeviceInfo(dev, CL_DRIVER_VERSION, sizeof version, version, NULL);
  printf("# %s, MetalCL %s\n", name, version);
  ctx = p_clCreateContext(NULL, 1, &dev, NULL, NULL, &e); check(e, "context");
  q = p_clCreateCommandQueue(ctx, dev, CL_QUEUE_PROFILING_ENABLE, &e); check(e, "queue");

  double *in = malloc(COUNT * 8); uint64_t *result = malloc(COUNT * 8), s = 88172645463325252ull;
  for (int i = 0; i < COUNT; i++) {
    s ^= s << 13, s ^= s >> 7, s ^= s << 17;
    uint64_t x = (s & 0x800fffffffffffffull) | (uint64_t)(1015 + (s >> 52 & 0x7ff) % 16) << 52;
    memcpy(in + i, &x, 8);
  }
  cl_mem a = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, COUNT * 8, in, &e); check(e, "buffer");
  cl_mem b = p_clCreateBuffer(ctx, CL_MEM_READ_WRITE, COUNT * 8, NULL, &e); check(e, "buffer");

  double took, build_time; cl_program p = build(&took);
  static const struct { const char *name, *kernel; size_t items; double each, scale; const char *unit; } tests[] = {
    {"op.add", "add", COUNT, 64, 1e-9, "Gop/s"}, {"op.mul", "mul", COUNT, 64, 1e-9, "Gop/s"}, {"op.fma", "fma_", COUNT, 64, 1e-9, "Gop/s"},
    {"op.div", "div_", COUNT / 2, 64, 1e-9, "Gop/s"}, {"op.sqrt", "sqrt_", COUNT / 2, 64, 1e-9, "Gop/s"},
    {"op.float", "narrow", COUNT, 64, 1e-9, "Gop/s"}, {"op.compare", "less", COUNT, 64, 1e-9, "Gop/s"},
    {"math.exp", "exp_", COUNT / 4, 64, 1e-9, "Gcall/s"}, {"math.log", "log_", COUNT / 4, 64, 1e-9, "Gcall/s"},
    {"math.sin", "sin_", COUNT / 4, 64, 1e-9, "Gcall/s"}, {"math.pow", "pow_", COUNT / 16, 64, 1e-9, "Gcall/s"},
    {"app.nbody", "nbody", 16384, 1024, 1e-9, "Ginter/s"}, {"app.constraints", "constraints", COUNT / 4, 1, 1e-6, "Mmol/s"},
    {"app.integrate", "integrate", COUNT / 2, 16, 1e-9, "Gstep/s"}, {"app.mandelbrot", "mandelbrot", COUNT / 16, 1, 1e-6, "Mpixel/s"},
    {"control.float", "control", COUNT, 4096, 1e-9, "Gop/s"}};
  for (size_t t = 0; t < sizeof tests / sizeof *tests; t++) {
    if (filter && !strstr(tests[t].name, filter)) continue;
    cl_kernel k = p_clCreateKernel(p, tests[t].kernel, &e);
    if (e) { // Metal's compiler fails on some kernels full of doubles, on some GPUs
      fprintf(stderr, "%s: clCreateKernel: error %d\n", tests[t].name, e); printf("%s 0 %s failed\n", tests[t].name, tests[t].unit); fflush(stdout);
      continue;
    }
    check(p_clSetKernelArg(k, 0, sizeof a, &a), "argument"); check(p_clSetKernelArg(k, 1, sizeof b, &b), "argument");
    double best = 1e9, total = 0;
    for (int run = 0; run < 10 || (total < 0.25 && run < 200); run++) {
      cl_event done; cl_ulong from = 0, to = 0;
      check(p_clEnqueueNDRangeKernel(q, k, 1, NULL, &tests[t].items, NULL, 0, NULL, &done), tests[t].name);
      check(p_clWaitForEvents(1, &done), tests[t].name);
      check(p_clGetEventProfilingInfo(done, CL_PROFILING_COMMAND_START, sizeof from, &from, NULL), "time");
      check(p_clGetEventProfilingInfo(done, CL_PROFILING_COMMAND_END, sizeof to, &to, NULL), "time");
      p_clReleaseEvent(done);
      double took_ = (to - from) * 1e-9;
      total += took_;
      if (took_ < best) best = took_;
    }
    check(p_clEnqueueReadBuffer(q, b, CL_TRUE, 0, tests[t].items * 8, result, 0, NULL, NULL), "read");
    uint64_t sum = 14695981039346656037ull;
    for (size_t i = 0; i < tests[t].items; i++) sum = (sum ^ result[i]) * 1099511628211ull;
    printf("%s %.6g %s %016llx\n", tests[t].name, tests[t].items * tests[t].each * tests[t].scale / best, tests[t].unit, (unsigned long long)sum);
    fflush(stdout);
    p_clReleaseKernel(k);
  }
  p_clReleaseProgram(p);
  if (!filter || strstr("build.program", filter)) {
    for (int i = 0; i < 4; i++) { p_clReleaseProgram(build(&build_time)); if (build_time < took) took = build_time; }
    printf("build.program %.6g ms -\n", took * 1e3);
  }
  return 0;
}
