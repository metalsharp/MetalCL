// The smallest useful check of a whole installation: vector addition, then a kernel with a
// struct, local memory, a barrier, atomics and printf. Built for macOS and, with MinGW, for
// Windows.
#define CL_TARGET_OPENCL_VERSION 310
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check(cl_int e, const char *what) {
  if (e) { printf("FAIL %s: %d\n", what, e); exit(1); }
}
static const char *source =
    "typedef struct { int a; float b; char c; long d; } S;\n"
    "kernel void add(global const float *a, global const float *b, global float *c) {\n"
    "  size_t i = get_global_id(0); c[i] = a[i] + b[i];\n"
    "}\n"
    "kernel void mix_(global int *out, S s, local int *tmp, volatile global int *count) {\n"
    "  local int shared;\n"
    "  int l = get_local_id(0);\n"
    "  if (l == 0) shared = get_group_id(0) * 100;\n"
    "  tmp[l] = l * s.a;\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  out[get_global_id(0)] = shared + tmp[get_local_size(0) - 1 - l] + (int)s.b + s.c + (int)s.d;\n"
    "  atomic_inc(count);\n"
    "  if (get_global_id(0) == 3) printf(\"hello %d %.2f %s %v4d\\n\", s.a, s.b, \"str\", (int4)(1, 2, 3, 4));\n"
    "}\n";

int main(void) {
  cl_platform_id p;
  cl_device_id d;
  cl_int e;
  char name[256], version[256];
  check(clGetPlatformIDs(1, &p, NULL), "clGetPlatformIDs");
  check(clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &d, NULL), "clGetDeviceIDs");
  clGetDeviceInfo(d, CL_DEVICE_NAME, sizeof name, name, NULL);
  clGetDeviceInfo(d, CL_DEVICE_VERSION, sizeof version, version, NULL);
  printf("%s, %s, %d-bit\n", name, version, (int)sizeof(void *) * 8);
  cl_context c = clCreateContext(NULL, 1, &d, NULL, NULL, &e);
  check(e, "clCreateContext");
  cl_command_queue q = clCreateCommandQueueWithProperties(c, d, NULL, &e);
  check(e, "clCreateCommandQueueWithProperties");
  cl_program prog = clCreateProgramWithSource(c, 1, &source, NULL, &e);
  check(e, "clCreateProgramWithSource");
  e = clBuildProgram(prog, 1, &d, "", NULL, NULL);
  if (e) {
    static char log[65536];
    clGetProgramBuildInfo(prog, d, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
    printf("%s\n", log);
  }
  check(e, "clBuildProgram");

  enum { N = 1000 };
  static float a[N], b[N], r[N];
  for (int i = 0; i < N; i++) a[i] = i, b[i] = 2 * i;
  cl_mem ma = clCreateBuffer(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof a, a, &e);
  check(e, "clCreateBuffer");
  cl_mem mb = clCreateBuffer(c, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, sizeof b, b, &e);
  check(e, "clCreateBuffer, host pointer");
  cl_mem mc = clCreateBuffer(c, CL_MEM_WRITE_ONLY, sizeof r, NULL, &e);
  cl_kernel k = clCreateKernel(prog, "add", &e);
  check(e, "clCreateKernel");
  clSetKernelArg(k, 0, sizeof ma, &ma), clSetKernelArg(k, 1, sizeof mb, &mb);
  check(clSetKernelArg(k, 2, sizeof mc, &mc), "clSetKernelArg");
  size_t n = N;
  check(clEnqueueNDRangeKernel(q, k, 1, NULL, &n, NULL, 0, NULL, NULL), "clEnqueueNDRangeKernel");
  check(clEnqueueReadBuffer(q, mc, CL_TRUE, 0, sizeof r, r, 0, NULL, NULL), "clEnqueueReadBuffer");
  for (int i = 0; i < N; i++)
    if (r[i] != 3 * i) { printf("FAIL add: [%d] = %f\n", i, r[i]); return 1; }

  struct { cl_int a; cl_float b; cl_char c; cl_long d; } s = {3, 2.5f, 7, 1000};
  static int out[64];
  int zero = 0;
  cl_mem mo = clCreateBuffer(c, CL_MEM_READ_WRITE, sizeof out, NULL, &e);
  cl_mem mn = clCreateBuffer(c, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, 4, &zero, &e);
  k = clCreateKernel(prog, "mix_", &e);
  check(e, "clCreateKernel mix_");
  check(clSetKernelArg(k, 0, sizeof mo, &mo), "arg 0");
  check(clSetKernelArg(k, 1, sizeof s, &s), "arg 1");
  check(clSetKernelArg(k, 2, 16 * 4, NULL), "arg 2");
  check(clSetKernelArg(k, 3, sizeof mn, &mn), "arg 3");
  size_t g = 64, l = 16;
  check(clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, NULL), "clEnqueueNDRangeKernel mix_");
  int count = 0;
  clEnqueueReadBuffer(q, mn, CL_FALSE, 0, 4, &count, 0, NULL, NULL);
  check(clEnqueueReadBuffer(q, mo, CL_TRUE, 0, sizeof out, out, 0, NULL, NULL), "clEnqueueReadBuffer mix_");
  for (int i = 0; i < 64; i++) {
    int want = i / 16 * 100 + (15 - i % 16) * 3 + 2 + 7 + 1000;
    if (out[i] != want) { printf("FAIL mix_: [%d] = %d, not %d\n", i, out[i], want); return 1; }
  }
  if (count != 64) { printf("FAIL count %d\n", count); return 1; }
  check(clFinish(q), "clFinish");
  printf("PASS\n");
  return 0;
}
