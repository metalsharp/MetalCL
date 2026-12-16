// Runs what folding.py wrote: built-in functions must not depend on whether the compiler
// could see their arguments. usage: folding folding.cl [build options]
#include <CL/cl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const float V1[] = {0.f, -0.f, 1.f, -1.f, .5f, -.5f, 2.5f, -2.5f, 100.f, 1e-40f, 1e30f, -1e30f, INFINITY, -INFINITY, NAN, 1.1754944e-38f};
static const float V2[] = {0.f, -0.f, 1.f, -1.f, .159f, 2.f, 3.f, -2.5f, INFINITY, -INFINITY, NAN};
enum { N1 = sizeof V1 / 4, N2 = sizeof V2 / 4 };

// Equal but for the sign of zero, subnormals flushed to zero, and rounding.
static int same(float a, float b) {
  if (isnan(a) || isnan(b)) return isnan(a) && isnan(b);
  if (isinf(a) || isinf(b)) return a == b;
  return fabsf(a - b) <= 1.2e-38f + 1e-5f * fabsf(b);
}

int main(int argc, char **argv) {
  if (argc < 2) return 2;
  FILE *f = fopen(argv[1], "r");
  if (!f) return perror(argv[1]), 2;
  static char src[4 << 20];
  fread(src, 1, sizeof src - 1, f);
  const char *s = src;
  cl_platform_id p;
  cl_device_id d;
  cl_int e;
  clGetPlatformIDs(1, &p, NULL), clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &d, NULL);
  cl_context c = clCreateContext(NULL, 1, &d, NULL, NULL, NULL);
  cl_command_queue q = clCreateCommandQueue(c, d, 0, NULL);
  cl_program pr = clCreateProgramWithSource(c, 1, &s, NULL, NULL);
  if (clBuildProgram(pr, 0, NULL, argc > 2 ? argv[2] : "", NULL, NULL)) {
    static char log[1 << 16];
    clGetProgramBuildInfo(pr, d, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
    return printf("build failed\n%s\n", log), 1;
  }
  float in[N1 + N2], x = .4f;
  memcpy(in, V1, sizeof V1), memcpy(in + N1, V2, sizeof V2);
  static cl_float4 out[20000];
  cl_mem bi = clCreateBuffer(c, CL_MEM_COPY_HOST_PTR, sizeof in, in, NULL), bo = clCreateBuffer(c, 0, sizeof out, NULL, NULL);
  char name[64];
  int at = 0, bad = 0, tested = 0;
  for (const char *k = strstr(src, "kernel void "); k; k = strstr(k + 1, "kernel void ")) {
    sscanf(k + 12, "%63[^(]", name);
    cl_kernel kn = clCreateKernel(pr, name, &e);
    clSetKernelArg(kn, 0, sizeof bi, &bi), clSetKernelArg(kn, 1, sizeof bo, &bo), clSetKernelArg(kn, 2, 4, &x);
    size_t one = 1;
    if (!e) e = clEnqueueNDRangeKernel(q, kn, 1, NULL, &one, NULL, 0, NULL, NULL);
    if (!e) e = clEnqueueReadBuffer(q, bo, CL_TRUE, 0, sizeof out, out, 0, NULL, NULL);
    if (e) return printf("%s: error %d\n", name, e), 1;
    const char *end = strstr(k, "\n}");
    for (const char *l = strstr(k, "out["); l && l < end; l = strstr(l + 1, "out[")) {
      if (++at % 2) continue;
      tested++;
      cl_float4 a = out[at - 2], b = out[at - 1];
      int ok = 1;
      for (int i = 0; i < 4; i++) ok &= same(a.s[i], b.s[i]);
      if (!ok) {
        const char *call = l; // of the line before, which has the constants
        while (*--call != '\n') {}
        while (*--call != '=') {}
        printf("%.*s: %g, not %g\n", (int)(strchr(call, ';') - call - 2), call + 2, a.s[3], b.s[3]);
        bad++;
      }
    }
    clReleaseKernel(kn);
  }
  printf("%d of %d differ\n", bad, tested);
  return bad != 0;
}
