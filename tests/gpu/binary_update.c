// A program's binary still works after MetalCL's compiler has changed, also one that was
// linked from several programs. Broken binaries are refused.
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static cl_context c;
static cl_device_id d;
static cl_command_queue q;

static unsigned char *binary(cl_program p, size_t *size) {
  clGetProgramInfo(p, CL_PROGRAM_BINARY_SIZES, sizeof *size, size, NULL);
  unsigned char *b = malloc(*size);
  clGetProgramInfo(p, CL_PROGRAM_BINARIES, sizeof b, &b, NULL);
  return b;
}
static int run(const unsigned char *b, size_t size, int want) {
  cl_int e, st;
  cl_program p = clCreateProgramWithBinary(c, 1, &d, &size, &b, &st, &e);
  if (e) return e;
  if ((e = clBuildProgram(p, 0, NULL, "", NULL, NULL))) return e;
  cl_kernel k = clCreateKernel(p, "k", &e);
  if (e) return e;
  cl_mem m = clCreateBuffer(c, 0, 4, NULL, NULL);
  clSetKernelArg(k, 0, sizeof m, &m);
  size_t one = 1;
  int v = 0;
  clEnqueueNDRangeKernel(q, k, 1, NULL, &one, NULL, 0, NULL, NULL);
  clEnqueueReadBuffer(q, m, CL_TRUE, 0, 4, &v, 0, NULL, NULL);
  clReleaseMemObject(m), clReleaseKernel(k), clReleaseProgram(p);
  return v == want ? 0 : 1;
}

int main(void) {
  cl_platform_id pl;
  clGetPlatformIDs(1, &pl, NULL), clGetDeviceIDs(pl, CL_DEVICE_TYPE_GPU, 1, &d, NULL);
  c = clCreateContext(NULL, 1, &d, NULL, NULL, NULL), q = clCreateCommandQueue(c, d, 0, NULL);
  const char *one = "kernel void k(global int *o) { o[0] = V; }";
  const char *two[] = {"int f(int); kernel void k(global int *o) { o[0] = f(3); }", "int f(int x) { return x * 14; }"};
  cl_int e;
  cl_program built = clCreateProgramWithSource(c, 1, &one, NULL, NULL), part[2];
  clBuildProgram(built, 0, NULL, "-DV=17", NULL, NULL);
  for (int i = 0; i < 2; i++) part[i] = clCreateProgramWithSource(c, 1, &two[i], NULL, NULL), clCompileProgram(part[i], 0, NULL, "", 0, NULL, NULL, NULL, NULL);
  cl_program linked = clLinkProgram(c, 0, NULL, "", 2, part, NULL, NULL, &e);
  int bad = 0;
  for (int i = 0; i < 2; i++) {
    size_t size;
    unsigned char *b = binary(i ? linked : built, &size);
    int want = i ? 42 : 17, r[4];
    r[0] = run(b, size, want);
    b[24] ^= 1; // the compiler's version follows the header
    r[1] = run(b, size, want);
    r[2] = run(b, size / 8, want), r[3] = run(b, 10, want);
    printf("%s: same version %d, other version %d, cut short %d and %d\n", i ? "linked" : "built", r[0], r[1], r[2], r[3]);
    bad |= r[0] || r[1] || r[2] != CL_INVALID_BINARY || r[3] != CL_INVALID_BINARY;
    free(b);
  }
  puts(bad ? "FAIL" : "PASS");
  return bad;
}
