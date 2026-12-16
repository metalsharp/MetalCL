// Kernel code sees the platform macros the program's own compiler did: on macOS those of Apple's
// compiler, __APPLE__ among them, and in a Windows program none of them. A structure that a
// program declares the same way on both sides then has the same layout on both. hashcat pads one
// under __APPLE__, and read every record after the first from the wrong place when only the host
// had the padding.
#include <CL/cl.h>
#include <stdio.h>
#include <stddef.h>

#ifdef __APPLE__
#define PAD unsigned int pad;
#else
#define PAD
#endif
typedef struct {
  unsigned int i[64];
  unsigned int len;
  PAD
} record;

// The same declaration, in the kernel's own terms.
static const char *source = "#ifdef __APPLE__\n#define PAD uint pad;\n#else\n#define PAD\n#endif\n"
                            "typedef struct { uint i[64]; uint len; PAD } record;\n"
                            "kernel void k(global const record *r, global uint *o) {\n"
                            "  o[0] = sizeof(record);\n"
                            "  o[1] = r[1].len;\n"
                            "#ifdef __APPLE__\n  o[2] = 1;\n#endif\n"
                            "#ifdef __MACH__\n  o[3] = 1;\n#endif\n"
                            "}\n";

int main(void) {
  cl_platform_id pl;
  cl_device_id d;
  cl_int e;
  clGetPlatformIDs(1, &pl, NULL), clGetDeviceIDs(pl, CL_DEVICE_TYPE_GPU, 1, &d, NULL);
  cl_context c = clCreateContext(NULL, 1, &d, NULL, NULL, NULL);
  cl_command_queue q = clCreateCommandQueue(c, d, 0, NULL);
  cl_program p = clCreateProgramWithSource(c, 1, &source, NULL, &e);
  if ((e = clBuildProgram(p, 0, NULL, "", NULL, NULL))) {
    char log[4096] = "";
    clGetProgramBuildInfo(p, d, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
    printf("FAIL: build %d\n%s\n", e, log);
    return 1;
  }
  cl_kernel k = clCreateKernel(p, "k", &e);
  record r[2] = {{{0}, 4}, {{0}, 7}};
  cl_mem in = clCreateBuffer(c, CL_MEM_COPY_HOST_PTR, sizeof r, r, NULL);
  cl_mem out = clCreateBuffer(c, 0, 16, NULL, NULL);
  unsigned int o[4] = {0};
  clEnqueueWriteBuffer(q, out, CL_TRUE, 0, sizeof o, o, 0, NULL, NULL);
  clSetKernelArg(k, 0, sizeof in, &in), clSetKernelArg(k, 1, sizeof out, &out);
  size_t one = 1;
  clEnqueueNDRangeKernel(q, k, 1, NULL, &one, NULL, 0, NULL, NULL);
  clEnqueueReadBuffer(q, out, CL_TRUE, 0, sizeof o, o, 0, NULL, NULL);

  unsigned int apple = 0, mach = 0;
#ifdef __APPLE__
  apple = 1;
#endif
#ifdef __MACH__
  mach = 1;
#endif
  int failed = 0;
  if (o[0] != sizeof(record)) printf("FAIL: the kernel's record is %u bytes, the program's %zu\n", o[0], sizeof(record)), failed = 1;
  if (o[1] != 7) printf("FAIL: the second record's length reads as %u, not 7\n", o[1]), failed = 1;
  if (o[2] != apple) printf("FAIL: __APPLE__ is %sdefined in the kernel\n", o[2] ? "" : "not "), failed = 1;
  if (o[3] != mach) printf("FAIL: __MACH__ is %sdefined in the kernel\n", o[3] ? "" : "not "), failed = 1;
  if (!failed) printf("PASS: a %zu-byte record, __APPLE__ %s\n", sizeof(record), apple ? "defined" : "not defined");
  return failed;
}
