// Reads and writes private, local and constant variables of many types as other types, and
// tests shuffle and shuffle2. Metal's compiler mishandles some of these (widenPrivateBytes).
//   clang -I vendor/opencl-headers tests/gpu/memory_types.c -L build/universal -lMetalCL -Wl,-rpath,$PWD/build/universal -o memory_types
#define CL_TARGET_OPENCL_VERSION 120
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { ITEMS = 4096 };
static cl_context c;
static cl_command_queue q;
static int failures;

// Runs kernel k(global uchar *, ..., one per buffer), and reads the last buffer back.
static void run(const char *source, int buffers, unsigned char **h, size_t *size) {
  cl_int e;
  cl_mem b[4];
  size_t items = ITEMS, group = 64;
  cl_program p = clCreateProgramWithSource(c, 1, &source, NULL, &e);
  clBuildProgram(p, 0, NULL, "", NULL, NULL);
  cl_kernel k = clCreateKernel(p, "k", &e);
  if (e) { printf("does not build: %s\n", source); exit(1); }
  for (int i = 0; i < buffers; i++) {
    for (size_t j = 0; j < size[i]; j++) h[i][j] = rand() >> 7;
    b[i] = clCreateBuffer(c, CL_MEM_COPY_HOST_PTR, size[i], h[i], &e);
    clSetKernelArg(k, i, sizeof b[i], &b[i]);
  }
  e = clEnqueueNDRangeKernel(q, k, 1, NULL, &items, &group, 0, NULL, NULL);
  if (!e) e = clEnqueueReadBuffer(q, b[buffers - 1], CL_TRUE, 0, size[buffers - 1], h[buffers - 1], 0, NULL, NULL);
  if (e) { printf("error %d: %s\n", e, source); exit(1); }
  for (int i = 0; i < buffers; i++) clReleaseMemObject(b[i]);
  clReleaseKernel(k), clReleaseProgram(p);
}

static const char *types =
    "#define A __attribute__((may_alias))\n"
    "typedef uchar Auchar; typedef uchar4 A Auchar4; typedef ushort A Aushort; typedef ushort2 A Aushort2; typedef uint A Auint;\n"
    "typedef uint2 A Auint2; typedef uint4 A Auint4; typedef ulong A Aulong;\n";

static void variables(const char *space) {
  // %d is the size in bytes.
  static const char *declared[] = {
      "uint a[%d/4]", "uchar a[%d]", "uchar2 a[%d/2]", "uchar3 a[%d/4]", "uchar4 a[%d/4]", "uchar8 a[%d/8]", "ushort a[%d/2]", "ushort2 a[%d/4]",
      "ushort4 a[%d/8]", "uint2 a[%d/8]", "ulong a[%d/8]", "half4 a[%d/8]", "float4 a[%d/16+1]", "union { uchar2 v[%d/2]; } a",
      "union { uchar4 v[%d/4]; } a", "union { uchar8 v[%d/8]; } a", "union { ushort2 v[%d/4]; } a", "union { ushort4 v[%d/8]; } a",
      "union { uint2 v[%d/8]; } a", "struct { struct { uchar4 x; uint y; } s[%d/8]; } a", "struct { struct { uint x; uchar4 y; } s[%d/8]; } a",
      "struct { struct { ushort2 x; uchar y[4]; } s[%d/8]; } a", "struct { struct { uchar4 x; uint y; } s[%d/8]; ulong u; } a",
      "struct { struct { uchar4 x; uint y; } s[%d/8]; global uint *p; } a"};
  static const struct { const char *name; int size; } written[] = {
      {"uchar", 1}, {"uchar4", 4}, {"ushort", 2}, {"ushort2", 4}, {"uint", 4}, {"uint2", 8}, {"uint4", 16}, {"ulong", 8}};
  static const char *read[] = {"uchar", "ushort", "uint"};
  static unsigned char x[ITEMS * 64], m[ITEMS * 64], o[ITEMS * 64];
  static char source[20000];
  for (int d = 0; d < (int)(sizeof declared / sizeof *declared); d++)
    for (int bytes = 8; bytes <= 32; bytes *= 4)
      for (int w = 0; w < 8; w++)
        for (int r = 0; r < 3; r++) {
          int rs = 1 << r, n = 0;
          if (written[w].size > bytes) continue;
          n += sprintf(source, "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n%skernel void k(global uchar *x, global uchar *m, global uchar *o) {\n  size_t i = get_global_id(0) * 64;\n  %s ", types, space);
          n += sprintf(source + n, declared[d], bytes);
          n += sprintf(source + n, ";\n  %s uchar *z = (%s uchar *)&a;\n", space, space);
          int local = !strcmp(space, "local"); // one variable for the work-group: the first item fills it
          if (local) n += sprintf(source + n, "  size_t g = get_group_id(0) * 4096;\n  if (get_local_id(0) == 0) {\n");
          for (int j = 0; j < bytes / written[w].size; j++)
            n += sprintf(source + n, "  ((%s A%s *)z)[%d] = ((global %s *)(x + %s))[%d];\n", space, written[w].name, j, written[w].name, local ? "g" : "i", j);
          if (local) n += sprintf(source + n, "  }\n  barrier(CLK_LOCAL_MEM_FENCE);\n");
          sprintf(source + n, "  for (int j = 0; j < 16; j++) { uint n = m[i + j] & %d; *(global %s *)(o + i + j * %d) = *(%s A%s *)(z + n * %d); }\n}\n",
                  bytes / rs - 1, read[r], rs, space, read[r], rs);
          unsigned char *h[] = {x, m, o};
          run(source, 3, h, (size_t[]){sizeof x, sizeof m, sizeof o});
          int bad = 0;
          for (int i = 0; i < ITEMS; i++)
            for (int j = 0; j < 16; j++)
              bad += !!memcmp(o + i * 64 + j * rs, x + (local ? i / 64 * 4096 : i * 64) + (m[i * 64 + j] & (bytes / rs - 1)) * rs, rs);
          if (!bad) continue;
          failures++;
          printf("%s ", space), printf(declared[d], bytes), printf(", written as %s, read as %s: %d of %d wrong\n", written[w].name, read[r], bad, ITEMS * 16);
        }
}

static void constants(void) {
  static const struct { const char *declared, *element; int size; } t[] = {
      {"uchar a[32]", "", 1}, {"uchar2 a[16]", "(uchar2)", 2}, {"uchar4 a[8]", "(uchar4)", 4}, {"uchar8 a[4]", "(uchar8)", 8}, {"uchar16 a[2]", "(uchar16)", 16},
      {"struct { uchar4 v; } a[8]", "{(uchar4)", 4}, {"struct { uchar8 v; } a[4]", "{(uchar8)", 8}};
  static unsigned char m[ITEMS * 16], o[ITEMS * 16];
  char source[4000];
  for (int d = 0; d < 7; d++) {
    int n = sprintf(source, "constant %s = {", t[d].declared);
    for (int i = 0; i < 32; i += t[d].size) {
      n += sprintf(source + n, "%s(", t[d].element);
      for (int j = 0; j < t[d].size; j++) n += sprintf(source + n, "%s%d", j ? "," : "", (i + j) * 7 + 1 & 255);
      n += sprintf(source + n, ")%s,", *t[d].element == '{' ? "}" : "");
    }
    sprintf(source + n, "};\nkernel void k(global uchar *m, global uchar *o) {\n  size_t i = get_global_id(0) * 16;\n"
                        "  for (int j = 0; j < 16; j++) o[i + j] = ((constant uchar *)a)[m[i + j] & 31];\n}\n");
    unsigned char *h[] = {m, o};
    run(source, 2, h, (size_t[]){sizeof m, sizeof o});
    int bad = 0;
    for (int i = 0; i < ITEMS * 16; i++) bad += o[i] != (((m[i] & 31) * 7 + 1) & 255);
    if (bad) failures++, printf("constant %s: %d of %d wrong\n", t[d].declared, bad, ITEMS * 16);
  }
}

static void shuffles(void) {
  static const char *type[] = {"uchar", "ushort", "uint", "ulong"};
  static unsigned char b[4][ITEMS * 128];
  for (int t = 0; t < 4; t++)
    for (int n = 2; n <= 16; n *= 2)
      for (int r = 2; r <= 16; r *= 2)
        for (int two = 0; two < 2; two++) {
          char source[900];
          int es = 1 << t, bad = 0;
          sprintf(source, "kernel void k(global %s%d *x, global %s%d *y, global %s%d *m, global %s%d *o) {\n  size_t i = get_global_id(0);\n  o[i] = shuffle%s(x[i], %s m[i]);\n}\n",
                  type[t], n, type[t], n, type[t], r, type[t], r, two ? "2" : "", two ? "y[i]," : "");
          unsigned char *h[] = {b[0], b[1], b[2], b[3]};
          run(source, 4, h, (size_t[]){ITEMS * n * es, ITEMS * n * es, ITEMS * r * es, ITEMS * r * es});
          for (int i = 0; i < ITEMS; i++)
            for (int j = 0; j < r; j++) {
              int m = b[2][(i * r + j) * es] & ((two ? 2 * n : n) - 1);
              bad += !!memcmp(m < n ? b[0] + (i * n + m) * es : b[1] + (i * n + m - n) * es, b[3] + (i * r + j) * es, es);
            }
          if (bad) failures++, printf("shuffle%s %s%d to %d: %d of %d wrong\n", two ? "2" : "", type[t], n, r, bad, ITEMS * r);
        }
}

int main(void) {
  cl_platform_id p;
  cl_device_id d;
  cl_int e;
  if (clGetPlatformIDs(1, &p, NULL) || clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &d, NULL)) { puts("no device"); return 1; }
  c = clCreateContext(NULL, 1, &d, NULL, NULL, &e);
  q = clCreateCommandQueue(c, d, 0, &e);
  constants();
  shuffles();
  variables("private");
  variables("local");
  printf("%d failures\n", failures);
  return !!failures;
}
