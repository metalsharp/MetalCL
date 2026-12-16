// Work-group collective functions against the same computed on the host: reduce, inclusive and
// exclusive scan for add, min and max, broadcast, all and any. Work-groups of many sizes, also
// with a partial last sub-group, in two dimensions, and a range that leaves the last group short.
#include <CL/cl.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *source =
    "kernel void k(global const T *in, global T *out, global int *flags, uint bx, uint by) {\n"
    "  size_t g = get_global_linear_id();\n"
    "  T x = in[g];\n"
    "  global T *o = out + g * 10;\n"
    "  o[0] = work_group_reduce_add(x); o[1] = work_group_reduce_min(x); o[2] = work_group_reduce_max(x);\n"
    "  o[3] = work_group_scan_inclusive_add(x); o[4] = work_group_scan_inclusive_min(x); o[5] = work_group_scan_inclusive_max(x);\n"
    "  o[6] = work_group_scan_exclusive_add(x); o[7] = work_group_scan_exclusive_min(x); o[8] = work_group_scan_exclusive_max(x);\n"
    "  o[9] = get_work_dim() == 1 ? work_group_broadcast(x, bx) : work_group_broadcast(x, bx, by);\n"
    "  T first = work_group_broadcast(x, 0, 0, 0);\n"
    "  flags[g * 2] = work_group_all(x != first);\n"
    "  flags[g * 2 + 1] = work_group_any(x == first);\n"
    "}\n";

enum { INT, UINT, LONG, ULONG, FLOAT };
static const char *names[] = {"int", "uint", "long", "ulong", "float"};
static const size_t sizes[] = {4, 4, 8, 8, 4};

static int failures;

// The value of work-item i, as a double: exact for every type here.
static double value(int type, size_t i) {
  long v = (long)((i * 7919) % 1000) - 500;
  switch (type) {
  case INT: case FLOAT: return (double)v;
  case UINT: return (double)(v + 500);
  case LONG: return (double)v * 1e10;
  default: return (double)(v + 500) * 1e10;
  }
}
static void put(int type, void *p, size_t i, double v) {
  switch (type) {
  case INT: ((int32_t *)p)[i] = (int32_t)v; break;
  case UINT: ((uint32_t *)p)[i] = (uint32_t)v; break;
  case LONG: ((int64_t *)p)[i] = (int64_t)v; break;
  case ULONG: ((uint64_t *)p)[i] = (uint64_t)v; break;
  default: ((float *)p)[i] = (float)v;
  }
}
static double get(int type, const void *p, size_t i) {
  switch (type) {
  case INT: return ((const int32_t *)p)[i];
  case UINT: return ((const uint32_t *)p)[i];
  case LONG: return (double)((const int64_t *)p)[i];
  case ULONG: return (double)((const uint64_t *)p)[i];
  default: return ((const float *)p)[i];
  }
}
static double lowest(int type) {
  switch (type) {
  case INT: return INT_MIN;
  case LONG: return (double)LONG_MIN;
  case FLOAT: return -INFINITY;
  default: return 0;
  }
}
static double highest(int type) {
  switch (type) {
  case INT: return INT_MAX;
  case UINT: return UINT_MAX;
  case LONG: return (double)LONG_MAX;
  case ULONG: return (double)ULONG_MAX;
  default: return INFINITY;
  }
}

static void run(cl_context ctx, cl_command_queue q, cl_device_id dev, cl_program prog, int type, cl_uint dims,
                const size_t *global, const size_t *local) {
  size_t n = global[0] * (dims > 1 ? global[1] : 1), es = sizes[type];
  void *in = malloc(n * es), *out = malloc(n * es * 10);
  int *flags = malloc(n * 2 * sizeof(int));
  for (size_t i = 0; i < n; i++) put(type, in, i, value(type, i));
  cl_int e;
  cl_mem bi = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n * es, in, &e);
  cl_mem bo = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, n * es * 10, NULL, &e);
  cl_mem bf = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, n * 2 * sizeof(int), NULL, &e);
  cl_kernel k = clCreateKernel(prog, "k", &e);
  // Broadcast from a work-item in the middle of the group, which every group has.
  size_t lx = local[0], ly = dims > 1 ? local[1] : 1;
  size_t lastx = global[0] % lx ? global[0] % lx : lx; // the last group may be short
  cl_uint bx = (cl_uint)((lastx < lx ? lastx : lx) / 2), by = (cl_uint)(ly / 2);
  clSetKernelArg(k, 0, sizeof bi, &bi), clSetKernelArg(k, 1, sizeof bo, &bo), clSetKernelArg(k, 2, sizeof bf, &bf);
  clSetKernelArg(k, 3, sizeof bx, &bx), clSetKernelArg(k, 4, sizeof by, &by);
  e = clEnqueueNDRangeKernel(q, k, dims, NULL, global, local, 0, NULL, NULL);
  if (e) { printf("FAIL: %s, enqueue gives %d\n", names[type], e); failures++; goto done; }
  clEnqueueReadBuffer(q, bo, CL_TRUE, 0, n * es * 10, out, 0, NULL, NULL);
  clEnqueueReadBuffer(q, bf, CL_TRUE, 0, n * 2 * sizeof(int), flags, 0, NULL, NULL);

  // Each group in turn: its work-items in the order of their local linear id.
  size_t gx = (global[0] + lx - 1) / lx, gy = dims > 1 ? global[1] / ly : 1;
  size_t *ids = malloc(lx * ly * sizeof *ids);
  for (size_t by_ = 0; by_ < gy; by_++)
    for (size_t bx_ = 0; bx_ < gx; bx_++) {
      size_t wx = bx_ == gx - 1 ? lastx : lx, m = 0;
      for (size_t y = 0; y < ly; y++)
        for (size_t x = 0; x < wx; x++) ids[m++] = (by_ * ly + y) * global[0] + bx_ * lx + x;
      double sum = 0, mn = highest(type), mx = lowest(type), first = value(type, ids[0]);
      double from = value(type, ids[(dims > 1 ? by * wx : 0) + bx]);
      int all = 1, any = 0;
      for (size_t j = 0; j < m; j++) {
        double v = value(type, ids[j]);
        sum += v, mn = fmin(mn, v), mx = fmax(mx, v);
        all &= v != first, any |= v == first;
      }
      double isum = 0, imn = highest(type), imx = lowest(type);
      for (size_t j = 0; j < m; j++) {
        double v = value(type, ids[j]);
        double want[10] = {sum, mn, mx, isum + v, fmin(imn, v), fmax(imx, v), isum, imn, imx, from};
        isum += v, imn = fmin(imn, v), imx = fmax(imx, v);
        for (int r = 0; r < 10; r++) {
          double got = get(type, out, ids[j] * 10 + r);
          if (got != want[r] && failures < 20) {
            printf("FAIL: %s, %u-D group of %zux%zu, work-item %zu, result %d: %.17g, not %.17g\n", names[type], dims, wx, ly,
                   j, r, got, want[r]);
            failures++;
          }
        }
        if ((flags[ids[j] * 2] != 0) != (all != 0) || (flags[ids[j] * 2 + 1] != 0) != (any != 0)) {
          if (failures < 20) printf("FAIL: %s, all or any, work-item %zu: %d %d\n", names[type], j, flags[ids[j] * 2], flags[ids[j] * 2 + 1]);
          failures++;
        }
      }
    }
  free(ids);
done:
  clReleaseKernel(k), clReleaseMemObject(bi), clReleaseMemObject(bo), clReleaseMemObject(bf);
  free(in), free(out), free(flags);
}

int main(void) {
  cl_platform_id p;
  cl_device_id d;
  clGetPlatformIDs(1, &p, NULL);
  clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &d, NULL);
  cl_bool support = CL_FALSE;
  clGetDeviceInfo(d, CL_DEVICE_WORK_GROUP_COLLECTIVE_FUNCTIONS_SUPPORT, sizeof support, &support, NULL);
  if (!support) { puts("SKIP: no work-group collective functions"); return 0; }
  size_t maxwg;
  clGetDeviceInfo(d, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof maxwg, &maxwg, NULL);
  cl_context ctx = clCreateContext(NULL, 1, &d, NULL, NULL, NULL);
  cl_command_queue q = clCreateCommandQueueWithProperties(ctx, d, NULL, NULL);
  for (int type = INT; type <= FLOAT; type++) {
    char opts[64];
    snprintf(opts, sizeof opts, "-cl-std=CL3.0 -DT=%s", names[type]);
    cl_program prog = clCreateProgramWithSource(ctx, 1, &source, NULL, NULL);
    if (clBuildProgram(prog, 1, &d, opts, NULL, NULL)) {
      char log[4096] = "";
      clGetProgramBuildInfo(prog, d, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
      printf("FAIL: %s does not build:\n%s\n", names[type], log);
      failures++;
      continue;
    }
    static const size_t locals[] = {1, 7, 31, 32, 33, 64, 100, 256, 1000, 1024};
    for (size_t i = 0; i < sizeof locals / sizeof *locals; i++) {
      if (locals[i] > maxwg) continue;
      size_t l = locals[i], g = l * 3;
      run(ctx, q, d, prog, type, 1, &g, &l);
    }
    size_t g2[] = {48, 16}, l2[] = {16, 8};
    run(ctx, q, d, prog, type, 2, g2, l2);
    size_t gs = 1000, ls = 256; // the last group has 232
    run(ctx, q, d, prog, type, 1, &gs, &ls);
    clReleaseProgram(prog);
  }
  if (!failures) puts("PASS: work-group collective functions");
  return failures != 0;
}
