// Queues of one context that wait for each other. The first wait finds a batch that went to
// the GPU without a signal for other queues, and later ones find batches that have it
// (queue.mm), so each case starts with a new context.
//   clang -O2 -Iinclude -Ivendor/opencl-headers tests/gpu/cross_queue.c -L<lib> -lMetalCL -Wl,-rpath,<lib> -o cross_queue
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static cl_device_id dev;
static int failed;
#define OK(x) do { cl_int e_ = (x); if (e_) { printf("%s: %d\n", #x, e_); exit(1); } } while (0)

static const char *src =
    "kernel void slow(global uint *a, uint n) { size_t i = get_global_id(0); uint v = a[i]; for (uint k = 0; k < n; k++) v = v * 1664525u + 1013904223u; a[i] = v | 1; }"
    "kernel void step(global uint *a) { size_t i = get_global_id(0); a[i] = a[i] * 3 + 1; }";
enum { N = 4096 };

struct Set { cl_context c; cl_command_queue q[3]; cl_program p; cl_kernel slow, step; cl_mem a; };
static struct Set make(cl_command_queue_properties props) {
  struct Set s;
  cl_int e;
  s.c = clCreateContext(0, 1, &dev, 0, 0, &e); OK(e);
  for (int i = 0; i < 3; i++) { s.q[i] = clCreateCommandQueue(s.c, dev, props, &e); OK(e); }
  s.p = clCreateProgramWithSource(s.c, 1, &src, 0, &e); OK(e);
  OK(clBuildProgram(s.p, 0, 0, "", 0, 0));
  s.slow = clCreateKernel(s.p, "slow", &e); OK(e);
  s.step = clCreateKernel(s.p, "step", &e); OK(e);
  s.a = clCreateBuffer(s.c, 0, N * 4, 0, &e); OK(e);
  cl_uint z = 0;
  OK(clEnqueueFillBuffer(s.q[0], s.a, &z, 4, 0, N * 4, 0, 0, 0));
  OK(clFinish(s.q[0]));
  OK(clSetKernelArg(s.slow, 0, sizeof s.a, &s.a));
  OK(clSetKernelArg(s.step, 0, sizeof s.a, &s.a));
  return s;
}
static void drop(struct Set s) {
  clReleaseMemObject(s.a), clReleaseKernel(s.slow), clReleaseKernel(s.step), clReleaseProgram(s.p);
  for (int i = 0; i < 3; i++) clReleaseCommandQueue(s.q[i]);
  clReleaseContext(s.c);
}
static cl_uint slowly(cl_uint n) { cl_uint v = 0; while (n--) v = v * 1664525u + 1013904223u; return v | 1; }

// `flushed`: whether the first batch is on its way when the other queue asks for it.
// `polled`: wait by asking for the status after a flush, which nothing but the GPU moves on.
static void chain(const char *name, cl_command_queue_properties props, int flushed, int polled, int hops) {
  int bad = 0;
  for (int round = 0; round < 20; round++) {
    struct Set s = make(props);
    cl_uint n = 200000, want = slowly(n);
    size_t g = N;
    cl_event e, f;
    OK(clSetKernelArg(s.slow, 1, 4, &n));
    OK(clEnqueueNDRangeKernel(s.q[0], s.slow, 1, 0, &g, 0, 0, 0, &e));
    if (flushed) OK(clFlush(s.q[0]));
    for (int h = 1; h <= hops; h++) {
      OK(clEnqueueNDRangeKernel(s.q[h % 3], s.step, 1, 0, &g, 0, 1, &e, &f));
      if (flushed) OK(clFlush(s.q[h % 3]));
      clReleaseEvent(e), e = f, want = want * 3 + 1;
    }
    if (polled) {
      OK(clFlush(s.q[hops % 3]));
      cl_int st = CL_QUEUED;
      for (int ms = 0; st > CL_COMPLETE && ms < 10000; ms++) { usleep(1000); OK(clGetEventInfo(e, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof st, &st, 0)); }
      if (st != CL_COMPLETE) { printf("%s: status %d after 10 s\n", name, st); exit(1); }
    } else OK(clWaitForEvents(1, &e));
    clReleaseEvent(e);
    static cl_uint out[N];
    OK(clEnqueueReadBuffer(s.q[hops % 3], s.a, CL_TRUE, 0, sizeof out, out, 0, 0, 0));
    for (int i = 0; i < N; i++) bad += out[i] != want;
    drop(s);
  }
  printf("%-44s %s\n", name, bad ? "FAIL" : "ok");
  failed += bad != 0;
}

int main(void) {
  cl_platform_id p;
  OK(clGetPlatformIDs(1, &p, 0));
  OK(clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &dev, 0));
  const cl_command_queue_properties any = CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE;
  chain("one wait, batch already sent", 0, 1, 0, 1);
  chain("one wait, batch still open", 0, 0, 0, 1);
  chain("one wait, status asked for", 0, 1, 1, 1);
  chain("thirty waits around three queues", 0, 1, 0, 30);
  chain("thirty waits, nothing flushed", 0, 0, 0, 30);
  chain("thirty waits, status asked for", 0, 1, 1, 30);
  chain("thirty waits, out of order", any, 1, 0, 30);
  chain("thirty waits, profiling", CL_QUEUE_PROFILING_ENABLE, 1, 0, 30);
  return failed != 0;
}
