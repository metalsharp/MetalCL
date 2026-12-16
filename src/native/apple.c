/* What Apple's OpenCL.framework exports beyond OpenCL itself, for the OpenCL.framework that
 * stands in for it (which re-exports libMetalCL.dylib). Without these, a program that uses
 * one of them does not start. Sharing with OpenGL and IOSurface is not supported, and not in
 * CL_DEVICE_EXTENSIONS: those functions report an error. The gcl_* functions (OpenCL through
 * Grand Central Dispatch) are missing. */
#define CL_TARGET_OPENCL_VERSION 120
#define CL_USE_DEPRECATED_OPENCL_1_0_APIS
#include <CL/cl.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define API __attribute__((visibility("default")))
#define FAIL(code) do { if (err) *err = code; return NULL; } while (0)

API cl_int clSetMemObjectDestructorAPPLE(cl_mem m, void (*fn)(cl_mem, void *), void *data) { return clSetMemObjectDestructorCallback(m, fn, data); }

/* For use as a context's callback. */
API void clLogMessagesToStdoutAPPLE(const char *text, const void *info, size_t size, void *data) { printf("%s\n", text); }
API void clLogMessagesToStderrAPPLE(const char *text, const void *info, size_t size, void *data) { fprintf(stderr, "%s\n", text); }
API void clLogMessagesToSystemLogAPPLE(const char *text, const void *info, size_t size, void *data) { fprintf(stderr, "%s\n", text); }

API cl_int clCreateContextAndCommandQueueAPPLE(const cl_context_properties *props, cl_uint n, const cl_device_id *devices,
                                               void (*notify)(const char *, const void *, size_t, void *), void *data,
                                               cl_command_queue_properties queue_props, cl_context *context, cl_command_queue *queue) {
  cl_int e;
  if (!context || !queue) return CL_INVALID_VALUE;
  *context = clCreateContext(props, n, devices, notify, data, &e);
  if (e) return e;
  *queue = clCreateCommandQueue(*context, devices[0], queue_props, &e);
  if (e) clReleaseContext(*context), *context = NULL;
  return e;
}

API cl_int clCreateProgramAndKernelsWithSourceAPPLE(cl_context c, cl_uint n, const char **strings, const size_t *lengths, cl_uint n_devices,
                                                    const cl_device_id *devices, const char *options, cl_uint kernels, const char **names, cl_program *program, cl_kernel *out) {
  cl_int e;
  if (!program) return CL_INVALID_VALUE;
  *program = clCreateProgramWithSource(c, n, strings, lengths, &e);
  if (!e) e = clBuildProgram(*program, n_devices, devices, options, NULL, NULL);
  if (e) return e;
  for (cl_uint i = 0; i < kernels; i++) {
    out[i] = clCreateKernel(*program, names[i], &e);
    if (e) return e;
  }
  return CL_SUCCESS;
}

/* Triples of index, size and value. */
API cl_int clSetKernelArgsVaListAPPLE(cl_kernel k, cl_uint n, va_list args) {
  for (cl_uint i = 0; i < n; i++) {
    cl_uint index = va_arg(args, cl_uint);
    size_t size = va_arg(args, size_t);
    cl_int e = clSetKernelArg(k, index, size, va_arg(args, const void *));
    if (e) return e;
  }
  return CL_SUCCESS;
}
API cl_int clSetKernelArgsListAPPLE(cl_kernel k, cl_uint n, ...) {
  va_list args;
  va_start(args, n);
  cl_int e = clSetKernelArgsVaListAPPLE(k, n, args);
  va_end(args);
  return e;
}
API cl_int clSetKernelArgByNameAPPLE(cl_kernel k, const char *name, size_t size, const void *value) {
  cl_uint n;
  cl_int e = clGetKernelInfo(k, CL_KERNEL_NUM_ARGS, sizeof n, &n, NULL);
  if (e) return e;
  for (cl_uint i = 0; name && i < n; i++) {
    char at[256];
    if (!clGetKernelArgInfo(k, i, CL_KERNEL_ARG_NAME, sizeof at, at, NULL) && !strcmp(at, name)) return clSetKernelArg(k, i, size, value);
  }
  return -1060; /* CL_INVALID_ARG_NAME_APPLE */
}

/* Properties for the queue's priority and its number of compute units are hints. */
API cl_command_queue clCreateCommandQueueWithPropertiesAPPLE(cl_context c, cl_device_id d, const intptr_t *props, cl_int *err) {
  cl_command_queue_properties p = 0;
  for (; props && *props; props += 2)
    if (*props == CL_QUEUE_PROPERTIES) p = (cl_command_queue_properties)props[1];
    else if (*props != 0x10000013 && *props != 0x10000014) FAIL(CL_INVALID_VALUE);
  return clCreateCommandQueue(c, d, p, err);
}

/* Not supported. */
API cl_mem clCreateFromGLBuffer(cl_context c, cl_mem_flags f, cl_uint o, cl_int *err) { FAIL(CL_INVALID_OPERATION); }
API cl_mem clCreateFromGLTexture(cl_context c, cl_mem_flags f, cl_uint t, cl_int l, cl_uint o, cl_int *err) { FAIL(CL_INVALID_OPERATION); }
API cl_mem clCreateFromGLTexture2D(cl_context c, cl_mem_flags f, cl_uint t, cl_int l, cl_uint o, cl_int *err) { FAIL(CL_INVALID_OPERATION); }
API cl_mem clCreateFromGLTexture3D(cl_context c, cl_mem_flags f, cl_uint t, cl_int l, cl_uint o, cl_int *err) { FAIL(CL_INVALID_OPERATION); }
API cl_mem clCreateFromGLRenderbuffer(cl_context c, cl_mem_flags f, cl_uint o, cl_int *err) { FAIL(CL_INVALID_OPERATION); }
API cl_int clGetGLObjectInfo(cl_mem m, cl_uint *type, cl_uint *name) { return CL_INVALID_OPERATION; }
API cl_int clGetGLTextureInfo(cl_mem m, cl_uint p, size_t n, void *v, size_t *r) { return CL_INVALID_OPERATION; }
API cl_int clEnqueueAcquireGLObjects(cl_command_queue q, cl_uint n, const cl_mem *m, cl_uint w, const cl_event *l, cl_event *e) { return CL_INVALID_OPERATION; }
API cl_int clEnqueueReleaseGLObjects(cl_command_queue q, cl_uint n, const cl_mem *m, cl_uint w, const cl_event *l, cl_event *e) { return CL_INVALID_OPERATION; }
API cl_int clGetGLContextInfoAPPLE(cl_context c, void *gl, cl_uint p, size_t n, void *v, size_t *r) { return CL_INVALID_OPERATION; }
API cl_event clCreateEventFromGLsyncKHR(cl_context c, void *sync, cl_int *err) { FAIL(CL_INVALID_OPERATION); }
API cl_mem clCreateImageFromIOSurface2DAPPLE(cl_context c, cl_mem_flags f, const cl_image_format *i, size_t w, size_t h, void *s, cl_int *err) { FAIL(CL_INVALID_OPERATION); }
API cl_mem clCreateImageFromIOSurfaceWithPropertiesAPPLE(cl_context c, cl_mem_flags f, void *s, const intptr_t *p, cl_int *err) { FAIL(CL_INVALID_OPERATION); }
