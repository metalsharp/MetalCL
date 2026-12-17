// What single programs need. Houdini passes -cl-enable-amd64, an option of Apple's compiler that nothing documents,
// and asks for a device property numbered 0 when it sees cl_khr_device_uuid, so it runs with
// METALCL_HIDE_EXTENSIONS=cl_khr_device_uuid.
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failed;
static void check(int ok, const char *what) { printf("%s: %s\n", ok ? "pass" : "FAIL", what), failed |= !ok; }

// As a whole word, since one name can begin another.
static int has(const char *list, const char *name) {
  size_t n = strlen(name);
  for (const char *p = list; (p = strstr(p, name)); p += n)
    if ((p == list || p[-1] == ' ') && (p[n] == ' ' || !p[n])) return 1;
  return 0;
}

int main(void) {
  setenv("METALCL_HIDE_EXTENSIONS", "cl_khr_device_uuid,cl_khr_subgroup_shuffle", 1);
  cl_platform_id pl;
  cl_device_id d;
  if (clGetPlatformIDs(1, &pl, NULL) || clGetDeviceIDs(pl, CL_DEVICE_TYPE_GPU, 1, &d, NULL)) return puts("no device"), 1;
  char list[8192] = "";
  clGetDeviceInfo(d, CL_DEVICE_EXTENSIONS, sizeof list, list, NULL);
  check(!has(list, "cl_khr_device_uuid") && !has(list, "cl_khr_subgroup_shuffle"), "the hidden extensions are not listed");
  check(has(list, "cl_khr_fp64") && has(list, "cl_khr_subgroup_shuffle_relative"), "the others still are");
  static cl_name_version v[256];
  size_t size = 0;
  int seen = 0;
  clGetDeviceInfo(d, CL_DEVICE_EXTENSIONS_WITH_VERSION, sizeof v, v, &size);
  for (size_t i = 0; i < size / sizeof *v; i++) seen |= !strcmp(v[i].name, "cl_khr_device_uuid");
  check(size && !seen, "nor in the list with versions");

  cl_context c = clCreateContext(NULL, 1, &d, NULL, NULL, NULL);
  const char *source = "kernel void k(global int *o) { o[0] = 1; }";
  const char *options[] = {"-cl-enable-amd64", "-cl-enable-nothing"};
  for (int i = 0; i < 2; i++) {
    cl_program p = clCreateProgramWithSource(c, 1, &source, NULL, NULL);
    cl_int e = clBuildProgram(p, 1, &d, options[i], NULL, NULL);
    check(e == (i ? CL_INVALID_BUILD_OPTIONS : CL_SUCCESS), options[i]);
    clReleaseProgram(p);
  }
  clReleaseContext(c);
  return failed;
}
