// The dispatch table, and extension functions by name.
#include "objects.h"

using namespace mcl;

// cl_khr_* names of functions that are core by now.
API cl_command_queue CL_API_CALL clCreateCommandQueueWithPropertiesKHR(cl_context c, cl_device_id d, const cl_queue_properties_khr *p, cl_int *e) { return clCreateCommandQueueWithProperties(c, d, p, e); }
API cl_program CL_API_CALL clCreateProgramWithILKHR(cl_context c, const void *il, size_t n, cl_int *e) { return clCreateProgramWithIL(c, il, n, e); }
API cl_int CL_API_CALL clGetKernelSubGroupInfoKHR(cl_kernel k, cl_device_id d, cl_kernel_sub_group_info q, size_t in, const void *iv, size_t n, void *v, size_t *r) { return clGetKernelSubGroupInfo(k, d, q, in, iv, n, v, r); }
API cl_int CL_API_CALL clGetKernelSuggestedLocalWorkSizeKHR(cl_command_queue q, cl_kernel k, cl_uint d, const size_t *o, const size_t *g, size_t *l) { return clGetKernelSuggestedLocalWorkSize(q, k, d, o, g, l); }

API void *CL_API_CALL clGetExtensionFunctionAddress(const char *name);
API void *CL_API_CALL clGetExtensionFunctionAddressForPlatform(cl_platform_id p, const char *name) { return valid(p) ? clGetExtensionFunctionAddress(name) : nullptr; }

static void *const kTable[] = {
#include "dispatch.inc"
};
static_assert(sizeof kTable == sizeof(cl_icd_dispatch));

void *CL_API_CALL clGetExtensionFunctionAddress(const char *name) {
  if (!name) return nullptr;
#define E(f) if (!strcmp(name, #f)) return (void *)f
  E(clIcdGetPlatformIDsKHR);
  E(clCreateCommandQueueWithPropertiesKHR);
  E(clCreateProgramWithILKHR);
  E(clGetKernelSubGroupInfoKHR);
  E(clGetKernelSuggestedLocalWorkSizeKHR);
  E(clCreateCommandBufferKHR);
  E(clRetainCommandBufferKHR);
  E(clReleaseCommandBufferKHR);
  E(clFinalizeCommandBufferKHR);
  E(clEnqueueCommandBufferKHR);
  E(clGetCommandBufferInfoKHR);
  E(clCommandBarrierWithWaitListKHR);
  E(clCommandCopyBufferKHR);
  E(clCommandCopyBufferRectKHR);
  E(clCommandCopyBufferToImageKHR);
  E(clCommandCopyImageKHR);
  E(clCommandCopyImageToBufferKHR);
  E(clCommandFillBufferKHR);
  E(clCommandFillImageKHR);
  E(clCommandNDRangeKernelKHR);
  E(clCommandSVMMemcpyKHR);
  E(clCommandSVMMemFillKHR);
  E(clGetDeviceCooperativeMatrixInfoKHR);
  E(clCreateSemaphoreWithPropertiesKHR);
  E(clEnqueueWaitSemaphoresKHR);
  E(clEnqueueSignalSemaphoresKHR);
  E(clGetSemaphoreInfoKHR);
  E(clRetainSemaphoreKHR);
  E(clReleaseSemaphoreKHR);
  E(clGetSemaphoreHandleForTypeKHR);
  E(clEnqueueAcquireExternalMemObjectsKHR);
  E(clEnqueueReleaseExternalMemObjectsKHR);
  E(clGetGLContextInfoKHR);
  E(clCreateFromGLBuffer);
  E(clCreateFromGLTexture);
  E(clCreateFromGLTexture2D);
  E(clCreateFromGLTexture3D);
  E(clCreateFromGLRenderbuffer);
  E(clGetGLObjectInfo);
  E(clGetGLTextureInfo);
  E(clEnqueueAcquireGLObjects);
  E(clEnqueueReleaseGLObjects);
#undef E
  return nullptr;
}

__attribute__((constructor)) static void init() { g_client.dispatch = kTable; }
