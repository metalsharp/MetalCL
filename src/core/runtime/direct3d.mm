// cl_khr_d3d10_sharing and cl_khr_d3d11_sharing for Windows programs: the half without
// Direct3D (metalcl/direct3d.h). src/wine/pe/direct3d.c is the other.
#include "objects.h"

using namespace mcl;

namespace mcl {

// The two extensions are the same but for their constants.
struct Version {
  cl_command_type acquire, release;
  cl_int no_device, no_resource, held, not_held;
};
static const Version &version(int v) {
  static const Version d3d10 = {CL_COMMAND_ACQUIRE_D3D10_OBJECTS_KHR, CL_COMMAND_RELEASE_D3D10_OBJECTS_KHR, CL_INVALID_D3D10_DEVICE_KHR,
                                CL_INVALID_D3D10_RESOURCE_KHR, CL_D3D10_RESOURCE_ALREADY_ACQUIRED_KHR, CL_D3D10_RESOURCE_NOT_ACQUIRED_KHR},
                       d3d11 = {CL_COMMAND_ACQUIRE_D3D11_OBJECTS_KHR, CL_COMMAND_RELEASE_D3D11_OBJECTS_KHR, CL_INVALID_D3D11_DEVICE_KHR,
                                CL_INVALID_D3D11_RESOURCE_KHR, CL_D3D11_RESOURCE_ALREADY_ACQUIRED_KHR, CL_D3D11_RESOURCE_NOT_ACQUIRED_KHR};
  return v == 10 ? d3d10 : d3d11;
}

cl_int checkHeld(cl_mem m) {
  while (m->parent) m = m->parent.get();
  return !m->d3d || m->d3d->held ? CL_SUCCESS : version(m->d3d->version).not_held;
}

bool importDirect3D(cl_mem_properties name, cl_mem_properties value, Direct3DObject &o) {
  if (!g_client.direct3d) return false;
  switch (name) {
  case CL_MEM_D3D10_RESOURCE_KHR: case CL_MEM_D3D11_RESOURCE_KHR:
    if (o.version) return false;
    o.version = name == CL_MEM_D3D10_RESOURCE_KHR ? 10 : 11, o.resource = value;
    return true;
  case CL_IMAGE_D3D10_SUBRESOURCE_KHR: case CL_IMAGE_D3D11_SUBRESOURCE_KHR: o.subresource = (cl_uint)value; return true;
  }
  return false;
}

cl_int shareDirect3D(cl_context c, cl_context_properties name, cl_context_properties device) {
  int v = name == CL_CONTEXT_D3D10_DEVICE_KHR ? 10 : 11;
  if (!device) return version(v).no_device;
  c->direct3d = v;
  return CL_SUCCESS;
}

cl_int direct3DInfo(cl_mem m, cl_uint name, Info &i) {
  int v = name == CL_MEM_D3D10_RESOURCE_KHR || name == CL_IMAGE_D3D10_SUBRESOURCE_KHR ? 10 : 11;
  if (!m->d3d || m->d3d->version != v) return version(v).no_resource;
  if (name == CL_MEM_D3D10_RESOURCE_KHR || name == CL_MEM_D3D11_RESOURCE_KHR) return i.put<size_t>(m->d3d->resource);
  return i.put<cl_uint>(m->d3d->subresource);
}

} // namespace mcl

API cl_int CL_API_CALL clHandOverDirect3DObjectsMCL(cl_command_queue q, cl_command_type type, cl_bool finish, cl_uint count, const cl_mem *mems,
                                                    cl_uint n, const cl_event *l, cl_event *ev) {
  if (!hostQueue(q)) return CL_INVALID_COMMAND_QUEUE;
  cl_context c = q->context.get();
  const bool d3d10 = type == CL_COMMAND_ACQUIRE_D3D10_OBJECTS_KHR || type == CL_COMMAND_RELEASE_D3D10_OBJECTS_KHR;
  const int v = d3d10 ? 10 : 11;
  const bool acquire = type == version(v).acquire;
  if (!finish) {
    if (c->direct3d != v) return CL_INVALID_CONTEXT;
    if (!count != !mems) return CL_INVALID_VALUE;
    if (cl_int e = checkWaitList(c, n, l)) return e;
    for (cl_uint i = 0; i < count; i++) {
      if (!valid(mems[i]) || !mems[i]->d3d || mems[i]->d3d->version != v) return CL_INVALID_MEM_OBJECT;
      if (mems[i]->context.get() != c) return CL_INVALID_CONTEXT;
      if (mems[i]->d3d->held == acquire) return acquire ? version(v).held : version(v).not_held;
    }
    if (acquire)
      for (cl_uint i = 0; i < count; i++) mems[i]->d3d->held = true;
    return CL_SUCCESS;
  }
  @autoreleasepool {
    Event e = newCommand(q, type);
    for (cl_uint i = 0; i < count; i++) {
      e->mems.push_back(Ref<_cl_mem>(mems[i]));
      mems[i]->d3d->held = acquire;
    }
    return submit(e, n, l, ev);
  }
}
