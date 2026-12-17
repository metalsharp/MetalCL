# 9. Direct3D sharing for Windows programs

`cl_khr_d3d10_sharing` and `cl_khr_d3d11_sharing` take Direct3D objects, which exist only in the
Windows half of the Wine module. Whose they are varies: DXVK, Mullion, wined3d, each with its own way
to Metal, or none. None of them can hand its Metal objects to another library.

## Decision

Use nothing but Direct3D's public functions, and copy.

- **The Windows half** (`src/wine/pe/direct3d.c`) has the resource and a staging resource for the one
  subresource that the memory object stands for. Acquiring copies resource, staging, OpenCL object.
  Releasing copies back.
- **The library** (`src/core/runtime/direct3d.mm`) has no Direct3D. It knows which objects belong to a
  resource and who holds them, returns the errors that the extensions specify, and makes the command
  that the program sees. `include/metalcl/direct3d.h` is the interface between the two. The library
  offers the extensions only to a host that says it has the other half, so macOS programs never see them.

## Consequences

- It works with any Direct3D, in 32-bit and 64-bit programs.
- The order is right without Direct3D and Metal sharing a semaphore: mapping the staging resource waits
  for Direct3D, and the blocking read waits for OpenCL.
- `clEnqueueRelease*` returns when OpenCL is done with the objects. A program whose wait list has a
  user event that the same thread sets afterwards would wait for ever.
- `CL_CONTEXT_D3D1x_PREFER_SHARED_RESOURCES_KHR` is false: resources made with the `SHARED` flag are no faster.
- Formats are those in the extensions' tables that OpenCL has, and BGRA. Compressed, depth, sRGB,
  typeless and multisampled textures are refused.
- A resource is given back when the program releases its memory object, even if commands that use the
  memory are still running, so that a swap chain can be resized.
