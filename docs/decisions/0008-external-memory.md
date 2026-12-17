# 8. Memory and semaphores shared with Vulkan

`cl_khr_external_memory` and `cl_khr_external_semaphore` take objects of another API as handles. On
macOS that other API is Vulkan through MetalVulkan, whose driver and MetalCL both end at Metal.

## Handles

Metal's own shared objects (`MTLSharedEvent`, `MTLSharedTexture`, IOSurface) are Objective-C objects or Mach ports.
OpenCL and Vulkan have no handle type for those that the two specifications share, and Wine's Vulkan
layer is built on file descriptors. So both sides use the `OPAQUE_FD` types:

- **Memory** is a POSIX shared memory object. Each side maps it and wraps the mapping in a Metal
  buffer with `newBufferWithBytesNoCopy`. Nothing is copied, and it works between processes.
- **An image** is rows of texels in that memory, aligned as Metal wants a linear texture's rows, one
  layer after the other, then the smaller mipmap levels. This holds for Vulkan's optimal tiling too,
  so MetalCL reports that it assumes linear images. A 1D or 2D image with one level is a linear
  texture on the memory itself. Metal has no such textures for 3D images, arrays, mipmaps and depth.
  Those have a texture of their own, and the contents move when the image changes hands:
  `clEnqueueAcquireExternalMemObjectsKHR` and `clEnqueueReleaseExternalMemObjectsKHR` in OpenCL, a
  queue family ownership transfer to or from `VK_QUEUE_FAMILY_EXTERNAL` in Vulkan.
- **A semaphore** is a page of shared memory that counts signals and waits. The n-th wait is for the
  n-th signal, both numbered when they are enqueued. Inside one process the GPU waits on a Metal
  event. Between processes the signal goes through the CPU.

`src/core/runtime/shared_semaphore.h` is the same file in both projects. A change to it must be made in both.

## Device identity

Programs match devices by `CL_DEVICE_UUID_KHR` and `VkPhysicalDeviceIDProperties::deviceUUID`. MetalCL computes
the UUID and LUID as MoltenVK does.

## Windows programs

Wine keeps a descriptor inside a D3DKMT object and gives the program a handle for it. `metalcl.so`
opens the handle with the functions `win32u.so` exports and asks for the descriptor with an escape.
MetalCL then offers `cl_khr_external_memory_win32` and `cl_khr_external_semaphore_win32` instead.

- It needs Wine 12.0 or later, which has the escape. Older ones are recognised, and the extensions are not offered.
- It needs Wine's Mac driver to translate the Vulkan extensions, as its Linux drivers do.
- OpenCL cannot export a semaphore there: Wine has no function that makes a handle for a descriptor
  from elsewhere. Create the semaphore in Vulkan and import it.
- 32-bit programs get semaphores only. Their mapped memory must lie below 4 GB, and Wine does not
  give them Vulkan memory handles either.
