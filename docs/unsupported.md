# What MetalCL does not support

MetalCL implements every feature that OpenCL 3.1 requires. Everything here is optional in OpenCL 3.1. Programs can ask for each with the query given, and MetalCL answers truthfully.

| Feature | How a program finds out | Why, and what happens |
| --- | --- | --- |
| Fine-grained system SVM and SVM atomics | `CL_DEVICE_SVM_CAPABILITIES` has no `CL_DEVICE_SVM_FINE_GRAIN_SYSTEM` or `CL_DEVICE_SVM_ATOMICS` | Buffers, coarse- and fine-grained, work |
| Any shared virtual memory in 32-bit programs | `CL_DEVICE_SVM_CAPABILITIES` is 0 | The GPU's pointers have 64 bits |
| Multi-sampled images | No `cl_khr_gl_msaa_sharing` | |
| Sharing with IOSurface, Direct3D 9, and any OpenGL but WineMetalGL or Vulkan but MetalVulkan | No extension for it | Programs that offer a choice should be set to copy through memory |
| Sharing Direct3D 12 resources and fences | No handle type for them in `CL_DEVICE_EXTERNAL_MEMORY_IMPORT_HANDLE_TYPES_KHR`, no `cl_khr_external_semaphore_dx_fence` | |
| Atomic arithmetic on `double` and `half` | `CL_DEVICE_DOUBLE_FP_ATOMIC_CAPABILITIES_EXT` and `CL_DEVICE_HALF_FP_ATOMIC_CAPABILITIES_EXT` are 0 | `atomic_double` can be loaded, stored, exchanged and compared, so a program can add with a loop |
| Independent forward progress of sub-groups | `CL_DEVICE_SUB_GROUP_INDEPENDENT_FORWARD_PROGRESS` is false, no `cl_khr_subgroups` | Apple's GPUs do not promise it. The sub-group functions themselves work. |
| Changing a command buffer once it is finalized, and command buffers for several queues | No `cl_khr_command_buffer_mutable_dispatch` or `cl_khr_command_buffer_multi_device` | Command buffers themselves work |
| Exporting a semaphore from a Windows program | `CL_DEVICE_SEMAPHORE_EXPORT_HANDLE_TYPES_KHR` is empty | Wine has no function for it. Create the semaphore in Vulkan and import it. |
| External memory in 32-bit programs | No `cl_khr_external_memory` | Semaphores work |
| CPU devices and dividing a device | One device, of type GPU | `clCreateSubDevices` gives an error |

## Differences in required features

- A pipe carries packets from the kernels that write it to the kernels enqueued after them that read it. Kernels that run at the same time cannot use one pipe to talk to each other.
- Kernels that a kernel enqueues run after it has finished, in the order their events allow, and before its own event completes. The host starts them: Metal's GPU cannot start work. Each enqueue flag allows this order. Of the kernels in a context that can enqueue, one runs at a time, with what it enqueues.
- Generic pointers whose address space the compiler cannot work out are checked when they are used, which is slower than a named address space.
- `printf` keeps up to 1 MB of output for each kernel that is enqueued. The rest is lost.
- `double` is computed in software, since Apple's GPUs have no double precision. Arithmetic, `fma`, `sqrt` and conversions are correctly rounded, with subnormals, and the other math functions are within OpenCL's limits. Arithmetic on `double` is about 6 to 12 times slower than on `float`, measured on an M6. Loading, storing and moving doubles costs no more than for `long`.
- OpenGL sharing (`cl_khr_gl_sharing`) is reported only while the program has WineMetalGL loaded, in a version that can share. Textures and renderbuffers can be shared if their texels are stored as OpenCL reads them: red, red-green and RGBA formats. Depth, RGB, compressed and multisampled ones cannot. `clEnqueueAcquireGLObjects` waits until OpenGL's work is done before it returns; after `clEnqueueReleaseGLObjects`, OpenGL waits on the GPU. `cl_khr_gl_event`, `cl_khr_gl_depth_images` and `cl_khr_gl_msaa_sharing` are not supported.
- Vulkan sharing needs a MetalVulkan that has `VK_KHR_external_memory_fd` and `VK_KHR_external_semaphore_fd`. Buffers and images with one level and one layer are shared without copies. 3D images, arrays and mipmaps are copied when they change hands, so they need `clEnqueueAcquireExternalMemObjectsKHR` and `clEnqueueReleaseExternalMemObjectsKHR` in OpenCL, and ownership transfers to or from `VK_QUEUE_FAMILY_EXTERNAL` in Vulkan. Windows programs also need Wine 12.0 or later, with a Mac driver that passes the extensions on ([the design](decisions/0008-external-memory.md)).
- Direct3D 10 and 11 sharing copies the contents when an object is acquired and when it is released, through a staging resource. `clEnqueueReleaseD3D10ObjectsKHR` and `clEnqueueReleaseD3D11ObjectsKHR` return when OpenCL is done with the objects, so their wait lists must not hold a user event that the same thread sets later. Compressed, depth, sRGB, typeless and multisampled textures cannot be shared ([the design](decisions/0009-direct3d.md)).
- 64-bit atomics are done under locks that MetalCL keeps, since Apple's GPUs have none but a minimum and maximum. They are atomic among themselves, and slower than 32-bit ones: on an M6, about a third of the speed when spread over a million counters, and about 80 times slower when every work-item uses the same one. A 32-bit atomic on half of a 64-bit value is not atomic with a 64-bit one on all of it.
- Cooperative matrices (`cl_khr_cooperative_matrix`) have 8, 16 or 32 rows and columns, all sizes of one multiplication being equal, and the types that `clGetDeviceCooperativeMatrixInfoKHR` lists: `float`, `half`, `half` added up in `float`, and 8-bit integers added up in 32 bits, saturating or not. They need sub-groups of 32, which is what Apple's GPUs have. The extension is for SPIR-V: OpenCL C has no syntax for it. The neural accelerators of newer GPUs are not used, since Metal documents no interface that a compiler could generate code for.
- bfloat16 and 8-bit floating point are for storing numbers: kernels convert them to another type to calculate, except for bfloat16's dot product. That is what `SPV_KHR_bfloat16` and `SPV_EXT_float8` define. OpenCL itself has no types for them yet. There are no cooperative matrices of them, and no 4-bit formats, whose OpenCL extension is a draft.
- Division and square root of `float` are not correctly rounded (`CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT` is not set). They are within the limits of OpenCL.
