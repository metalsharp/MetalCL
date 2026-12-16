# What MetalCL does not support

MetalCL implements every feature that OpenCL 3.1 requires. Everything here is optional in OpenCL 3.1. Programs can ask for each with the query given, and MetalCL answers truthfully.

| Feature | How a program finds out | Why, and what happens |
| --- | --- | --- |
| Double precision | `CL_DEVICE_DOUBLE_FP_CONFIG` is 0, no `cl_khr_fp64` | Apple's GPUs have none. Kernels that use `double` do not compile. |
| Enqueuing from kernels | `CL_DEVICE_DEVICE_ENQUEUE_CAPABILITIES` is 0 | Metal has no counterpart |
| Pipes | `CL_DEVICE_PIPE_SUPPORT` is false | `clCreatePipe` gives `CL_INVALID_OPERATION` |
| Generic address space | `CL_DEVICE_GENERIC_ADDRESS_SPACE_SUPPORT` is false | Metal has no pointers that can refer to both local and global memory |
| Program-scope variables that kernels can write | No `__opencl_c_program_scope_global_variables` | Constants at program scope work |
| Work-group collective functions, such as `work_group_reduce_add` | `CL_DEVICE_WORK_GROUP_COLLECTIVE_FUNCTIONS_SUPPORT` is false | The same functions for sub-groups work |
| Fine-grained shared virtual memory | `CL_DEVICE_SVM_CAPABILITIES` has only `CL_DEVICE_SVM_COARSE_GRAIN_BUFFER` | Coarse-grained buffers work |
| Any shared virtual memory in 32-bit programs | `CL_DEVICE_SVM_CAPABILITIES` is 0 | The GPU's pointers have 64 bits |
| Mipmapped and multi-sampled images | No `cl_khr_mipmap_image` or `cl_khr_gl_msaa_sharing` | |
| Sharing with OpenGL, Direct3D, Vulkan or IOSurface | No extension for it | Programs that offer a choice should be set to copy through memory |
| 64-bit atomics | No `cl_khr_int64_base_atomics` | Apple's GPUs have only minimum and maximum |
| Independent forward progress of sub-groups | `CL_DEVICE_SUB_GROUP_INDEPENDENT_FORWARD_PROGRESS` is false, no `cl_khr_subgroups` | Apple's GPUs do not promise it. The sub-group functions themselves work. |
| Command buffers, semaphores and external memory | No `cl_khr_command_buffer`, `cl_khr_semaphore`, `cl_khr_external_memory` | |
| CPU devices and dividing a device | One device, of type GPU | `clCreateSubDevices` gives an error |

## Differences in required features

- `printf` keeps up to 1 MB of output for each kernel that is enqueued. The rest is lost.
- Division and square root of `float` are not correctly rounded (`CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT` is not set). They are within the limits of OpenCL.
