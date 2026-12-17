# Conformance test results

Results of the [OpenCL Conformance Tests](https://github.com/KhronosGroup/OpenCL-CTS) of the Khronos Group, at their commit `8528a49b`, on an Apple M6 Mac (12-core GPU) with macOS 27.3.

Khronos has not reviewed these results, and MetalCL is not a certified conformant implementation.

## MetalCL 1.3.1

The suites that the changes since 1.3.0 could affect. None failed.

- **macOS:** `allocations` 12, `api` 165, `basic` 109, `buffers` 94, `compiler` 75, `computeinfo` 4, `device_execution` 12, `events` 30, `multiple_device_context` 7, `profiling` 33, `vulkan` 17, `extensions/cl_khr_command_buffer` 121, `extensions/cl_khr_external_semaphore` 10 and `extensions/cl_khr_semaphore` 29.
- **Wine:** `events` 30, `multiple_device_context` 7 and `profiling` 33, each in x86_64 Wine (64-bit and 32-bit) and arm64 Wine (64-bit).

## MetalCL 1.3.0

The suites that test what 1.2 and 1.3 add, and those their changes could affect. The full run of every suite, below, is of 1.0.

| Suite | macOS | x86_64 Wine, 64-bit | x86_64 Wine, 32-bit | arm64 Wine, 64-bit | arm64 Wine, 32-bit |
| --- | ---: | ---: | ---: | ---: | ---: |
| `api` | 165 | 165 | 163 | 165 | 163 |
| `basic` | 109 | 108 | 108 | 108 | 108 |
| `buffers` | 94 | 94 | 94 | 94 | 94 |
| `computeinfo` | 4 | 4 | 4 | 4 | 4 |
| `generic_address_space` | 23 | 23 | 22 | 23 | 22 |
| `printf` | 22 | 21, 1 failed | 21, 1 failed | 21, 1 failed | 21, 1 failed |
| `extensions/cl_khr_command_buffer` | 121 | 121 | 114 | 121 | 114 |
| `extensions/cl_khr_cooperative_matrix` | 22 | 22 | 22 | 22 | 22 |
| `extensions/cl_khr_semaphore` | 29 | 27 | 27 | 27 | 27 |
| `gl` |  | 51 | 51 | 51 | 51 |
| `d3d10` |  | 6 | 6 | 6 | 6 |
| `d3d11` |  | 6 | 6 | 6 | 6 |
| `extensions/cl_khr_external_semaphore` | 10 | 9 |  | 9 |  |
| `vulkan` | 17 | 11, 6 failed |  | 11, 6 failed |  |

- **x86_64 Wine** is Wine Devel 11.23, except for `d3d10`, `d3d11`, `vulkan` and `cl_khr_external_semaphore`: those ran in MetalSharp's x86_64 Wine 12.0-rc1. In Wine Devel, `d3d11` passes as a 64-bit program, a 32-bit one crashes or hangs about half the time inside Wine's own Direct3D, also without OpenCL, and `d3d10` finds no device.
- **`vulkan`, `cl_khr_external_semaphore` and `gl`** need versions of MetalVulkan, Wine and WineMetalGL that can share, which were built for these tests. The six `vulkan` tests that fail export a semaphore from a Windows program, which Wine has no function for.
- **`printf`** fails in Wine for the reason given for 1.0.

Also on macOS, none failed: `SVM` 17, `allocations` 12, `compiler` 75, `device_execution` 12, `events` 30, `mem_host_flags` 9, `multiple_device_context` 7, `pipes` 55, `subgroups` 12, `workgroups` 14, `images/clCopyImage` 672, `images/clFillImage` 216, `images/clGetInfo` 72, `images/clReadWriteImage` 288, `images/kernel_image_methods` 72 and `images/samplerlessReads` 216. `c11_atomics`, with the 64-bit types, passes all 34 from SPIR-V, on an earlier build that lacks the last changes.

## MetalCL 1.1.0

The suites run for 1.1.0: every suite that tests what 1.1.0 adds, and those its changes could affect, natively on arm64. Each ran on the newest build of the 1.1.0 code at the time, in the last hours before the release. None failed. The full run of every suite, below, is of 1.0, in which double precision, the generic address space, program-scope variables, work-group collectives, pipes, enqueuing from kernels and mipmaps were skipped as not supported.

Skipped tests are optional features that MetalCL does not support, as in 1.0: some pixel formats and image extensions, `cl_khr_subgroups`, and tests that need several devices. From SPIR-V, the test suite also skips the tests that need OpenCL C source.

|  | macOS | macOS, SPIR-V |
| --- | ---: | ---: |
| Passed | 3,049 | 454 |
| Failed | 0 | 0 |
| Skipped | 1,862 | 85 |

| Suite | macOS | macOS, SPIR-V |
| --- | ---: | ---: |
| `SVM` | 17 |  |
| `allocations` | 12 |  |
| `api` | 165 | 160 |
| `atomics` | 13 |  |
| `basic` | 109 | 107 |
| `buffers` | 94 |  |
| `c11_atomics` | 34 |  |
| `commonfns` | 19 | 19 |
| `compiler` | 75 | 10 |
| `computeinfo` | 4 |  |
| `contractions` | 16 |  |
| `conversions` | 1, all 1,045 conversions, fewer values (`-w`) |  |
| `device_execution` | 12 | 12 |
| `device_timer` | 2 |  |
| `events` | 30 |  |
| `generic_address_space` | 23 |  |
| `geometrics` | 8 | 8 |
| `half` | 13 | 13 |
| `images/clCopyImage` | 672 |  |
| `images/clFillImage` | 216 |  |
| `images/clGetInfo` | 72 |  |
| `images/clReadWriteImage` | 288 |  |
| `images/kernel_image_methods` | 72 |  |
| `images/kernel_read_write` | 240 |  |
| `images/samplerlessReads` | 216 |  |
| `integer_ops` | 67 |  |
| `math_brute_force` | 106: scalar doubles only, fewer values (`-w`) |  |
| `mem_host_flags` | 9 |  |
| `non_uniform_work_group` | 12 |  |
| `pipes` | 55 | 55 |
| `printf` | 22 | 22 |
| `profiling` | 33 |  |
| `relationals` | 17 | 17 |
| `select` | 22 | 22 |
| `spirv_new` | 242 |  |
| `subgroups` | 12 |  |
| `thread_dimensions` | 6 |  |
| `vectors` | 9 | 9 |
| `workgroups` | 14 |  |

## MetalCL 1.0: every suite, in six configurations

All suites in full, with MetalCL commit `e598b53` on an Apple M6 Mac (12-core GPU) with macOS 27.3. The x86_64 Wine is Wine Devel 11.23 through Rosetta; the arm64 Wine is the one in MetalSharp 1.14.0 (Wine 12.0-rc1), which runs x86 programs with FEX.

Generated by [tests/cts/report.py](../tests/cts/report.py).

|  | macOS | macOS, SPIR-V | x86_64 Wine, 64-bit | x86_64 Wine, 32-bit | arm64 Wine, 64-bit | arm64 Wine, 32-bit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Passed | 2,651 | 2,580 | 2,649 | 2,630 | 2,649 | 2,628 |
| Failed | 0 | 0 | 1 | 1 | 1 | 3 |
| Skipped: optional feature that is not supported | 2,539 | 2,610 | 2,539 | 2,551 | 2,539 | 2,551 |

### Failures

| Reason | macOS | macOS, SPIR-V | x86_64 Wine, 64-bit | x86_64 Wine, 32-bit | arm64 Wine, 64-bit | arm64 Wine, 32-bit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Windows only. The test expects `%06.5i` to pad with spaces, as C says, and compares with what the C library prints. Wine's pads with zeros. MetalCL's output is right. | 0 | 0 | 1 | 1 | 1 | 1 |
| arm64 Wine, 32-bit only. The test computes its reference results on the CPU, and in MetalSharp's arm64 Wine 32-bit x86 code runs under FEX, which by default calculates with less precision than real x87, for speed. Here the reference results are wrong: `tgamma` of about 781 gives NaN instead of infinity. MetalCL's results are the same as in the other runs, where they pass. With `FEX_X87REDUCEDPRECISION=0` these two tests pass, but then FEX's x87 remainder gives `fmod` references that cannot be right, such as a remainder larger than the divisor. | 0 | 0 | 0 | 0 | 0 | 2 |

### Why tests were skipped

| Reason | macOS | macOS, SPIR-V | x86_64 Wine, 64-bit | x86_64 Wine, 32-bit | arm64 Wine, 64-bit | arm64 Wine, 32-bit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Optional pixel formats: 565, 555, 101010, 10X6, 12X4, 14X2 and INT24 | 1,476 | 1,476 | 1,476 | 1,476 | 1,476 | 1,476 |
| Mipmapped images (`cl_khr_mipmap_image`) | 613 | 613 | 613 | 613 | 613 | 613 |
| Extensions that are not supported | 255 | 255 | 255 | 248 | 255 | 248 |
| Pipes | 56 | 56 | 56 | 56 | 56 | 56 |
| `cl_ext_image_requirements_info`, `cl_ext_image_from_buffer`, `cl_ext_image_raw10_raw12` | 39 | 39 | 39 | 39 | 39 | 39 |
| Generic address space | 23 | 23 | 23 | 23 | 23 | 23 |
| Immutable memory objects (`cl_ext_immutable_memory_objects`) | 22 | 22 | 22 | 22 | 22 | 22 |
| Enqueuing from kernels | 15 | 15 | 15 | 15 | 15 | 15 |
| Work-group collective functions | 14 | 14 | 14 | 14 | 14 | 14 |
| Tests that need OpenCL C source, which the test suite skips when it gives programs as SPIR-V. They run, and pass, in the macOS run. | 0 | 71 | 0 | 0 | 0 | 0 |
| Needs several devices, multi-sampled images shared with OpenGL, or a missing compiler | 7 | 7 | 7 | 7 | 7 | 7 |
| Shared virtual memory: 32-bit programs | 0 | 0 | 0 | 19 | 0 | 19 |
| `cl_khr_subgroups`, which adds independent forward progress to the sub-groups of OpenCL 3.1. Apple's GPUs do not promise it. | 6 | 6 | 6 | 6 | 6 | 6 |
| Program-scope variables | 4 | 4 | 4 | 4 | 4 | 4 |
| Double precision (`cl_khr_fp64`) | 4 | 4 | 4 | 4 | 4 | 4 |
| `cl_khr_expect_assume` | 2 | 2 | 2 | 2 | 2 | 2 |
| SPIR-V extensions `SPV_EXT_optnone` and `SPV_KHR_linkonce_odr` | 2 | 2 | 2 | 2 | 2 | 2 |
| There is no PCI bus | 1 | 1 | 1 | 1 | 1 | 1 |

### By suite

Passed, and failed if any. A suite without numbers tests only what is not supported.

| Suite | macOS | macOS, SPIR-V | x86_64 Wine, 64-bit | x86_64 Wine, 32-bit | arm64 Wine, 64-bit | arm64 Wine, 32-bit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `allocations` | 12 | 12 | 12 | 12 | 12 | 12 |
| `api` | 162 | 157 | 162 | 160 | 162 | 160 |
| `atomics` | 13 | 13 | 13 | 13 | 13 | 13 |
| `basic` | 105 | 104 | 104 | 104 | 104 | 104 |
| `buffers` | 94 | 94 | 94 | 94 | 94 | 94 |
| `c11_atomics` | 34 | 34 | 34 | 34 | 34 | 34 |
| `commonfns` | 19 | 19 | 19 | 19 | 19 | 19 |
| `compiler` | 75 | 10 | 75 | 75 | 75 | 75 |
| `computeinfo` | 4 | 4 | 4 | 4 | 4 | 4 |
| `contractions` | 16 | 16 | 16 | 16 | 16 | 16 |
| `conversions` | 1 | 1 | 1 | 1 | 1 | 0, 1 failed |
| `device_execution` |  |  |  |  |  |  |
| `device_partition` | 9 | 9 | 9 | 9 | 9 | 9 |
| `device_timer` | 2 | 2 | 2 | 2 | 2 | 2 |
| `events` | 30 | 30 | 30 | 30 | 30 | 30 |
| `extensions/cl_ext_buffer_device_address` |  |  |  |  |  |  |
| `extensions/cl_ext_cxx_for_opencl` |  |  |  |  |  |  |
| `extensions/cl_khr_command_buffer` |  |  |  |  |  |  |
| `extensions/cl_khr_command_buffer/cl_khr_command_buffer_mutable_dispatch` |  |  |  |  |  |  |
| `extensions/cl_khr_dx9_media_sharing` |  |  |  |  |  |  |
| `extensions/cl_khr_external_memory_ahb` |  |  |  |  |  |  |
| `extensions/cl_khr_external_memory_dma_buf` |  |  |  |  |  |  |
| `extensions/cl_khr_external_semaphore` | 1 | 1 | 1 | 1 | 1 | 1 |
| `extensions/cl_khr_external_semaphore_dx_fence` |  |  |  |  |  |  |
| `extensions/cl_khr_kernel_clock` |  |  |  |  |  |  |
| `extensions/cl_khr_semaphore` |  |  |  |  |  |  |
| `generic_address_space` |  |  |  |  |  |  |
| `geometrics` | 8 | 8 | 8 | 8 | 8 | 8 |
| `half` | 13 | 13 | 13 | 13 | 13 | 13 |
| `images/clCopyImage` | 504 | 504 | 504 | 504 | 504 | 504 |
| `images/clFillImage` | 216 | 216 | 216 | 216 | 216 | 216 |
| `images/clGetInfo` | 72 | 72 | 72 | 72 | 72 | 72 |
| `images/clReadWriteImage` | 216 | 216 | 216 | 216 | 216 | 216 |
| `images/kernel_image_methods` | 72 | 72 | 72 | 72 | 72 | 72 |
| `images/kernel_read_write` | 180 | 180 | 180 | 180 | 180 | 180 |
| `images/samplerlessReads` | 216 | 216 | 216 | 216 | 216 | 216 |
| `integer_ops` | 67 | 67 | 67 | 67 | 67 | 67 |
| `math_brute_force` | 106 | 106 | 106 | 106 | 106 | 105, 1 failed |
| `mem_host_flags` | 9 | 9 | 9 | 9 | 9 | 9 |
| `multiple_device_context` | 7 | 7 | 7 | 7 | 7 | 7 |
| `non_uniform_work_group` | 12 | 12 | 12 | 12 | 12 | 12 |
| `pipes` |  |  |  |  |  |  |
| `printf` | 20 | 20 | 19, 1 failed | 19, 1 failed | 19, 1 failed | 19, 1 failed |
| `profiling` | 33 | 33 | 33 | 33 | 33 | 33 |
| `relationals` | 17 | 17 | 17 | 17 | 17 | 17 |
| `select` | 22 | 22 | 22 | 22 | 22 | 22 |
| `spirv_new` | 240 | 240 | 240 | 240 | 240 | 240 |
| `subgroups` | 12 | 12 | 12 | 12 | 12 | 12 |
| `SVM` | 17 | 17 | 17 |  | 17 |  |
| `thread_dimensions` | 6 | 6 | 6 | 6 | 6 | 6 |
| `vectors` | 9 | 9 | 9 | 9 | 9 | 9 |
| `workgroups` |  |  |  |  |  |  |
