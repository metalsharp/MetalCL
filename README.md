<h1 align="center">MetalCL</h1>

<p align="center">
  <a href="https://github.com/metalsharp/MetalCL/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/metalsharp/MetalCL?style=for-the-badge&display_name=release&label=Release&color=8A2BE2&logo=github&logoColor=white"></a>
  <a href="https://github.com/metalsharp/MetalCL/releases"><img alt="Downloads" src="https://img.shields.io/github/downloads/metalsharp/MetalCL/total?style=for-the-badge&label=Downloads&color=2EA44F&logo=apple&logoColor=white"></a>
  <a href="https://github.com/metalsharp/MetalCL/blob/main/LICENSE"><img alt="License: LGPL-3.0-or-later" src="https://img.shields.io/badge/License-LGPL--3.0--or--later-blue?style=for-the-badge&logo=gnu&logoColor=white"></a>
  <a href="https://discord.gg/H3YrTQ9ZJU"><img alt="Discord" src="https://img.shields.io/badge/Discord-Join%20Chat-5865F2?style=for-the-badge&logo=discord&logoColor=white"></a>
</p>

___

### What It Is

MetalCL replaces Apple's OpenCL framework, which stopped at OpenCL 1.2, with **OpenCL 3.1 on Metal**. It works for native Mac programs and for Windows programs under Wine, on Macs with Apple silicon and macOS 15 or later. Nothing else is needed: no Xcode, and no changes to the programs.

### Quick Start

| You have | Do this |
| --- | --- |
| Homebrew | `brew install metalsharp/tap/metalcl`, then `metalcl-run PROGRAM` |
| A Mac program | Download `macos` from the [latest release](https://github.com/metalsharp/MetalCL/releases/latest) and follow [the guide for Mac programs](docs/using-native.md) |
| Wine or CrossOver | Download `wine-x86_64` or `wine-arm64` from the [latest release](https://github.com/metalsharp/MetalCL/releases/latest) and follow [the guide for Wine](docs/using-wine.md) |

---

| Where | Programs | Package |
| --- | --- | --- |
| macOS | Native arm64 and x86_64 programs, linked to MetalCL or run with `metalcl-run` | `metalcl-<version>-macos` |
| x86_64 Wine and CrossOver | 64-bit and 32-bit Windows programs | `metalcl-<version>-wine-x86_64` |
| arm64 Wine, such as MetalSharp's | 64-bit and 32-bit Windows programs, through FEX | `metalcl-<version>-wine-arm64` |

| Feature | In MetalCL |
| --- | --- |
| OpenCL 3.1 | Everything it requires |
| OpenCL C 2.0 and 3.0 features | Generic address space, program-scope variables, work-group collectives, pipes and enqueuing kernels from kernels |
| Images | 1D, 2D, 3D and arrays, also read-write, with samplers and mipmaps |
| Half precision | `cl_khr_fp16` |
| Command buffers | `cl_khr_command_buffer`: commands recorded once and enqueued together, for about half the CPU time with many kernels |
| Sub-groups | The OpenCL 3.1 functions, with ballots, shuffles, rotation and clustered reductions |
| Integer dot products | `cl_khr_integer_dot_product` |
| SPIR-V | Programs as SPIR-V 1.0 to 1.6, as well as OpenCL C |
| Shared virtual memory | Coarse- and fine-grained buffers, in 64-bit programs |
| Double precision | `cl_khr_fp64`, computed in software, so slower than `float` |
| 64-bit atomics | `cl_khr_int64_base_atomics` and `cl_khr_int64_extended_atomics`, done under locks, so slower than 32-bit ones |
| Cooperative matrices | `cl_khr_cooperative_matrix`, for SPIR-V programs: 8x8, 16x16 and 32x32 matrices of `float`, `half` and 8-bit integers, on Metal's matrix instructions |
| Small number formats | bfloat16 and both 8-bit floating-point formats (E4M3 and E5M2) in SPIR-V programs, and `cl_intel_bfloat16_conversions` for OpenCL C |
| OpenGL sharing | `cl_khr_gl_sharing` with [WineMetalGL](https://github.com/metalsharp/WineMetalGL), when the program uses a version of it that can share: buffers, textures and renderbuffers, without copies |
| Vulkan sharing | `cl_khr_external_memory` and `cl_khr_external_semaphore`, with a version of [MetalVulkan](https://github.com/metalsharp/MetalVulkan) that can share: file descriptors in Mac programs, handles in Windows programs |
| Direct3D sharing | `cl_khr_d3d10_sharing` and `cl_khr_d3d11_sharing` in Windows programs, with any Direct3D that Wine uses: the contents are copied |
| Semaphores | `cl_khr_semaphore` |

The compiler is stock Clang and LLVM: OpenCL C goes to LLVM IR, which MetalCL lowers to Apple's AIR and links into a Metal library, in a separate `libMetalCLCompiler.dylib`. The runtime, `libMetalCL.dylib`, carries out OpenCL on Metal directly and does not use Apple's OpenCL. Under Wine, `metalcl.dll` and `metalcl.so` pass each call to the same library, with an `opencl.dll` in the prefix that forwards to it. Wine itself is not patched ([Build it yourself](docs/building.md)).

## Conformance totals | ([Results](docs/conformance.md))

<table>
<tr>
<td valign="top">
<table>
<tr><th align="left">macOS</th><th align="right">Passed</th><th align="right">Failed</th><th align="right">Pass rate</th></tr>
<tr><td>OpenCL C</td><td align="right">2,651</td><td align="right">0</td><td align="right">100%</td></tr>
<tr><td>SPIR-V</td><td align="right">2,580</td><td align="right">0</td><td align="right">100%</td></tr>
</table>
</td>
<td valign="top">
<table>
<tr><th align="left">Wine</th><th align="right">Passed</th><th align="right">Failed</th><th align="right">Pass rate</th></tr>
<tr><td>x86_64, 64-bit</td><td align="right">2,649</td><td align="right">1</td><td align="right">99.96%</td></tr>
<tr><td>x86_64, 32-bit</td><td align="right">2,630</td><td align="right">1</td><td align="right">99.96%</td></tr>
<tr><td>arm64, 64-bit</td><td align="right">2,649</td><td align="right">1</td><td align="right">99.96%</td></tr>
<tr><td>arm64, 32-bit</td><td align="right">2,628</td><td align="right">3</td><td align="right">99.89%</td></tr>
</table>
</td>
</tr>
</table>

MetalCL 1.0, with all of the Khronos OpenCL conformance tests that apply and every suite in full. For 1.1.0, the suites that test what it adds, and those its changes could affect, were run again on macOS: 3,049 tests passed from OpenCL C and 454 from SPIR-V, and none failed. For 1.3.0 that was done on macOS and in Wine: none failed on macOS, and in Wine one `printf` test and six Vulkan tests did. The failures in Wine come from Wine itself and from FEX, not from MetalCL: [the results](docs/conformance.md) give the reason for each, and for every test that was skipped. MetalCL has not been submitted to Khronos and is not certified as conformant.

## Speed against Apple's OpenCL | ([Performance](docs/performance.md))

| Test | Apple | MetalCL | MetalCL's speed |
| --- | ---: | ---: | ---: |
| Build a program of 22 kernels | 49.7 ms | 23.8 ms | 2.09x |
| Enqueue many small kernels, each | 1.17 µs | 0.685 µs | 1.70x |
| Multiply-add, `float4` | 2,621 Gop/s | 5,196 Gop/s | 1.98x |
| `sin cos exp sqrt log pow`, fast maths | 111 Gcall/s | 326 Gcall/s | 2.95x |
| Write a large buffer | 50.5 GB/s | 67.1 GB/s | 1.33x |
| N-body | 90.1 Ginter/s | 114 Ginter/s | 1.27x |
| Matrix multiplication | 507 Gflop/s | 506 Gflop/s | 1.00x |
| LuxMark 3.1, Hotel | 4,248 | 4,451 | 1.05x |

On an Apple M6 with a 12-core GPU. Above 1 is faster than Apple. Tested with LuxMark, darktable, hashcat, clpeak and clinfo, natively and in Wine.

## Docs

- [Mac programs](docs/using-native.md): installing, `metalcl-run`, linking, the Khronos ICD loader, settings, and how MetalCL differs from Apple's OpenCL.
- [iOS apps](docs/ios.md): the iOS core, how to build it and what differs. Built, not yet run on a device.
- [Wine and CrossOver](docs/using-wine.md): installing into a prefix or bottle, and the limits of 32-bit programs.
- [Conformance results](docs/conformance.md): every run, with the reason for each failing and skipped test.
- [Unsupported](docs/unsupported.md): the optional parts of OpenCL 3.1 that MetalCL does not have, and why.
- [Performance](docs/performance.md): every measurement against Apple's OpenCL, and the programs tested.
- [Test suite](docs/testing.md): the conformance tests and MetalCL's own, and how to run them.
- [Build it yourself](docs/building.md): building from source, and how the source is arranged.

Also: the [design decisions](docs/decisions/), including the faults in Metal that MetalCL works around, and the [roadmap](ROADMAP.md).

Problems go in the [issues](https://github.com/metalsharp/MetalCL/issues): say which program, and include what it prints with `METALCL_LOG=1`. Contributing: [CONTRIBUTING.md](CONTRIBUTING.md). Security reports: [SECURITY.md](SECURITY.md). Code of conduct: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## License

Copyright (c) 2026 MetalSharp. MetalCL is licensed under the GNU Lesser General Public License, version 3 or (at your option) any later version (`LGPL-3.0-or-later`): [`LICENSE`](LICENSE), which adds to the GNU General Public License version 3 in [`LICENSES/GPL-3.0.txt`](LICENSES/GPL-3.0.txt). The parts that follow PoCL's Metal driver keep its MIT license ([`LICENSES/PoCL.txt`](LICENSES/PoCL.txt)).
