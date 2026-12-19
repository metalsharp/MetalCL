# MetalCL roadmap

MetalCL will be an OpenCL implementation that runs directly on Metal. It replaces Apple's deprecated OpenCL 1.2 the way WineMetalGL replaces Apple's OpenGL. It serves three kinds of program:

- native macOS programs
- Windows programs in an x86_64 Wine
- Windows programs in an arm64 / ARM64EC Wine

**Target for the first release, 1.0.0:** every feature OpenCL 3.1 requires, plus images, working in all three, in **10 working days**. Optional features follow in 1.1 to 1.3.

Written 2026-12-15. Statements marked *(probed)* were tested that day on an Apple M6 with macOS 27.3. Sources are at the end.

## Where it stands (2026-12-16)

**[1.0.0 is released](https://github.com/metalsharp/MetalCL/releases/tag/v1.0.0)**: all ten days are done. [1.0.1](https://github.com/metalsharp/MetalCL/releases/tag/v1.0.1) fixes native hashcat with small wordlists, and [1.0.3](https://github.com/metalsharp/MetalCL/releases/tag/v1.0.3) is the same code signed with a Developer ID and notarized, so a browser download opens without a warning (1.0.2 was notarized too, but Gatekeeper refused two of its Mac libraries). **[1.1.0](https://github.com/metalsharp/MetalCL/releases/tag/v1.1.0)** adds double precision and the optional features of OpenCL C 2.0 and 3.0, listed under [After 1.0.0](#after-100). **[1.3.0](https://github.com/metalsharp/MetalCL/releases/tag/v1.3.0)** adds what was planned for 1.2 and 1.3, which completes this roadmap. **[1.3.1](https://github.com/metalsharp/MetalCL/releases/tag/v1.3.1)** runs Houdini and makes waits shorter. [1.4.0](https://github.com/metalsharp/MetalCL/releases/tag/v1.4.0) builds for iOS from source. Homebrew carries 1.3.1, the MetalSharp-Wine pull request 1.1.0. Vulkan sharing also waits for releases of MetalVulkan and MetalSharp-Wine, and OpenGL sharing for one of WineMetalGL.

- **Everything in [What 1.0.0 must contain](#what-100-must-contain) is in**, including coarse-grained SVM for 64-bit programs. Read-write images, planned for 1.2, are in 1.0.0 too.
- **Conformance:** every test that applies passes on macOS, from OpenCL C (2,651) and from SPIR-V (2,580). In Wine the only failures come from Wine's C library and, in arm64 Wine's 32-bit mode, from FEX's reduced-precision x87. [Results](docs/conformance.md).
- **Speed:** as fast as Apple's OpenCL or faster in nearly every measurement; LuxMark scores 2 to 5% higher. [Measurements](docs/performance.md).
- **Programs:** clinfo, clpeak, LuxMark, darktable and hashcat natively; LuxMark and hashcat for Windows in both Wines. Native hashcat hung with small wordlists until 1.0.1 ([#1](https://github.com/metalsharp/MetalCL/issues/1)): kernels did not see `__APPLE__`, which hashcat pads a structure under.
- **Packages:** the release's three packages were downloaded and tested: natively, linked and through `metalcl-run`, and in a new Wine prefix. 1.0.0 and 1.0.1 are signed ad hoc. From 1.0.3 every Mach-O file is signed with a Developer ID, with the hardened runtime, and notarized, and the release checks that Gatekeeper accepts each as notarized before it publishes. The Wine packages' libraries are signed under their own names: as the same code as an architecture of the Mac package's universal libraries, they made Apple issue a ticket per architecture, which Gatekeeper does not accept for a universal file. When GitHub's macOS runners are busy, a manual run of the release can build on a self-hosted Mac (`runner: metalcl-release`).
- **Homebrew:** `brew install metalsharp/tap/metalcl`, installed and tested from the release.
- **MetalSharp-Wine:** [metalsharp/MetalSharp-Wine#310](https://github.com/metalsharp/MetalSharp-Wine/pull/310) carries MetalCL in both builds, with `metalcl-prefix.sh` to make it a prefix's OpenCL. Tested in MetalSharp 1.14.0's Wine.

Found on the way, outside MetalCL: in MetalSharp's arm64 Wine, 32-bit programs sometimes do not exit (FEX's `BTCpuProcessTerm` is empty), and with `FEX_X87REDUCEDPRECISION=0` FEX's x87 remainder gives wrong `fmod` results.

## Decisions

| Question | Decision | Why |
|---|---|---|
| Which version? | OpenCL 3.1 (current spec: 3.1.2) | It is the latest. Many 2.x features are optional in it, so the required set is achievable. |
| Fork PoCL, or write our own? | Our own runtime, with PoCL's Metal compiler code as the starting point | See [Why not fork PoCL](#why-not-fork-pocl). |
| How do kernels reach the GPU? | Clang/LLVM 23 → LLVM IR → Apple's AIR → `newLibraryWithData` | OpenCL C allows `goto` and 16-wide vectors, which Metal's shading language does not. Needs no Xcode on the user's Mac. |
| Which LLVM? | 23 or later, statically linked, symbols hidden | 23 accepts `-cl-std=CL3.1`; 22 and 21 reject it *(probed)*. Hidden symbols avoid clashes with a program's own LLVM. |
| Wine's own `opencl.dll`? | Replace it with ours | It stops at OpenCL 1.2 and has no 32-bit support. See [Wine](#wine). |
| Minimum system | macOS 15, Apple silicon | Same as WineMetalGL. |
| License | LGPL-3.0-or-later | Same as WineMetalGL. PoCL (MIT) and LLVM (Apache 2.0 with exception) code can be included with their notices. |

### Why not fork PoCL

Issue 76 suggests forking PoCL with [PR 2440](https://github.com/pocl/pocl/pull/2440). That PR proves the AIR route works, and it is the best available head start. Its state matters, though:

- It is an open draft. Its author says it was AI-generated and not checked thoroughly.
- Its own documentation lists these as missing: images, samplers, SPIR-V input, sub-groups, SVM and non-uniform work-groups. **OpenCL 3.1 requires SPIR-V and sub-groups.**
- It allows at most 28 kernel arguments, and waits for the GPU after each command buffer it commits.

The PR's compiler half is the hard part, so we take it: the AIR generator, the Metal kernel library and the math code. The runtime half is where Wine, 32-bit memory, batching and SVM shape the design, so we write that ourselves.

**This is checked on Day 1.** We build the PR and run the conformance tests on it. If it does much better than its documentation suggests, we reconsider forking.

### Other routes considered

- **clvk + clspv:** goes through Vulkan and then Metal, using SPIR-V's graphics form. Two translations.
- **Rusticl (Mesa):** reported as the first conformant OpenCL 3.1 implementation, on M1/M2 under Asahi Linux. On macOS it would need Zink and a Vulkan-on-Metal driver. Useful as a reference for behavior on the same GPUs.

## What we learned from testing

1. **Shared virtual memory is possible.** Metal gives a buffer different CPU and GPU addresses, which normally rules out SVM. Mapping the buffer's memory a second time, at its GPU address, worked for 16 of 16 buffers, and a linked list written by the CPU was read and modified by the GPU correctly. This worked in arm64 and in Rosetta processes *(probed)*.
2. **32-bit programs can share memory with the GPU under Rosetta.** Metal accepted memory below 4 GB without a copy in an x86_64 process. A plain arm64 process could not map memory there *(probed)*, so arm64 Wine needs the approach WineMetalGL already uses.
3. **`__local` arguments have a clean solution.** The PR reserves all remaining threadgroup memory because the needed metadata is undocumented. Apple's own compiler prints it: an `air.buffer` entry with address space 3 *(probed)*.
4. **Replacing Apple's framework works only for some programs** *(probed)*:

   | Native program | `DYLD_FRAMEWORK_PATH` | Edit its library path and re-sign |
   |---|---|---|
   | Ordinary | works | works |
   | Hardened runtime (most signed apps) | ignored | untested; needs re-signing |

5. **Apple's driver still works on macOS 27.3** and reports OpenCL 1.2, without double precision or sub-groups *(probed)*. It is our performance baseline.

Not yet proven: AIR produced by our own toolchain loading on macOS 27.3. That is the first gate on Day 1.

## What 1.0.0 must contain

**Required by OpenCL 3.1**

- All 115 core API functions. Those belonging to unsupported optional features return the errors the spec defines.
- OpenCL C 1.0, 1.1, 1.2, 3.0 and 3.1
- SPIR-V 1.0 to 1.4 input, and the query for supported SPIR-V features
- Sub-groups, with shuffle, relative shuffle, rotate and extended types
- Integer dot product, extended bit operations, suggested work-group size, device UUID

**Also in 1.0.0, because programs expect it**

- Images and samplers, including all required formats
- Half precision, `printf`, non-uniform work-groups, profiling, out-of-order queues
- Separate compile and link, program binaries, and an on-disk kernel cache
- Coarse-grained SVM, if it passes its tests. It is optional, so it does not hold up the release.

**Not in 1.0.0:** double precision, OpenGL sharing, generic address space, pipes, device-side enqueue and cooperative matrices. See [After 1.0.0](#after-100).

## Architecture

```text
 Windows program          Windows program            Native program
 x86_64 / i386            ARM64EC / ARM64 / i386     arm64 / x86_64
       |                        |                          |
 opencl.dll + metalcl.dll (PE: callbacks, ICD)     framework, libOpenCL.dylib
       |                        |                  or ICD loader + metalcl.icd
 metalcl.so (Unix side, 64- and 32-bit tables)             |
       +------------------------+--------------------------+
                                |
                        libmetalcl.dylib
        API and validation | queues, events | memory, images
        compiler: OpenCL C or SPIR-V -> LLVM IR -> AIR -> metallib
        kernel library | kernel cache
                                |
                              Metal
```

```text
src/core/api        entry points and validation, generated from cl.xml where possible
src/core/runtime    contexts, queues, events, memory, images, SVM
src/core/compiler   Clang front end, SPIR-V reader, AIR generator, cache
src/core/kernellib  built-in functions (from PoCL, libclc, SLEEF, CORE-MATH)
src/native          framework, dylib and ICD packaging
src/wine/{pe,unix}  Wine module
tools/gen           generators
tests/{host,gpu,wine,cts,apps}
```

### Design rules to settle on Day 1

They are expensive to change later.

- **Every handle starts with a dispatch table pointer.** ICD loaders need it. In Wine the table must hold Windows-callable functions, so the PE side wraps each handle in its own small object.
- **Batch commands.** Many dispatches share one command buffer, committed on flush, on wait, or at a size limit. Never wait after each dispatch.
- **Pack plain arguments into one buffer.** This removes the 28-argument limit.
- **Compile on our own threads with large stacks.** Wine threads may have small ones.
- **Math is precise by default.** Fast math only when the program passes the matching build option.
- **Report only what passes.** A feature is advertised once its conformance tests pass.

### Wine

The OpenCL module in MetalSharp-Wine (12.0-rc1, identical in both source trees) has these gaps:

| Gap today | What MetalCL does |
|---|---|
| Nothing newer than OpenCL 1.2 | Exports all 115 core functions |
| Build and context callbacks are dropped, so a program that waits for one hangs | Delivers them |
| Event callbacks, `clCompileProgram` and `clLinkProgram` always fail | Implements them |
| No 32-bit (WoW64) call table, though 37 other Wine modules have one | Adds one, with conversion of pointers, sizes, handles and property lists |
| OpenGL sharing and extension lookup are stubs | Extension lookup in 1.0.0, sharing in 1.1 |

Callbacks need care: Metal finishes work on its own threads, which cannot run Windows code. A Windows-side thread waits inside the Unix library for finished events and calls the program's function.

Wine itself is not patched. As with WineMetalGL, the module installs into an existing Wine or a CrossOver bottle with an `opencl=native` override, plus a registry entry for programs that bring their own ICD loader.

## The ten days

This assumes coding is done in agent sessions with you making decisions and merging. Writing the code is a matter of hours; the days go to LLVM builds, conformance runs, debugging and testing real programs. The pace has precedent: WineMetalGL went from 2.0.0 (October 10) to 3.0.0 (October 12), covering OpenGL 4.4 to 4.6. The compiler here is larger, so I allow more time.

Each day ends with a gate. If a gate fails, the following days move; we do not skip it.

### Day 1: Foundation and the risky questions

- Create the repo: CMake, license, CI, contributing and security files, modeled on WineMetalGL
- Start static LLVM/Clang 23 builds for arm64 and x86_64 in the background. Homebrew's is arm64 only.
- Build PoCL PR 2440 and the conformance tests (CTS); record its pass rate
- Build the pipeline by hand for one kernel: OpenCL C → AIR → metallib → result
- Write decision records: PoCL, AIR, handles, memory

**Gate:** our own AIR runs on macOS 27.3, and on macOS 15 and 26 if machines are available. If it does not load, switch to SPIR-V → Metal shading language and re-plan Days 3 to 5.

### Day 2: One kernel everywhere

- Platform, device, context, queue, buffer, program, kernel and event objects
- Generators for entry points, dispatch table and Wine thunks
- Minimal Wine modules for both Wines, and the native dylib and ICD

**Gate:** the same vector-add program gives the right answer in all seven configurations: native arm64, native x86_64, 64- and 32-bit under x86_64 Wine, and ARM64, ARM64EC and 32-bit under arm64 Wine. This exposes Wine problems early.

### Day 3: The compiler

- All address spaces, vectors, structs, `__local` arguments, barriers that respect their flags, atomics, async copies, `printf`
- Compile, link, libraries, binaries, build logs, kernel argument info
- Kernel cache keyed by source, options, GPU, OS and MetalCL version

**Gate:** CTS `basic`, `api`, `compiler`, `atomics`, `printf` and `vectors` have a recorded baseline, with every failure explained.

### Day 4: Math, and the full runtime

Two parallel tracks:

- **Math:** accuracy of every built-in, conversions, half precision, relationals. Use Apple's native functions where they meet OpenCL's limits, library code where they do not.
- **Runtime:** out-of-order queues, wait lists, user events, mapping, rectangular copies, fills, sub-buffers, profiling

**Gate:** CTS `events`, `buffers`, `profiling`, `allocations` and `multiples` pass. The full brute-force math and conversion runs start overnight.

### Day 5: Images, and OpenCL 3.1

Two parallel tracks:

- **Images:** 1D, 2D, 3D, arrays, buffers; samplers; copies, fills, mapping; every required format
- **3.1:** SPIR-V through the LLVM translator, sub-groups, dot product, bit operations, UUID, suggested work-group size

**Gate:** CTS `images`, `spirv_new`, `subgroups` and `integer_ops` pass or have each failure explained. Math failures from the overnight run are sorted.

### Day 6: Wine, completely

- Callbacks, 32-bit conversions, memory below 4 GB, host pointers that are not aligned to 16 KB pages
- Windows ICD support, extension lookup, installers for Wine and CrossOver

**Gate:** Windows builds of the CTS run in both Wines, 64- and 32-bit, with no failure that native does not have.

### Day 7: Performance

- Tune batching, buffer reuse, argument binding and kernel compile time
- Measure against Apple's OpenCL on the same Mac: clpeak, dispatch latency, build time, transfers
- SVM, if the earlier gates are green

**Gate:** no clpeak result more than 5% slower than Apple's, or a written explanation.

### Day 8: Real programs

- **Native:** clinfo, clpeak, hashcat, LuxMark, darktable
- **Windows:** clinfo, Geekbench, LuxMark, hashcat, and any MetalSharp user's program that needs OpenCL
- Fix what breaks; add a test for each fix

**Gate:** each program is recorded as working, or has an open issue with a cause.

### Day 9: Full conformance run

- Complete CTS natively, from source and from SPIR-V, plus the Wine runs
- Fix regressions; generate `conformance.md` and `unsupported.md` from the results

**Gate:** zero unexplained failures and no crashes or hangs.

### Day 10: Release 1.0.0

- Signed and notarized packages: `x86_64`, `arm64`, native (framework, dylib, ICD) and checksums
- Homebrew formula in `metalsharp/homebrew-tap`; MetalSharp-Wine pins
- Test installing on a clean Mac and a clean prefix

**Gate:** every item in [What 1.0.0 must contain](#what-100-must-contain) is done, or the release is labeled a preview and says what is missing.

## After 1.0.0

| Release | Contents | Main difficulty |
|---|---|---|
| **1.1** (released) | Double precision, generic address space, program-scope variables, work-group collectives, pipes, enqueuing kernels from kernels, mipmaps, fine-grained SVM buffers | Apple GPUs have no doubles, so they are computed in software, which is slow. AIR has no generic pointers: the compiler resolves them, or tags them where it cannot. Metal cannot start work from the GPU, so the host starts the kernels a kernel enqueues. |
| **1.2** (released in 1.3.0) | Command buffers, 64-bit atomics, OpenGL sharing with WineMetalGL. The extended sub-group functions are in since 1.0. | |
| **1.3** (released) | Cooperative matrices, small AI number formats (bfloat16 and float8), Vulkan and Direct3D sharing | Some of these specifications are still changing. |

## What "fully working" can mean

Two limits are worth knowing before promising anything publicly.

- **Some features depend on hardware Apple does not provide.** Doubles can only be emulated, as 1.1 does, and so can 64-bit atomics, as 1.2 does. Both are optional in OpenCL 3.1, so leaving them out does not make an implementation incomplete.
- **"Conformant" is a controlled word.** Khronos allows it only for adopters that pass its review. The published OpenCL 3.0 fee is $30,000 for non-members and $25,000 for members. No 3.1 fee or open-source waiver was listed. Until then we say "passes N of M CTS tests", and link the results.

## Risks

| Risk | Likelihood | Response |
|---|---|---|
| A macOS update changes undocumented AIR | Medium | Match the AIR version to the system, test every macOS beta, keep the generator isolated. Metal.jl depends on the same format, so breakage will be noticed early. |
| Apple's compiler is slow on large kernels (the PR reports minutes for one test) | High | Stop inlining everything; cache aggressively; compile in the background when a callback is given |
| Math accuracy fails in rare cases | High | Start full runs on Day 4, not Day 9 |
| 32-bit memory under arm64 Wine | Medium | Reuse WineMetalGL's approach; tested on Day 2 |
| Package size from LLVM (Homebrew's full library is 162 MB) | High | Build only the needed parts; strip |
| Long kernels are stopped by the system | Unknown | Test on Day 3; split large dispatches if needed |
| Imported PR code has hidden errors | Medium | Treat it as unreviewed; CTS coverage before relying on it |

## Sources

- [MetalVulkan issue 76](https://github.com/metalsharp/MetalVulkan/issues/76), the original request
- [PoCL PR 2440](https://github.com/pocl/pocl/pull/2440) and its `metal.rst`, read at commit `cfa3373`
- [OpenCL specification source](https://github.com/KhronosGroup/OpenCL-Docs), read at `419446b`: required features, API functions, extensions
- [OpenCL CTS](https://github.com/KhronosGroup/OpenCL-CTS), read at `8528a49`: test list
- [OpenCL 3.1 announcement](https://www.khronos.org/blog/opencl-3.1-is-here) and [cooperative matrix extensions](https://www.khronos.org/blog/opencl-cooperative-matrix-extensions-are-here)
- [Khronos adopter program](https://www.khronos.org/conformance/adopters/): fees and naming rules
- [OpenCL ICD loader](https://github.com/KhronosGroup/OpenCL-ICD-Loader): how drivers are found on macOS and Windows
- [Metal.jl 1.10](https://juliagpu.org/post/2026-07-01-metal-1.10/): AIR version targeting
- [Phoronix on Rusticl](https://www.phoronix.com/news/OpenCL-3.1-Conformance-Apple): first conformant OpenCL 3.1
- MetalSharp-Wine `dlls/opencl` and the WineMetalGL repository, read locally
