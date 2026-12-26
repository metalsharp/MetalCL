# Testing MetalCL

## Smoke test

[`tests/gpu/smoke.c`](../tests/gpu/smoke.c) uses each part of the API once. It builds as a native program and, with llvm-mingw, as a Windows one.

```sh
clang -I vendor/opencl-headers tests/gpu/smoke.c -L build/universal -lMetalCL -Wl,-rpath,$PWD/build/universal -o smoke && ./smoke
```

## Khronos conformance tests

The CTS is the main test of MetalCL. Use the commit in [`scripts/versions.sh`](../scripts/versions.sh) with the patches in [`tests/cts/patches`](../tests/cts/patches). They fix problems in the tests on Apple silicon and with MinGW, and let the Vulkan tests run on macOS. They change nothing that is tested.

```sh
tests/cts/run.py --cts BUILD/test_conformance --lib-dir ICD_LOADER_DIR \
    --driver build/arm64/lib/libMetalCL.dylib --out results
```

| Option | Effect |
| --- | --- |
| Names such as `basic images/clCopyImage` | Only these suites |
| `--spirv toolchain/llvm-arm64/bin` | Kernels are compiled to SPIR-V by stock Clang first |
| `--wine WINE` | `--cts` is a Windows build of the tests, and runs in this Wine |
| `--extra=-w` | Fewer values in `math_brute_force`, `conversions` and some image tests |
| `--compare old.json new.json` | What changed between two runs |

The program writes `summary.json` with the result of every subtest, and one log per suite.

### A release, in CI

The [conformance workflow](../.github/workflows/conformance.yml) runs every suite that applies to macOS against a release's own Mac package, natively on arm64 and from OpenCL C. It runs only when started by hand, and needs a self-hosted Mac: GitHub's macOS runners are virtual machines whose GPU MetalCL cannot use, and there it stops at its first check, that MetalCL finds a GPU. The job's summary lists the totals and every failure, and the results are kept as an artifact.

### In Wine

Build the tests with llvm-mingw, for x86_64 or i686, against an import library from [`tests/wine/implib.sh`](../tests/wine/implib.sh). [`tests/wine/setup.sh`](../tests/wine/setup.sh) makes a prefix that uses a module from your build tree, without changing the Wine installation.

### With Vulkan and Direct3D

The runner leaves these out, since they need another driver. Start their programs from the build tree.

- `vulkan` and `extensions/cl_khr_external_semaphore` need a build with `VULKAN_IS_SUPPORTED=ON` and MetalVulkan as the Vulkan driver.
- `d3d10` and `d3d11` are Windows programs, built with `D3D10_IS_SUPPORTED=ON` and `D3D11_IS_SUPPORTED=ON`.

## Our own tests

| Test | What it checks |
| --- | --- |
| [`memory_types.c`](../tests/gpu/memory_types.c) | Private, local and constant variables that are accessed as another type, and `shuffle` |
| [`folding.py`](../tests/gpu/folding.py) and `folding.c` | Built-in functions give the same result for constants, which the compiler evaluates, as for values it cannot see |
| [`atomics64.c`](../tests/gpu/atomics64.c) | 64-bit atomics on one address from lanes that part ways, on doubles, and in local memory. Run it with `METALCL_CALLS=1` too. |
| [`small_floats.c`](../tests/gpu/small_floats.c) | bfloat16 and 8-bit floating point: every conversion in every rounding mode, against a search for the nearest value |
| [`doubles.c`](../tests/gpu/doubles.c) | Double precision, against that of 1.4.0, which the test compiles beside it, and the processor's: the same bits for sums, products, quotients, roots, multiply-adds, conversions and comparisons, with every set of options that changes what is compiled. Run it from the root of the sources, with `METALCL_CALLS=1` too. |
| [`gl_sharing.c`](../tests/gpu/gl_sharing.c) | Buffers, textures, array layers, renderbuffers and buffer textures that OpenGL and kernels use in turns. Takes the path of WineMetalGL's `libwinemetalgl.dylib`. |
| [`vulkan_sharing.c`](../tests/gpu/vulkan_sharing.c) | 3D images, arrays and mipmap levels that Vulkan and OpenCL use in turns, and semaphores and memory between two processes. Takes the path of MetalVulkan's `libMoltenVK.dylib`. |
| [`direct3d_sharing.c`](../tests/gpu/direct3d_sharing.c) | Buffers, subresources of texture arrays and 3D textures that Direct3D 11 and kernels use in turns, and every error the extension specifies. A Windows program. |
| [`binary_update.c`](../tests/gpu/binary_update.c) | Programs from binaries |
| [`predefined.c`](../tests/gpu/predefined.c) | Kernels see the platform macros the program was compiled with, so a structure declared under `__APPLE__` has one layout on both sides. Run it as a Windows program and then natively, with one cache: the two must not share a build. |
| [`cross_queue.c`](../tests/gpu/cross_queue.c) | Queues that wait for each other, when the batch they wait for signals other queues and when it does not |
| [`program_quirks.c`](../tests/gpu/program_quirks.c) | What single programs need: Apple's undocumented `-cl-enable-amd64`, and `METALCL_HIDE_EXTENSIONS` |

`METALCL_CALLS=1 METALCL_CACHE=0` makes any test use function calls in place of inlining, which otherwise only very large kernels do.

## Software doubles

A change to [`softfloat.cl`](../src/core/kernellib/softfloat.cl) must not change one bit of any result. Two tests compare it with [the file as it was in 1.4.0](../tests/host/softfloat_1.4.0.cl), and with a processor's doubles. `tests/gpu/doubles.c`, above, needs a GPU. [`tests/host/softfloat.cc`](../tests/host/softfloat.cc) needs only a C++ compiler, on any system, and goes deeper: every pair of special values, every distance between two exponents, many millions of operands chosen to be hard to round, every `float`, and wrong estimates of the reciprocals that division and square root start from.

```sh
clang++ -std=c++20 -O2 -ffp-contract=off -pthread tests/host/softfloat.cc -o softfloat && ./softfloat
```

[`tests/bench/doubles.py`](../tests/bench/doubles.py) measures what a change to it does for speed. It runs [`doubles.c`](../tests/bench/doubles.c) with two builds of MetalCL in turns, and also checks that both give the same results, in the math functions and in whole kernels. Its first lines say how to make the two builds.

## Metal

`tests/gpu/metal` holds programs that show faults in Metal without MetalCL. [The list of workarounds](decisions/0005-metal-workarounds.md) refers to them.
