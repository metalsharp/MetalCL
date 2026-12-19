# Building MetalCL

You need a Mac with Apple silicon, macOS 15 or later, Xcode's command line tools, CMake, Ninja and Python 3.

## The library

MetalCL links LLVM and Clang 23. Download the ones that we built, or build them yourself. The second takes about an hour and 25 GB.

```sh
scripts/fetch-toolchain.sh toolchain
```

```sh
scripts/build-toolchain.sh toolchain-work    # then use toolchain-work/install below
```

Then build MetalCL for arm64 and x86_64:

```sh
scripts/build.sh toolchain
```

`build/universal` then holds both libraries:

| File | What it is |
| --- | --- |
| `libMetalCL.dylib` | The OpenCL API and the runtime |
| `libMetalCLCompiler.dylib` | The compiler. The first library loads it when a program is built, from the directory that it is in itself. |

For iOS, see [the iOS core](ios.md).

To work on one architecture, use CMake directly: `cmake -G Ninja -B build/arm64 -DMETALCL_LLVM=$PWD/toolchain/llvm-arm64`.

## The Wine module

You also need [llvm-mingw](https://github.com/mstorsjo/llvm-mingw/releases) in `PATH`, and the headers of a Wine 11 source tree or installation.

```sh
scripts/build-wine-module.sh x86_64 WINE build/x86_64/lib build/wine-x86_64
scripts/build-wine-module.sh arm64 WINE build/arm64/lib build/wine-arm64
```

| File | What it is |
| --- | --- |
| `*-windows/opencl.dll` | What Windows programs load. It forwards to `metalcl.dll`. |
| `*-windows/metalcl.dll` | The Windows side, also an ICD for other loaders |
| `*-unix/metalcl.so` | The macOS side, linked to `libMetalCL.dylib` beside it |

`src/wine/*/*.gen.*` and the `.def` files come from `tools/gen/gen_wine.py`, which reads the OpenCL headers.

## Where things are

| Directory | Contents |
| --- | --- |
| `src/core/runtime` | The API, queues, memory, images, programs |
| `src/core/compiler` | Front end, SPIR-V input, lowering to AIR, Metal libraries |
| `src/core/kernellib` | Built-in functions that Metal provides or that libclc lacks |
| `src/wine` | The Wine module |
| `vendor` | Code by others, [listed with our changes](../vendor/README.md) |
| `docs/decisions` | Why things are as they are |

## Debugging

| Variable | Effect |
| --- | --- |
| `METALCL_LOG=1` | Prints errors, with the reason, to standard error |
| `METALCL_DUMP=DIR` | Writes each stage of every compilation to `DIR` |
| `METALCL_CALLS=1` | Calls every function it can instead of inlining, which otherwise only very large kernels do. For tests; use it with `METALCL_CACHE=0`. |
| `METALCL_CACHE_DIR=DIR` | Where compiled kernels are kept, instead of `~/Library/Caches/MetalCL` |

`bin/mclc file.cl [options]` compiles a kernel without running it.
