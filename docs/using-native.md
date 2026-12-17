# MetalCL for Mac programs

OpenCL 3.1 on Metal, for arm64 and x86_64 programs. It needs a Mac with Apple silicon and macOS 15 or later.

| Directory | Contents |
| --- | --- |
| `lib` | `libMetalCL.dylib`, the library, and the compiler that it loads from the same directory |
| `Frameworks` | `OpenCL.framework`, which stands in for Apple's |
| `include` | The Khronos headers |
| `bin/metalcl-run` | Runs a program with MetalCL in place of Apple's OpenCL |

Keep the directories together. They can be anywhere.

## Run a program with MetalCL

```sh
bin/metalcl-run clinfo
```

This works for programs you built yourself or installed with Homebrew. Most apps that you download have the hardened runtime, for which macOS ignores this setting. Change a copy of such an app instead:

```sh
bin/metalcl-run --relink ~/Applications/Example.app
```

That replaces the developer's signature with one for this Mac only. Do not move MetalCL afterwards, because the app then has its path.

### Houdini

Houdini allows outside libraries, so `metalcl-run` works without changing it. Houdini 22.0.508 asks for a property that does not exist when it sees `cl_khr_device_uuid`, and then finds no device, so hide that extension:

```sh
METALCL_HIDE_EXTENSIONS=cl_khr_device_uuid bin/metalcl-run "/Applications/Houdini/Houdini22.0.508/Houdini FX 22.0.508.app/Contents/MacOS/houdinifx"
```

## Link a program to MetalCL

```sh
clang program.c -Iinclude -Llib -lMetalCL -Wl,-rpath,$PWD/lib
```

## Use it through the Khronos ICD loader

`libMetalCL.dylib` is also an ICD. Put its full path in a file in the loader's directory, or name it for one run:

```sh
OCL_ICD_FILENAMES=$PWD/lib/libMetalCL.dylib clinfo
```

## Differences from Apple's OpenCL

- Sharing with Apple's OpenGL and with IOSurface is not supported, nor are the `gcl_*` functions. Sharing with WineMetalGL's library is: give its `wmgl_context` as `CL_GL_CONTEXT_KHR`.
- The only device is the GPU. Apple's OpenCL has the CPU too, in x86_64 programs.
- Kernels see the macros Apple's compiler defines, `__APPLE__`, `__MACH__`, `__APPLE_CC__` and `__GNUC__`, except `__AIR64__`, and `__METALCL__` as well.

## Settings

| Variable | Effect |
| --- | --- |
| `METALCL_LOG=1` | Prints errors, with the reason, to standard error |
| `METALCL_CACHE=0` | Does not keep compiled kernels |
| `METALCL_CACHE_DIR=DIR` | Keeps them here instead of in `~/Library/Caches/MetalCL` |
| `METALCL_HIDE_EXTENSIONS=A,B` | Leaves these extensions out of the lists that the program reads, for one that uses them wrongly |
