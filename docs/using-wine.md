# MetalCL for Windows programs

OpenCL 3.1 on Metal, for Windows programs in Wine or CrossOver. It needs a Mac with Apple silicon, macOS 15 or later and Wine 11 or later.

Take the package for your kind of Wine:

| Package | For |
| --- | --- |
| `wine-x86_64` | Wine that runs under Rosetta: WineHQ's builds, and CrossOver up to 26 |
| `wine-arm64` | Wine built for Apple silicon, such as MetalSharp's |

Both run 64-bit and 32-bit programs.

## Install

In a Wine prefix, which is created if it does not exist:

```sh
./install-wine.sh "/Applications/Wine Stable.app" ~/.wine
```

In a CrossOver bottle:

```sh
./install-wine.sh --bottle "My Bottle"
```

Run it again to update. To go back to Wine's own OpenCL, put `--remove` first:

```sh
./install-wine.sh --remove "/Applications/Wine Stable.app" ~/.wine
```

The script's first lines say what it changes.

## If a program finds no OpenCL device

- Set `METALCL_LOG=1` and start the program from a terminal. Errors are printed with their reason.
- A program that brings its own `OpenCL.dll` still finds MetalCL, through the registry, if that file is the Khronos loader.

## Sharing with graphics

| With | Extensions | Needs |
| --- | --- | --- |
| Direct3D 10 and 11 | `cl_khr_d3d10_sharing`, `cl_khr_d3d11_sharing` | Nothing more: any Direct3D that works in your Wine, such as DXVK |
| OpenGL | `cl_khr_gl_sharing` | WineMetalGL as Wine's OpenGL, in a version that can share |
| Vulkan | `cl_khr_external_memory_win32`, `cl_khr_external_semaphore_win32` | MetalVulkan with `VK_KHR_external_memory_fd`, and Wine 12.0 or later with a Mac driver that passes the extensions on |

## Limits

Kernels see none of the macros of Apple's compiler, such as `__APPLE__`: they would not match what the program was compiled with. `__METALCL__` is defined.

32-bit programs can use up to 2 GB, with 512 MB in one buffer, because the program must be able to address it. They have no shared virtual memory.

## Known problems outside MetalCL

- In Wine Devel 11.23, 32-bit programs that use Wine's own Direct3D 11 crash or hang about half the time, with or without OpenCL, and Direct3D 10 finds no device.
- In MetalSharp's arm64 Wine (seen in MetalSharp 1.14.0), a 32-bit program occasionally does not end after its last window closes or `main` returns. It happens without OpenCL too: FEX's 32-bit layer waits for a lock that a thread held when Windows ended it. Programs with 64 bits and x86_64 Wine are not affected.
