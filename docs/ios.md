# The iOS core

MetalCL builds for iOS from the same sources: `MetalCL.framework` (the OpenCL API and the runtime) and `MetalCLCompiler.framework` (the compiler), for arm64 devices on iOS 17 or later. An app that carries both has OpenCL 3.1 on the device's GPU, compiled on the device.

**It has been built and linked, and never run on a device.** Treat it as a port to try, not as a tested release. The conformance tests have not been run on iOS.

## Build

You need what [building MetalCL](building.md) needs, with Xcode itself (the iOS SDK) and a toolchain work folder built by `scripts/build-toolchain.sh`.

```sh
scripts/build-toolchain-ios.sh toolchain-work
```

```sh
scripts/build-ios.sh toolchain-work/build/llvm-ios-arm64 toolchain-work/install/llvm-arm64
```

`build/ios/lib` then holds the two frameworks. Set `IPHONEOS_DEPLOYMENT_TARGET` for both scripts to build for another iOS version than 17.0.

## Use

- Add both frameworks to the app with "Embed & Sign". They are not signed by the build.
- Include the OpenCL headers from `vendor/opencl-headers`, and link `MetalCL.framework`.
- `MetalCL.framework` loads the compiler when a program is first built, from `MetalCLCompiler.framework` beside itself in the app's `Frameworks` folder. An app that only loads program binaries it has built before still needs it.

## What differs from the Mac

| Part | On iOS |
| --- | --- |
| Devices | The one GPU of the device. It must have Metal 3 (A14 or later). |
| `CL_DEVICE_MAX_COMPUTE_UNITS` | 8: iOS keeps the GPU's core count to itself |
| The device's UUID (`cl_khr_device_uuid`) | Made from the driver's version alone |
| Shared virtual memory | Uses the same mapping as on the Mac. Whether iOS lets an app map memory at the GPU's address is not known: if it does not, `clSVMAlloc` returns null and says so in the log. |
| OpenGL and Direct3D sharing | Not there: they belong to WineMetalGL and Wine |
| `OpenCL.framework` stand-in, the ICD loader, `metalcl-run` | Not built: they are for Mac programs |
| The compiled-program cache | In the app's own container |
| App size | The compiler adds about 80 MB before the App Store's thinning |

The Simulator cannot run it. MetalCL needs a GPU of Apple's family 7 with Metal 3 (an A14 or later), and the iOS Simulator's GPU reports family 2 and no Metal 3, on any Mac: tried in an iPhone 17 Simulator on iOS 27.3, `clGetDeviceIDs` answers `CL_DEVICE_NOT_FOUND`, as it should. Only a device can run the iOS core.
