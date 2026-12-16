# 1. Our own runtime and compiler, not a fork of PoCL

[Issue 76](https://github.com/metalsharp/MetalVulkan/issues/76) suggested forking PoCL with its draft Metal driver, [PR 2440](https://github.com/pocl/pocl/pull/2440). We built that driver and ran the conformance tests on it before deciding.

| On an Apple M6, macOS 27.3, CTS `8528a49` | Pass | Skip | Fail | Not reached |
| --- | --- | --- | --- | --- |
| PoCL PR 2440, at the suites we ran | 247 | 45 | 20 | 103 |

"Not reached" counts subtests after a crash or a timeout. The driver has no images, samplers, SPIR-V input or sub-groups. OpenCL 3.1 requires the last two.

**Decision.** MetalCL has its own runtime and its own lowering to AIR. PoCL's driver showed that the route works and which AIR intrinsics exist. Our kernel library is LLVM's libclc.

**Why.** The missing parts reach into the design: images need a binding model, 32-bit Windows programs need control over where objects live, and performance needs batched command buffers.
