# Security policy

Fixes go into the latest release only.

## Reporting a vulnerability

On this repository's **Security** tab, choose **Report a vulnerability**. Please do not open a public issue, pull request or discussion for it.

Include the MetalCL version and how it was installed, the macOS version and Mac model, the kernel or program that triggers it, and what an attacker could achieve. You will get a reply within 7 days.

## Scope

MetalCL runs inside the program that uses it. Its input is kernels (OpenCL C, SPIR-V, program binaries), buffers, images and the arguments of OpenCL calls. In scope:

- memory-safety bugs in the process that SPIR-V, a program binary or a kernel can trigger while it is being compiled or loaded
- input that affects programs other than the one that sent it
- problems in the Wine module or the release packages

Not in scope: a kernel reading or writing outside its buffers. OpenCL does not bound accesses, so a program must not run kernels that it does not trust. Metal keeps the GPU memory of different processes apart.

LLVM and Clang are not hardened against hostile source code. Treat a kernel as you would any other code that you run.
