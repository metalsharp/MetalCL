# 6. Shared virtual memory

**Decision:** offer coarse-grained buffer SVM (`CL_DEVICE_SVM_COARSE_GRAIN_BUFFER`) to 64-bit
programs. Fine-grained and system SVM are not offered.

**Problem:** SVM needs a pointer to mean the same to the CPU and the GPU. Metal gives a buffer's
memory one address for each, and has no way to choose either.

**How:** `clSVMAlloc` makes an ordinary shared buffer, then maps its memory into the process a
second time, at the buffer's GPU address (`mach_vm_remap`, fixed, never replacing a mapping).
The program gets that address. Kernels need no change: a pointer that the CPU stored is a GPU
address already. If something else occupies the address, another buffer is tried.

**Limits**

- Each allocation takes whole 16 KB pages.
- A 32-bit program cannot hold these addresses, so it is told that there is no SVM.
- The first query of the capability tries one allocation, and reports none if that fails.

**Rejected:** translating addresses in the kernel, which costs something at every access.

**Evidence:** the CTS `SVM` suite, 17 of 17.
