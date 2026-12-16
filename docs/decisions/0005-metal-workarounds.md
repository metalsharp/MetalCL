# 5. Working around Metal

Faults in Metal that MetalCL avoids, how each was established, and what to check before
removing the workaround. Seen on an Apple M6 with macOS 27.3.

| Fault | Workaround | Evidence |
| --- | --- | --- |
| Copying into part of a shared texture leaves whole tiles undefined, occasionally, while another process uses the GPU. Metal's own hazard tracking does not prevent it. | `allowGPUOptimizedContents = NO` on every image | `tests/gpu/metal/texture_copy_race.m`, which uses Metal alone: 83 of 88,800 copies wrong with the default, none of 88,800 with the workaround |
| On a busy GPU, a kernel can read a private array right after a loop before the loop's last write to it has finished, and gets the old contents. Seen with loops whose body branches a lot. | A fence (device memory, device scope) at the loop's exit, if such a read follows (`guardPrivateReads`). Weaker fences do not help. | `tests/gpu/metal/private_read_race.m`, with Metal alone: thousands of wrong values in 60 runs, none with the fence |
| `MTLResidencySet` loses additions made from two threads at once; the GPU then reads zeros, with no error | Every change is made under a lock | CTS `integer_ops`, threaded: failed in every run before, none since |
| The back end aborts on a bitcast between a boolean vector and an integer (`unable to legalize instruction`) | The compiler expands it (`maskCast`) | CTS `geometrics`, `normalize` |
| The back end mishandles `unreachable` | Lowered to `ret` | Probe |
| `precise::pow` and `powr` are infinite for a base of ±(1 - 2^-24) and exponents below -8·10^8, where the result is as small as 2^72. Of constants 0 or infinity, also of one constant component, they are NaN. | Our own `pow`, `powr`, `pown` and `rootn` (`pow.cl`), which are also twice as fast. Where libclc's functions still use Metal's, the base is made to look variable (`hide` in `air_ops.cc`). | Compared with double precision near the limits; `tests/gpu/folding.py`. Metal alone does the same. darktable's `colorbalancergb` came out black. |
| An integer made from a constant NaN or infinity is undefined, and so is what depends on it: `select(v, -v, int4(v) & 1)` is 0. | `sinpi`, `cospi`, `tanpi` (`__clc_piArgReductionS`) and `expm1` hide the value they convert (`defineConversions`) | `tests/gpu/folding.py` |
| The back end folds reads of constant aggregates it should not | `externally_initialized` on them | Probe |
| Constants are aligned to 32 bytes at most | Larger ones whose address is observed go in the program's buffer | CTS `basic`, `kernel_memory_alignment_constant` |
| In a private variable that starts with a vector of bytes, such as `uchar4 a[8]` or a structure of them, part of the index of a single byte is dropped | Private variables that hold anything smaller than a word are declared as words (`widenPrivateBytes`) | `tests/gpu/memory_types.c`: half or more of the bytes were wrong. Apple's OpenCL is right. |
| A vector of bytes in private memory is loaded and stored byte by byte | The same, and the access is made of words too | `uchar16 t[4]` took 2.5 times as long as with Apple's OpenCL, and takes the same now |
| A large loop body with hundreds of `switch` statements crashes the Metal compiler (`XPC_ERROR_CONNECTION_INTERRUPTED`) | None in general; Apple's OpenCL fails on it too. libclc's `shuffle` was written that way, so we have our own (`shuffle.cl`). | 16 calls of a 16-way `switch` on a `uchar16`, in a loop |
