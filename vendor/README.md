# Vendored code

| Directory | From | Version | Changes |
| --- | --- | --- | --- |
| `libclc` | [llvm-project](https://github.com/llvm/llvm-project) `libclc` | 23.1.7 | Generic sources only, and the fixes below, marked `MetalCL:` in the source |
| `llvm-downgrade` | [llvm-downgrade](https://github.com/JuliaLLVM/llvm-downgrade) `140` writer | see its licence | Trimmed to the LLVM 14 bitcode writer |
| `opencl-headers` | [OpenCL-Headers](https://github.com/KhronosGroup/OpenCL-Headers) | 3.1 | None |
| `spirv-headers` | [SPIRV-Headers](https://github.com/KhronosGroup/SPIRV-Headers) `spirv.h` | 1.6 | None |

## Fixes to libclc

- `clc_vstore.cl`: `vstore_half_rtp` and `_rtn` returned zero for values smaller than the smallest half denormal.
- `clc_sign.inc`: `sign(NaN)` returned a zero with the sign of the NaN.
- `clc_exp.inc`, `clc_exp2.inc`: `exp` and `exp2` returned zero where the result is subnormal.
- `clc_ldexp.cl`: overflowed for large exponents and rounded twice. The compiler now expands `ldexp`.
- `clc_fmod.cl`: wrong for subnormals, and slow. It is now exact integer code.
- `clc_rsqrt.inc`, `clc_rsqrt.cl`: half precision `rsqrt` is computed in single precision, for accuracy.
- `clc_sincospi.inc`: the sign of zero in `sinpi` and `cospi`.
