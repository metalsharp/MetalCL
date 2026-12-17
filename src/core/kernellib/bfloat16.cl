// cl_intel_bfloat16_conversions. On the bits, so that the GPU neither flushes nor rounds.
// SPIRV-LLVM-Translator calls the functions from bfloat16 with short for ushort.
#include "mcl.h"

#define CVT(N)                                                                                        \
  CONSTFN ushort##N intel_convert_bfloat16##N##_as_ushort##N(float##N x) {                            \
    uint##N u = as_uint##N(x), a = u & 0x7fffffffu;                                                   \
    uint##N r = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;                                               \
    return __builtin_convertvector(select(r, (u >> 16 & 0x8000u) | 0x7fc0u, a > 0x7f800000u), ushort##N); \
  }                                                                                                   \
  CONSTFN float##N intel_convert_as_bfloat16##N##_float##N(ushort##N x) {                             \
    return as_float##N(__builtin_convertvector(x, uint##N) << 16);                                    \
  }                                                                                                   \
  CONSTFN float##N intel_convert_as_bfloat16##N##_float##N(short##N x) {                              \
    return intel_convert_as_bfloat16##N##_float##N(as_ushort##N(x));                                  \
  }

CVT(2)
CVT(3)
CVT(4)
CVT(8)
CVT(16)

CONSTFN ushort intel_convert_bfloat16_as_ushort(float x) { return intel_convert_bfloat162_as_ushort2((float2)(x)).x; }
CONSTFN float intel_convert_as_bfloat16_float(ushort x) { return as_float((uint)x << 16); }
CONSTFN float intel_convert_as_bfloat16_float(short x) { return as_float((uint)(ushort)x << 16); }
