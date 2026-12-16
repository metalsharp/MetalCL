// pow, powr and pown. Metal's precise pow is wrong for bases of 1 - 2^-24 with large exponents
// (infinity instead of 2^73), is NaN for some constants, and takes twice as long as this.
#include "mcl.h"
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__attribute__((const)) int __mcl_is_fast(void) AIR("mcl.is_fast"); // -cl-fast-relaxed-math

#define T float
#define H half
#define I int
#define CVT_T convert_float
#define CVT_I convert_int
#define CVT_I_SAT convert_int_sat
#define CVT_H convert_half
#define AS_T as_float
#define AS_I as_int
#define AIR_POW air_pow1
#define AIR_POWR air_powr1
__attribute__((const, nothrow)) T AIR_POW(T, T) AIR("mcl.fast.pow.1");
__attribute__((const, nothrow)) T AIR_POWR(T, T) AIR("mcl.fast.powr.1");
#include "pow.inc"
#undef T
#undef H
#undef I
#undef CVT_T
#undef CVT_I
#undef CVT_I_SAT
#undef CVT_H
#undef AS_T
#undef AS_I
#undef AIR_POW
#undef AIR_POWR

#define T float2
#define H half2
#define I int2
#define CVT_T convert_float2
#define CVT_I convert_int2
#define CVT_I_SAT convert_int2_sat
#define CVT_H convert_half2
#define AS_T as_float2
#define AS_I as_int2
#define AIR_POW air_pow2
#define AIR_POWR air_powr2
__attribute__((const, nothrow)) T AIR_POW(T, T) AIR("mcl.fast.pow.2");
__attribute__((const, nothrow)) T AIR_POWR(T, T) AIR("mcl.fast.powr.2");
#include "pow.inc"
#undef T
#undef H
#undef I
#undef CVT_T
#undef CVT_I
#undef CVT_I_SAT
#undef CVT_H
#undef AS_T
#undef AS_I
#undef AIR_POW
#undef AIR_POWR

#define T float3
#define H half3
#define I int3
#define CVT_T convert_float3
#define CVT_I convert_int3
#define CVT_I_SAT convert_int3_sat
#define CVT_H convert_half3
#define AS_T as_float3
#define AS_I as_int3
#define AIR_POW air_pow3
#define AIR_POWR air_powr3
__attribute__((const, nothrow)) T AIR_POW(T, T) AIR("mcl.fast.pow.3");
__attribute__((const, nothrow)) T AIR_POWR(T, T) AIR("mcl.fast.powr.3");
#include "pow.inc"
#undef T
#undef H
#undef I
#undef CVT_T
#undef CVT_I
#undef CVT_I_SAT
#undef CVT_H
#undef AS_T
#undef AS_I
#undef AIR_POW
#undef AIR_POWR

#define T float4
#define H half4
#define I int4
#define CVT_T convert_float4
#define CVT_I convert_int4
#define CVT_I_SAT convert_int4_sat
#define CVT_H convert_half4
#define AS_T as_float4
#define AS_I as_int4
#define AIR_POW air_pow4
#define AIR_POWR air_powr4
__attribute__((const, nothrow)) T AIR_POW(T, T) AIR("mcl.fast.pow.4");
__attribute__((const, nothrow)) T AIR_POWR(T, T) AIR("mcl.fast.powr.4");
#include "pow.inc"
#undef T
#undef H
#undef I
#undef CVT_T
#undef CVT_I
#undef CVT_I_SAT
#undef CVT_H
#undef AS_T
#undef AS_I
#undef AIR_POW
#undef AIR_POWR

#define T float8
#define H half8
#define I int8
#define CVT_T convert_float8
#define CVT_I convert_int8
#define CVT_I_SAT convert_int8_sat
#define CVT_H convert_half8
#define AS_T as_float8
#define AS_I as_int8
#define AIR_POW air_pow8
#define AIR_POWR air_powr8
__attribute__((const, nothrow)) T AIR_POW(T, T) AIR("mcl.fast.pow.8");
__attribute__((const, nothrow)) T AIR_POWR(T, T) AIR("mcl.fast.powr.8");
#include "pow.inc"
#undef T
#undef H
#undef I
#undef CVT_T
#undef CVT_I
#undef CVT_I_SAT
#undef CVT_H
#undef AS_T
#undef AS_I
#undef AIR_POW
#undef AIR_POWR

#define T float16
#define H half16
#define I int16
#define CVT_T convert_float16
#define CVT_I convert_int16
#define CVT_I_SAT convert_int16_sat
#define CVT_H convert_half16
#define AS_T as_float16
#define AS_I as_int16
#define AIR_POW air_pow16
#define AIR_POWR air_powr16
__attribute__((const, nothrow)) T AIR_POW(T, T) AIR("mcl.fast.pow.16");
__attribute__((const, nothrow)) T AIR_POWR(T, T) AIR("mcl.fast.powr.16");
#include "pow.inc"
#undef T
#undef H
#undef I
#undef CVT_T
#undef CVT_I
#undef CVT_I_SAT
#undef CVT_H
#undef AS_T
#undef AS_I
#undef AIR_POW
#undef AIR_POWR
