//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clc/integer/clc_add_sat.h"
#include "clc/internal/clc.h"
#include "clc/math/clc_subnormal_config.h"
#include "clc/math/math.h"
#include "clc/relational/clc_isinf.h"
#include "clc/relational/clc_isnan.h"
#include "clc/shared/clc_clamp.h"

// MetalCL: the compiler expands it. libclc's own integer code overflowed for large n.
_CLC_DEF _CLC_OVERLOAD float __clc_ldexp(float x, int n) {
  return __builtin_ldexpf(x, n);
}

#ifdef cl_khr_fp64

#pragma OPENCL EXTENSION cl_khr_fp64 : enable

// MetalCL: the compiler expands it, in software. libclc's own code turned NaN into zero or
// infinity, and e + n overflowed for large n.
_CLC_DEF _CLC_OVERLOAD double __clc_ldexp(double x, int n) {
  return __builtin_ldexp(x, n);
}

#endif

#ifdef cl_khr_fp16

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

_CLC_OVERLOAD _CLC_DEF half __clc_ldexp(half x, int n) {
  return (half)__clc_ldexp((float)x, n);
}

#endif

#define __CLC_FUNCTION __clc_ldexp
#define __CLC_ARG2_TYPE int
#define __CLC_BODY "clc/shared/binary_def_scalarize.inc"
#include "clc/math/gentype.inc"
