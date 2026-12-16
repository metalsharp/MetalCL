#!/usr/bin/env python3
"""Compares built-in functions of constants, which Metal's compiler evaluates, with the same
functions of values it cannot see. Writes an OpenCL C file for tests/gpu/folding.c.

usage: folding.py > folding.cl"""
ONE = """acos acosh acospi asin asinh asinpi atan atanh atanpi cbrt ceil cos cosh cospi erf erfc exp exp2 exp10 expm1 fabs floor
log log2 log10 log1p logb rint round rsqrt sin sinh sinpi sqrt tan tanh tanpi trunc lgamma tgamma degrees radians sign
native_exp native_exp2 native_exp10 native_log native_log2 native_log10 native_sin native_cos native_tan native_sqrt native_rsqrt native_recip
half_exp half_exp2 half_exp10 half_log half_log2 half_log10 half_sin half_cos half_tan half_sqrt half_rsqrt half_recip""".split()
TWO = """atan2 atan2pi pow powr fmin fmax fmod copysign fdim hypot nextafter remainder step native_powr native_divide half_powr half_divide
maxmag minmag""".split()
V1 = "0.0f -0.0f 1.0f -1.0f 0.5f -0.5f 2.5f -2.5f 100.0f 1e-40f 1e30f -1e30f INFINITY -INFINITY NAN 1.1754944e-38f".split()
V2 = "0.0f -0.0f 1.0f -1.0f 0.159f 2.0f 3.0f -2.5f INFINITY -INFINITY NAN".split()

print("// in: the values of V1, then of V2. out: for each function and value, with a constant, then without.")
print("// counts %d %d %d %d" % (len(ONE), len(V1), len(TWO), len(V2)))
out = 0
def kernel(name, calls):
    global out
    print(f"kernel void {name}(global const float *in, global float4 *out, float x) {{")
    for c in calls:
        print(f"  out[{out}] = {c};")
        out += 1
    print("}")
for f in ONE:
    kernel("k_" + f, [e for i, v in enumerate(V1) for e in (f"{f}((float4)(x, x, x, {v}))", f"{f}((float4)(x, x, x, in[{i}]))")])
for f in TWO:
    kernel("k_" + f, [e for i, v in enumerate(V2) for j, w in enumerate(V2)
                      if not (f == "native_powr" and v[0] == "-") for e in  # undefined
                      (f"{f}((float4)(x, x, x, {v}), (float4)(x, x, 0.159f, {w}))",
                       f"{f}((float4)(x, x, x, in[{len(V1) + i}]), (float4)(x, x, 0.159f, in[{len(V1) + j}]))")])
