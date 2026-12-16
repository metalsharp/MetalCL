#pragma OPENCL EXTENSION cl_khr_fp16 : enable
kernel void maths(global float *x, global float4 *y, global int *e, global half4 *h) {
  size_t i = get_global_id(0);
  float s, c = sincos(x[i], &s), ip;
  x[i] = s * c + pow(x[i], 1.5f) + lgamma(x[i]) + fma(s, c, erf(s)) + modf(c, &ip) + native_exp(c) + half_rsqrt(c);
  y[i] = sinpi(y[i]) + atan2(y[i], y[i].yxwz) + remquo(y[i], y[i].wzyx, &((global int4 *)e)[i]) + normalize(y[i]);
  h[i] = exp(h[i]) + sqrt(h[i]) / fmax(h[i], 2.0h);
}
