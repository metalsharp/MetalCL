typedef struct { int a; float b; char c; long d; } S;
constant int table[4] = {1, 2, 3, 5};

int fib(int n) { int a = 0, b = 1; for (; n > 0; n--) { int t = a + b; a = b; b = t; } return a; }

kernel __attribute__((reqd_work_group_size(16, 1, 1)))
void basics(global int *out, S s, local int *tmp, volatile global int *count, constant float4 *c) {
  local int shared;
  int l = get_local_id(0);
  if (l == 0) shared = get_group_id(0) * 100;
  tmp[l] = l * s.a + table[l & 3] + fib(l);
  barrier(CLK_LOCAL_MEM_FENCE);
  out[get_global_id(0)] = shared + tmp[get_local_size(0) - 1 - l] + (int)s.b + s.c + (int)s.d;
  atomic_inc(count);
  if (get_global_id(0) == 3) printf("hello %d %.2f %s %v4hlf\n", s.a, s.b, "str", c[0]);
}
kernel void vectors(global const uchar16 *a, global float3 *f, global half *h, global long2 *l) {
  size_t i = get_global_id(0);
  uchar16 v = a[i].s0123456789abcdef + (uchar16)(1);
  vstore3(convert_float3_rte(v.s012), i, (global float *)f);
  vstore_half_rtz(f[i].x, i, h);
  l[i] = mad_sat(convert_long2(v.s01), l[i], (long2)(3)) >> (long2)(2, 1);
}
// Once inlined, restrict leaves an intrinsic whose argument is metadata.
void blend(global float *restrict a, const global float *restrict b, int n) { for (int i = 0; i < n; i++) a[i] = a[i] * 0.5f + b[i]; }
kernel void restricted(global float *restrict a, const global float *restrict b, int n) { blend(a + n, b, n); }
