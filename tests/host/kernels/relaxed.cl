// Relaxed maths lets the optimiser make vector reductions and integer powers.
kernel void relaxed(global float4 *a, global float *r, global float3 *c) {
  size_t i = get_global_id(0);
  float4 v = a[i];
  r[i] = v.x + v.y + v.z + v.w + (c[i].x + c[i].y + c[i].z) * .3f;
  r[i + 1] = v.x * v.y * v.z * v.w + pow(v.x, 5.0f) + pown(v.y, 3);
  r[i + 2] = fmin(fmin(v.x, v.y), fmin(v.z, v.w)) + dot(v, v) + sin(v.x) * cos(v.x);
}
