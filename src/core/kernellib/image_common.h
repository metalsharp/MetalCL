// Sampler and coordinate helpers for the generated image functions.
#ifndef MCL_IMAGE_COMMON_H
#define MCL_IMAGE_COMMON_H

// A sampler_t is its CLK_* bits, whether it came from a literal or a kernel argument.
__attribute__((const)) uint __mcl_sampler(sampler_t s) AIR("__mcl_sampler");
CONSTFN static uint bits(sampler_t s) { return __mcl_sampler(s); }

#define ADDRESS(s) ((s) & 0xe)

// Above the CLK_* bits, a sampler made with properties (runtime/context.mm) carries
// cl_khr_mipmap_image's: the mip filter, then the least and greatest level of detail in
// 1/256ths, the greatest as 0xfff minus its value so that 0 stands for none.
#define MCL_MIP_LINEAR 0x40u
FN static float mip_lod(float lod, uint s) {
  lod = fmax(lod, (float)((s >> 8) & 0xfff) / 256.0f);
  uint hi = s >> 20;
  return hi ? fmin(lod, (float)(0xfff - hi) / 256.0f) : lod;
}
// The level that nearest mip filtering takes, as OpenGL defines it.
FN static int mip_nearest(float lod, int top) { return lod <= 0.5f ? 0 : min((int)ceil(lod + 0.5f) - 1, top); }

// OpenCL 3.1 C specification, "Addressing and Filter Modes", nearest filtering.
FN static int texel(float u, int n, uint s, bool *out) {
  switch (ADDRESS(s)) {
  case CLK_ADDRESS_REPEAT: {
    int i = (int)floor((u - floor(u)) * n);
    return i > n - 1 ? i - n : i;
  }
  case CLK_ADDRESS_MIRRORED_REPEAT:
    return min((int)floor(fabs(u - 2.0f * rint(0.5f * u)) * n), n - 1);
  }
  if (s & CLK_NORMALIZED_COORDS_TRUE) u *= n;
  int i = convert_int_sat(floor(u));
  if (ADDRESS(s) == CLK_ADDRESS_CLAMP) *out |= i < 0 || i >= n;
  return clamp(i, 0, n - 1);
}
FN static int texel(int i, int n, uint s, bool *out) {
  if (ADDRESS(s) == CLK_ADDRESS_CLAMP) *out |= i < 0 || i >= n;
  return clamp(i, 0, n - 1);
}

// The Metal samplers all take normalized coordinates.
CONSTFN static float unit(float u, int n, uint s) { return s & CLK_NORMALIZED_COORDS_TRUE ? u : u / n; }

// The runtime's table: 5 addressing modes, then the same with an opaque black border.
FN static constant void *sampler_for(uint s, constant struct mcl_image *d) {
  return __mcl_root()->samplers[(ADDRESS(s) >> 1) + (d->flags & MCL_IMAGE_NO_ALPHA ? 5 : 0)];
}

FN static float4 border_f(constant struct mcl_image *d) { return (float4)(0, 0, 0, d->flags & MCL_IMAGE_NO_ALPHA ? 1 : 0); }
FN static int4 border_i(constant struct mcl_image *d) { return (int4)(0, 0, 0, d->flags & MCL_IMAGE_NO_ALPHA ? 1 : 0); }
FN static uint4 border_ui(constant struct mcl_image *d) { return (uint4)(0, 0, 0, d->flags & MCL_IMAGE_NO_ALPHA ? 1 : 0); }

#endif
