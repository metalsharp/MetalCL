constant sampler_t linear = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP | CLK_FILTER_LINEAR;
kernel void images(read_only image2d_t in, write_only image2d_t out, read_only image3d_t vol, read_only image2d_array_t arr,
                   read_write image2d_t both, sampler_t s) {
  int2 p = (int2)(get_global_id(0), get_global_id(1));
  float2 n = convert_float2(p) / convert_float2(get_image_dim(in));
  float4 v = read_imagef(in, linear, n) + read_imagef(in, s, p) + read_imagef(vol, (int4)(p, 0, 0)) + read_imagef(arr, linear, (float4)(n, 1, 0));
  write_imagef(out, p, v);
  write_imageui(both, p, read_imageui(both, p) + (uint)get_image_array_size(arr));
}
