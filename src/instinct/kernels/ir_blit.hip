/* SPDX-License-Identifier: MIT */
extern "C" __global__ void
ir_blit_image(ir_blit_params p)
{
   unsigned extent[3];
   int begin[3];
   for (unsigned c = 0; c < 3; c++) {
      begin[c] = min(p.dst_offset[0][c], p.dst_offset[1][c]);
      extent[c] = abs(p.dst_offset[1][c] - p.dst_offset[0][c]);
   }
   unsigned long long total = (unsigned long long)extent[0] * extent[1] * extent[2] * p.layer_count;
   unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
   ir_sampler sampler{};
   sampler.wrap_s = sampler.wrap_t = sampler.wrap_r = IR_WRAP_EDGE;
   sampler.min_linear = sampler.mag_linear = p.linear;
   sampler.unnormalized = 1;
   for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
      unsigned long long pixel = i;
      int dst[3]; float src[3];
      for (unsigned c = 0; c < 3; c++) {
         dst[c] = begin[c] + pixel % extent[c];
         pixel /= extent[c];
         src[c] = p.src_offset[0][c] + ((dst[c] + .5f - p.dst_offset[0][c]) /
                  (p.dst_offset[1][c] - p.dst_offset[0][c])) *
                  (p.src_offset[1][c] - p.src_offset[0][c]);
      }
      unsigned layer = pixel;
      float4 value;
      if (p.linear) {
         value = ir_sample_2d(p.src, sampler, src[0], src[1],
                             p.src.dimension == 3 ? src[2] / p.src.levels[0].depth : (float)(p.src_layer + layer),
                             0.f, false, false, 0.f);
      } else {
         value = ir_texel_fetch_2d(p.src, (int)floorf(src[0]), (int)floorf(src[1]),
                                  p.src.dimension == 3 ? (int)floorf(src[2]) : p.src_layer + layer, 0);
      }
      if (p.dst_srgb)
         value = ir_srgb_encode(value);
      float channels[4] = {value.x, value.y, value.z, value.w};
      value = make_float4(channels[p.dst_swizzle[0]], channels[p.dst_swizzle[1]],
                          channels[p.dst_swizzle[2]], channels[p.dst_swizzle[3]]);
      unsigned char *pointer = ir_image_pointer(p.dst, dst[0], dst[1],
                                  p.dst.dimension == 3 ? dst[2] : p.dst_layer + layer, 0);
      ir_image_store(p.dst, pointer, value);
   }
}
