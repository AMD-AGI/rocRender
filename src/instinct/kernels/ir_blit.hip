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

/* Resolve is separate from filtering: sample index is part of texel storage,
 * and packed D/S writes preserve the aspect not selected by this command. */
extern "C" __global__ void
ir_resolve_image(ir_resolve_params p)
{
   unsigned long long total = (unsigned long long)p.extent[0] * p.extent[1] * p.extent[2];
   unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
   for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
      unsigned coord[3]; unsigned long long pixel = i;
      for (unsigned c = 0; c < 3; c++) {
         coord[c] = pixel % p.extent[c];
         pixel /= p.extent[c];
      }
      unsigned char *dst = ir_image_pointer(p.dst, p.dst_offset[0] + coord[0],
                          p.dst_offset[1] + coord[1], p.dst_offset[2] + coord[2], 0);
      if (!dst) continue;
      float4 value = ir_texel_fetch_ms(p.src, p.src_offset[0] + coord[0],
                     p.src_offset[1] + coord[1], p.src_offset[2] + coord[2], 0);
      if (p.mode != 1) {
         for (unsigned sample = 1; sample < p.src.sample_count; sample++) {
            float4 next = ir_texel_fetch_ms(p.src, p.src_offset[0] + coord[0],
                          p.src_offset[1] + coord[1], p.src_offset[2] + coord[2], sample);
            if (p.aspects == 4) {
               unsigned a = __float_as_uint(value.x), b = __float_as_uint(next.x);
               value.x = __uint_as_float(p.mode == 2 ? min(a, b) : max(a, b));
            } else if (p.mode == 0) {
               value.x += next.x; value.y += next.y; value.z += next.z; value.w += next.w;
            } else {
               value.x = p.mode == 2 ? fminf(value.x, next.x) : fmaxf(value.x, next.x);
            }
         }
         if (p.mode == 0) {
            value.x /= p.src.sample_count; value.y /= p.src.sample_count;
            value.z /= p.src.sample_count; value.w /= p.src.sample_count;
         }
      }
      if (p.aspects == 4) {
         dst[p.dst.format & IR_TEXTURE_STENCIL_OFFSET] = __float_as_uint(value.x);
      } else if (p.aspects == 2) {
         if (p.dst.format == IR_TEXTURE_Z16)
            *(unsigned short *)dst = (unsigned short)__float2uint_rn(fminf(1.f, fmaxf(0.f, value.x)) * 65535.f);
         else if (p.dst.format == IR_TEXTURE_Z24) {
            unsigned depth = __float2uint_rn(fminf(1.f, fmaxf(0.f, value.x)) * 16777215.f);
            dst[0] = depth; dst[1] = depth >> 8; dst[2] = depth >> 16;
         } else
            *(float *)dst = value.x;
      } else {
         if (p.srgb) value = ir_srgb_encode(value);
         if (p.dst.format >= IR_TEXTURE_B5G6R5 && p.dst.format <= IR_TEXTURE_B5G5R5A1) {
            unsigned r = __float2uint_rn(fminf(1.f, fmaxf(0.f, value.x)) * (p.dst.format == IR_TEXTURE_B4G4R4A4 ? 15.f : 31.f));
            unsigned g = __float2uint_rn(fminf(1.f, fmaxf(0.f, value.y)) * (p.dst.format == IR_TEXTURE_B5G6R5 ? 63.f : p.dst.format == IR_TEXTURE_B4G4R4A4 ? 15.f : 31.f));
            unsigned b = __float2uint_rn(fminf(1.f, fmaxf(0.f, value.z)) * (p.dst.format == IR_TEXTURE_B4G4R4A4 ? 15.f : 31.f));
            unsigned a = __float2uint_rn(fminf(1.f, fmaxf(0.f, value.w)) * (p.dst.format == IR_TEXTURE_B4G4R4A4 ? 15.f : 1.f));
            *(unsigned short *)dst = p.dst.format == IR_TEXTURE_B5G6R5 ? (r << 11) | (g << 5) | b :
               p.dst.format == IR_TEXTURE_B4G4R4A4 ? (a << 12) | (r << 8) | (g << 4) | b :
               (a << 15) | (r << 10) | (g << 5) | b;
         } else
            ir_image_store(p.dst, dst, value);
      }
   }
}
