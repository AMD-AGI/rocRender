/* Keep intermediate rounding stable across setup/raster kernel boundaries. */
#pragma clang fp contract(off)

__device__ bool
ir_depth_compare(float a, float b, unsigned func)
{
   switch (func) {
   case 0:
      return false;
   case 1:
      return a < b;
   case 2:
      return a == b;
   case 3:
      return a <= b;
   case 4:
      return a > b;
   case 5:
      return a != b;
   case 6:
      return a >= b;
   case 7:
      return true;
   default:
      return false;
   }
}

__device__ unsigned
ir_depth_bytes(unsigned fmt)
{
   return fmt == 3 ? 2 : fmt == 4 ? 8 : 4;
}

__device__ float
ir_load_depth(const unsigned char *p, unsigned fmt)
{
   if (fmt == 1)
      return __fdiv_rn((float)(*(const unsigned *)p & 0xffffffu), 16777215.f);
   if (fmt == 2 || fmt == 4)
      return *(const float *)p;
   return __fdiv_rn((float)*(const unsigned short *)p, 65535.f);
}

__device__ float
ir_quantize_depth(float z, unsigned fmt)
{
   z = fminf(fmaxf(z, 0.f), 1.f);
   if (fmt == 1)
      return __fdiv_rn((float)__float2uint_rn(z * 16777215.f), 16777215.f);
   if (fmt == 3)
      return __fdiv_rn((float)__float2uint_rn(z * 65535.f), 65535.f);
   return z;
}

__device__ void
ir_store_depth(unsigned char *p, unsigned fmt, float z)
{
   if (fmt == 1) {
      unsigned old = *(unsigned *)p;
      unsigned z24 = __float2uint_rn(z * 16777215.f) & 0xffffffu;
      *(unsigned *)p = (old & 0xff000000u) | z24;
   } else if (fmt == 2 || fmt == 4) {
      *(float *)p = z;
   } else {
      *(unsigned short *)p = (unsigned short)__float2uint_rn(z * 65535.f);
   }
}

__device__ unsigned
ir_unorm8(float x)
{
   return __float2uint_rn(fminf(fmaxf(x, 0.f), 1.f) * 255.f);
}

__device__ unsigned
ir_pack_color(float4 c, unsigned format)
{
   if (format == IR_COLOR_B4G4R4A4) {
      unsigned r = __float2uint_rn(fminf(fmaxf(c.x, 0.f), 1.f) * 15.f);
      unsigned g = __float2uint_rn(fminf(fmaxf(c.y, 0.f), 1.f) * 15.f);
      unsigned b = __float2uint_rn(fminf(fmaxf(c.z, 0.f), 1.f) * 15.f);
      unsigned a = __float2uint_rn(fminf(fmaxf(c.w, 0.f), 1.f) * 15.f);
      return (a << 12) | (r << 8) | (g << 4) | b;
   }
   if (format == IR_COLOR_B5G6R5 || format == IR_COLOR_B5G5R5A1) {
      unsigned r = __float2uint_rn(fminf(fmaxf(c.x, 0.f), 1.f) * 31.f);
      unsigned g = __float2uint_rn(fminf(fmaxf(c.y, 0.f), 1.f) *
                                    (format == IR_COLOR_B5G6R5 ? 63.f : 31.f));
      unsigned b = __float2uint_rn(fminf(fmaxf(c.z, 0.f), 1.f) * 31.f);
      if (format == IR_COLOR_B5G5R5A1)
         return (__float2uint_rn(fminf(fmaxf(c.w, 0.f), 1.f)) << 15) |
                (r << 10) | (g << 5) | b;
      return (r << 11) | (g << 5) | b;
   }

   unsigned r = ir_unorm8(c.x);
   unsigned g = ir_unorm8(c.y);
   unsigned b = ir_unorm8(c.z);
   unsigned a = ir_unorm8(c.w);
   if (format & 1)
      return b | (g << 8) | (r << 16) | (a << 24);
   return r | (g << 8) | (b << 16) | (a << 24);
}

__device__ float4
ir_unpack_color(unsigned packed, unsigned format)
{
   if (format == IR_COLOR_B5G6R5)
      return make_float4((packed >> 11) * (1.f / 31.f),
                         ((packed >> 5) & 63) * (1.f / 63.f),
                         (packed & 31) * (1.f / 31.f), 1.f);

   if (format == IR_COLOR_B4G4R4A4)
      return make_float4(((packed >> 8) & 15) * (1.f / 15.f),
                         ((packed >> 4) & 15) * (1.f / 15.f),
                         (packed & 15) * (1.f / 15.f),
                         (packed >> 12) * (1.f / 15.f));
   if (format == IR_COLOR_B5G5R5A1)
      return make_float4(((packed >> 10) & 31) * (1.f / 31.f),
                         ((packed >> 5) & 31) * (1.f / 31.f),
                         (packed & 31) * (1.f / 31.f), (float)(packed >> 15));

   unsigned r = packed & 255, b = (packed >> 16) & 255;
   if (format & 1)
      ir_swap(r, b);
   float alpha = format == IR_COLOR_RGBX8 || format == IR_COLOR_BGRX8 ?
      1.f : (packed >> 24) * (1.f / 255.f);
   return make_float4(r * (1.f / 255.f), ((packed >> 8) & 255) * (1.f / 255.f),
                      b * (1.f / 255.f), alpha);
}

/* PIPE_BLENDFACTOR_* values have a common inversion bit (0x10). */
__device__ float
ir_blend_factor(unsigned factor, unsigned c, const float src[4],
                 const float dst[4], const float constant[4])
{
   float value;
   switch (factor & ~0x10u) {
   case 1: value = 1.f; break;                         /* ONE */
   case 2: value = src[c]; break;                      /* SRC_COLOR */
   case 3: value = src[3]; break;                      /* SRC_ALPHA */
   case 4: value = dst[3]; break;                      /* DST_ALPHA */
   case 5: value = dst[c]; break;                      /* DST_COLOR */
   case 6:                                           /* SRC_ALPHA_SATURATE */
      value = c == 3 ? 1.f : fminf(src[3], 1.f - dst[3]);
      break;
   case 7: value = constant[c]; break;                 /* CONST_COLOR */
   default: value = constant[3]; break;                /* CONST_ALPHA */
   }
   return (factor & 0x10u) ? 1.f - value : value;
}

__device__ float4
ir_blend_color(float4 source, unsigned packed, const ir_raster_state &state)
{
   float4 dest = ir_unpack_color(packed, state.color_format);
   float src[4] = {source.x, source.y, source.z, source.w};
   float dst[4] = {dest.x, dest.y, dest.z, dest.w};
   float out[4];
   for (unsigned c = 0; c < 4; c++) {
      /* UNORM blending clamps the incoming color before applying factors. */
      src[c] = fminf(fmaxf(src[c], 0.f), 1.f);
   }
   for (unsigned c = 0; c < 4; c++) {
      unsigned i = c == 3;
      switch (state.blend_func[i]) {
      case 3: out[c] = fminf(src[c], dst[c]); break;    /* MIN */
      case 4: out[c] = fmaxf(src[c], dst[c]); break;    /* MAX */
      default: {
         float s = src[c] * ir_blend_factor(state.blend_src[i], c, src, dst,
                                           state.blend_color);
         float d = dst[c] * ir_blend_factor(state.blend_dst[i], c, src, dst,
                                           state.blend_color);
         out[c] = state.blend_func[i] == 1 ? s - d :  /* SUBTRACT */
                  state.blend_func[i] == 2 ? d - s :  /* REVERSE_SUBTRACT */
                                             s + d; /* ADD */
         break;
      }
      }
   }
   return make_float4(out[0], out[1], out[2], out[3]);
}

/* PIPE_LOGICOP_* values, not the GL API enum values. */
__device__ unsigned
ir_logicop(unsigned src, unsigned dst, unsigned op)
{
   switch (op) {
   case 0: return 0;               /* CLEAR */
   case 1: return ~(src | dst);    /* NOR */
   case 2: return ~src & dst;      /* AND_INVERTED */
   case 3: return ~src;            /* COPY_INVERTED */
   case 4: return src & ~dst;      /* AND_REVERSE */
   case 5: return ~dst;            /* INVERT */
   case 6: return src ^ dst;       /* XOR */
   case 7: return ~(src & dst);    /* NAND */
   case 8: return src & dst;       /* AND */
   case 9: return ~(src ^ dst);    /* EQUIV */
   case 10: return dst;            /* NOOP */
   case 11: return ~src | dst;     /* OR_INVERTED */
   case 12: return src;            /* COPY */
   case 13: return src | ~dst;     /* OR_REVERSE */
   case 14: return src | dst;      /* OR */
   default: return ~0u;            /* SET */
   }
}

__device__ unsigned
ir_color_write_mask(unsigned color_mask, unsigned format)
{
   if (format == IR_COLOR_B5G6R5)
      return ((color_mask & 1) ? 0xf800u : 0) |
             ((color_mask & 2) ? 0x07e0u : 0) |
             ((color_mask & 4) ? 0x001fu : 0);

   if (format == IR_COLOR_B4G4R4A4)
      return ((color_mask & 1) ? 0x0f00u : 0) |
             ((color_mask & 2) ? 0x00f0u : 0) |
             ((color_mask & 4) ? 0x000fu : 0) |
             ((color_mask & 8) ? 0xf000u : 0);
   if (format == IR_COLOR_B5G5R5A1)
      return ((color_mask & 1) ? 0x7c00u : 0) |
             ((color_mask & 2) ? 0x03e0u : 0) |
             ((color_mask & 4) ? 0x001fu : 0) |
             ((color_mask & 8) ? 0x8000u : 0);

   bool bgra = format & 1;
   unsigned mask = 0;
   if (color_mask & 1)
      mask |= bgra ? 0x00ff0000u : 0x000000ffu;
   if (color_mask & 2)
      mask |= 0x0000ff00u;
   if (color_mask & 4)
      mask |= bgra ? 0x000000ffu : 0x00ff0000u;
   if (color_mask & 8)
      mask |= 0xff000000u;
   return mask;
}

__device__ unsigned
ir_stencil_op(unsigned old, unsigned op, const ir_stencil_state &state)
{
   unsigned value;
   switch (op) {
   case 0: value = old; break;                       /* KEEP */
   case 1: value = 0; break;                         /* ZERO */
   case 2: value = state.ref; break;                 /* REPLACE */
   case 3: value = min(old + 1, 255u); break;        /* INCR */
   case 4: value = old ? old - 1 : 0; break;         /* DECR */
   case 5: value = (old + 1) & 255u; break;          /* INCR_WRAP */
   case 6: value = (old - 1) & 255u; break;          /* DECR_WRAP */
   default: value = old ^ 255u; break;              /* INVERT */
   }
   return (old & ~state.write_mask) | (value & state.write_mask);
}

__device__ bool
ir_state_valid(const ir_raster_state &state)
{
   if (state.position_slot >= 64 || state.color_slot >= 64 ||
       state.depth_format > 4 || state.depth_func > 7 ||
       state.color_format > IR_COLOR_B5G5R5A1 || state.depth_output > 64 ||
       state.face_slot >= IR_RASTER_SLOTS ||
       (state.sample_count != 1 && state.sample_count != 4) || state.alpha_func > 7 || (state.logicop_enable && state.logicop_func > 15) ||
       (state.stencil_bytes && state.stencil_bytes != 1 &&
        state.stencil_bytes != 4 && state.stencil_bytes != 8))
      return false;

   for (unsigned face = 0; face < 2; face++) {
      const ir_stencil_state &stencil = state.stencil[face];
      if (stencil.func > 7 || stencil.fail_op > 7 || stencil.zfail_op > 7 ||
          stencil.zpass_op > 7 || stencil.ref > 255 ||
          stencil.value_mask > 255 || stencil.write_mask > 255)
         return false;
   }
   for (unsigned slot = 0; slot < 64; slot++) {
      bool active = state.active_inputs[slot / 32] & (1u << (slot % 32));
      if (active && state.interpolation[slot] > IR_RASTER_INTERP_LINEAR)
         return false;
   }
   return true;
}

/* Fixed llvmpipe four-sample pattern, in framebuffer coordinates. */
static __device__ float2
ir_sample_position(unsigned sample)
{
   const float2 positions[4] = {{.375f, .125f}, {.875f, .375f},
                                {.125f, .625f}, {.625f, .875f}};
   return positions[sample];
}

static __device__ bool
ir_sample_covered(const ir_setup_triangle &tri, unsigned kind, int x, int y)
{
   for (unsigned j = 0; j < (kind ? 4u : 3u); j++) {
      const ir_setup_edge &edge = tri.edges[j];
      long long value = (long long)edge.x * x + (long long)edge.y * y + edge.constant;
      if (value < 0 || (value == 0 && !(tri.top_left & (1u << j))))
         return false;
   }
   return true;
}

static __device__ float3
ir_pixel_barycentric(const ir_setup_triangle &tri, const ir_raster_state &state, float x, float y)
{
   if (state.primitive_kind == IR_PRIMITIVE_POINT)
      return make_float3(1.f, 0.f, 0.f);
   if (state.primitive_kind == IR_PRIMITIVE_LINE) {
      float dx = tri.sx[1] - tri.sx[0], dy = tri.sy[1] - tri.sy[0];
      float b = state.sample_count > 1 && state.multisample ?
         ((x - tri.sx[0]) * dx + (y - tri.sy[0]) * dy) / (dx * dx + dy * dy) :
         fabsf(dx) >= fabsf(dy) ? (x - tri.sx[0]) / dx : (y - tri.sy[0]) / dy;
      return make_float3(1.f - b, b, 0.f);
   }
   float a = ((tri.sx[2] - tri.sx[1]) * (y - tri.sy[1]) -
              (tri.sy[2] - tri.sy[1]) * (x - tri.sx[1])) / tri.denom;
   float b = ((tri.sx[0] - tri.sx[2]) * (y - tri.sy[2]) -
              (tri.sy[0] - tri.sy[2]) * (x - tri.sx[2])) / tri.denom;
   return make_float3(a, b, 1.f - a - b);
}

static __device__ float4
ir_interpolation_weights(const ir_setup_triangle &tri, float3 b)
{
   return make_float4(
      b.x * tri.iw[0] * tri.weight[0][0] + b.y * tri.iw[1] * tri.weight[1][0] + b.z * tri.iw[2] * tri.weight[2][0],
      b.x * tri.iw[0] * tri.weight[0][1] + b.y * tri.iw[1] * tri.weight[1][1] + b.z * tri.iw[2] * tri.weight[2][1],
      b.x * tri.iw[0] * tri.weight[0][2] + b.y * tri.iw[1] * tri.weight[1][2] + b.z * tri.iw[2] * tri.weight[2][2],
      b.x * tri.iw[0] + b.y * tri.iw[1] + b.z * tri.iw[2]);
}

extern "C" __global__ void
ir_raster_kernel(const unsigned char *arena, const unsigned char *scratch,
                 const ir_epoch_command *commands, const ir_primitive *primitives,
                 ir_bins bins, unsigned char *color, unsigned char *depth,
                 ir_raster_state state, unsigned *error)
{
   unsigned x = blockIdx.x * 16 + threadIdx.x % 16;
   unsigned y = blockIdx.y * 16 + threadIdx.x / 16;
   bool live = x < state.width && y < state.height;
   unsigned lane = threadIdx.x & 63u;
   unsigned long long quad = 0x30003ull << (lane & ~17u);

   if (!ir_state_valid(state)) {
      atomicOr(error, IR_RASTER_ERROR_STATE);
      return;
   }

   unsigned samples = state.sample_count;
   unsigned all_samples = (1u << samples) - 1;
   bool color16 = state.color_format >= IR_COLOR_B5G6R5;
   unsigned char *color_ptr = live && color ?
      color + y * (size_t)state.color_stride + (size_t)x * samples * (color16 ? 2 : 4) : nullptr;

   unsigned char *depth_ptr = nullptr;
   if (live && depth && state.depth_format)
      depth_ptr = depth + y * (size_t)state.depth_stride +
                  (size_t)x * samples * ir_depth_bytes(state.depth_format);

   unsigned char *stencil_ptr = nullptr;
   if (live && depth && state.stencil_bytes) {
      unsigned offset = state.stencil_bytes == 4 ? 3 :
                        state.stencil_bytes == 8 ? 4 : 0;
      stencil_ptr = depth + y * (size_t)state.depth_stride +
                    (size_t)x * samples * state.stencil_bytes + offset;
   }
   unsigned dst[4] = {}, dst_stencil[4] = {};
   float dst_z[4] = {};
   unsigned color_dirty = 0, depth_dirty = 0, stencil_dirty = 0;
   for (unsigned sample = 0; sample < samples; sample++) {
      if (color_ptr)
         dst[sample] = color16 ? ((const unsigned short *)color_ptr)[sample] :
                                ((const unsigned *)color_ptr)[sample];
      dst_z[sample] = depth_ptr ? ir_load_depth(depth_ptr + sample * ir_depth_bytes(state.depth_format),
                                               state.depth_format) : 1.f;
      if (stencil_ptr)
         dst_stencil[sample] = stencil_ptr[sample * state.stencil_bytes];
   }

   if (*error)
      return;
   unsigned tile = blockIdx.y * bins.tiles_x + blockIdx.x;
   unsigned long long at = bins.tiles[tile], end = bins.tiles[tile + 1];
   unsigned regions = bins.regions_x * bins.regions_y;
   unsigned long long large = bins.offsets[regions * bins.chunks];
   unsigned long long large_end = bins.offsets[(regions + 1) * bins.chunks];
   while (at < end || large < large_end) {
      unsigned a = at < end ? bins.fine[at] : ~0u;
      unsigned b = large < large_end ? bins.coarse[large] : ~0u;
      unsigned t = min(a, b);
      if (a < b)
         at++;
      else
         large++;
      if (!ir_bin_contains(bins.bounds[t - bins.first], blockIdx.x, blockIdx.y))
         continue;
      const ir_primitive &primitive = primitives[t];
      const ir_epoch_command &cmd = commands[primitive.command];
      if (cmd.clear) {
         const ir_epoch_clear &c = cmd.c;
         if (live && x >= c.x && x - c.x < c.width &&
             y >= c.y && y - c.y < c.height) {
            for (unsigned sample = 0; sample < samples; sample++) {
               alignas(8) unsigned char value[8] = {};
               if (!c.depth) {
                  for (unsigned b = 0; b < c.bytes; b++)
                     value[b] = dst[sample] >> (8 * b);
               } else {
                  if (depth_ptr)
                     ir_store_depth(value, state.depth_format, dst_z[sample]);
                  if (stencil_ptr)
                     value[state.stencil_bytes == 4 ? 3 : state.stencil_bytes == 8 ? 4 : 0] = dst_stencil[sample];
               }
               for (unsigned b = 0; b < c.bytes; b++)
                  value[b] = (value[b] & ~c.mask[b]) | (c.value[b] & c.mask[b]);
               if (!c.depth) {
                  dst[sample] = 0;
                  for (unsigned b = 0; b < c.bytes; b++)
                     dst[sample] |= (unsigned)value[b] << (8 * b);
                  color_dirty |= 1u << sample;
               } else {
                  if (depth_ptr) {
                     dst_z[sample] = ir_load_depth(value, state.depth_format);
                     depth_dirty |= 1u << sample;
                  }
                  if (stencil_ptr) {
                     dst_stencil[sample] = value[state.stencil_bytes == 4 ? 3 : state.stencil_bytes == 8 ? 4 : 0];
                     stencil_dirty |= 1u << sample;
                  }
               }
            }
         }
         continue;
      }
      state = cmd.state;
      const float4 *vertices = (const float4 *)(scratch + cmd.output);
      const unsigned char *const *ubos = (const unsigned char *const *)(arena + cmd.ubos[1]);
      const ir_shader_resources *resources = cmd.resources[1] ?
         (const ir_shader_resources *)(arena + cmd.resources[1]) : nullptr;
      bool draw_live = live;
      if (state.scissor_enable &&
          (x < state.scissor_minx || y < state.scissor_miny ||
           x >= state.scissor_maxx || y >= state.scissor_maxy))
         draw_live = false;

      if (state.width > 32768 || state.height > 32768) {
         atomicOr(error, IR_RASTER_ERROR_RANGE);
         return;
      }

      /* llvmpipe replaces XY clipping with a viewport scissor for its no-depth
       * guard band.  Preserve its half-pixel rounding, including negative y scale.
       */
      if ((!state.depth_format && !state.stencil_bytes) ||
          (state.primitive_kind != IR_PRIMITIVE_TRIANGLE && state.point_line_tri_clip)) {
         float half_height = fabsf(state.viewport_scale[1]);
         float x0 = state.viewport_translate[0] - state.viewport_scale[0];
         float y0 = state.viewport_translate[1] - half_height;
         float bounds[4] = {x0 + .499f, y0 + .499f,
                           state.viewport_scale[0] * 2.f + x0 - .501f,
                           half_height * 2.f + y0 - .501f};
         for (unsigned i = 0; i < 4; i++) {
            if (!isfinite(bounds[i])) {
               atomicOr(error, IR_RASTER_ERROR_RANGE);
               return;
            }
            bounds[i] = fminf(fmaxf(bounds[i], -1048576.f), 1048576.f);
         }
         if ((int)x < (int)bounds[0] || (int)y < (int)bounds[1] ||
             (int)x > (int)bounds[2] || (int)y > (int)bounds[3])
            draw_live = false;
      }

      bool late_tests = state.needs_quads || state.depth_output ||
                        state.alpha_enable || (stencil_ptr && state.stencil_enable);
      for (unsigned k = 0; k < primitive.count; k++) {
         const ir_setup_triangle &tri = primitive.triangles[k];
         const float *sx = tri.sx, *sy = tri.sy, *sz = tri.sz, *iw = tri.iw;
         unsigned geometric = 0;
         if (draw_live) {
            if (samples == 1 || !state.multisample) {
               if (ir_sample_covered(tri, state.primitive_kind, x * 256 + 128, y * 256 + 128))
                  geometric = all_samples;
            } else {
               for (unsigned sample = 0; sample < samples; sample++) {
                  float2 pos = ir_sample_position(sample);
                  if (ir_sample_covered(tri, state.primitive_kind,
                                        x * 256 + (int)(pos.x * 256),
                                        y * 256 + (int)(pos.y * 256)))
                     geometric |= 1u << sample;
               }
            }
         }
         unsigned coverage = geometric & state.sample_mask;
         bool covered = coverage != 0;
         if (state.needs_quads) {
            if (!(__ballot(covered) & quad))
               continue;
         } else if (!covered) {
            continue;
         }

         float fx = x + .5f, fy = y + .5f;
         float3 bary = ir_pixel_barycentric(tri, state, fx, fy);
         float b0 = bary.x, b1 = bary.y, b2 = bary.z;
         float frag_z = sz[0] + b1 * (sz[1] - sz[0]) + b2 * (sz[2] - sz[0]) +
                        tri.depth_bias;
         float z = ir_quantize_depth(frag_z, state.depth_format);
         if (samples == 1 && !late_tests && depth_ptr &&
             state.depth_test && !ir_depth_compare(z, dst_z[0], state.depth_func))
            continue;

         float reciprocal_w = b0 * iw[0] + b1 * iw[1] + b2 * iw[2];
         bool invalid = covered && (samples == 1 || !state.multisample) &&
            (!isfinite(reciprocal_w) || reciprocal_w <= 0.f);
         if (state.needs_quads ? (__ballot(invalid) & quad) != 0 : invalid) {
            atomicOr(error, IR_RASTER_ERROR_RANGE);
            continue;
         }
         float4 weights = ir_interpolation_weights(tri, bary);
         float3 weight = make_float3(weights.x, weights.y, weights.z);
         float4 centroid = weights;
         if (samples > 1 && coverage != all_samples && coverage) {
            unsigned sample = __ffs((int)coverage) - 1;
            float2 pos = ir_sample_position(sample);
            centroid = ir_interpolation_weights(tri,
               ir_pixel_barycentric(tri, state, x + pos.x, y + pos.y));
         }
         float4 fragment_color = {};
         float fragment_depth = 0.f;
         bool keep = ir_run_fs(cmd.fs, vertices, primitive, state, weight, centroid,
                              make_float4(fx, fy, frag_z, reciprocal_w),
                              (tri.top_left & IR_SETUP_FRONT) != 0, fragment_color, fragment_depth,
                              ubos, resources, ir_draw_id{}, !covered);
         if (!covered || !keep)
            continue;

         if (state.alpha_enable) {
            float alpha = fragment_color.w;
            float ref = state.alpha_ref;
            if (state.alpha_unorm8) {
               alpha = ir_unorm8(alpha);
               ref = ir_unorm8(ref);
            }
            if (!ir_depth_compare(alpha, ref, state.alpha_func))
               continue;
         }
         if (state.alpha_to_coverage && samples > 1) {
            for (unsigned sample = 0; sample < samples; sample++) {
               if (!(fragment_color.w > (float)sample / samples))
                  coverage &= ~(1u << sample);
            }
         }
         if (state.alpha_to_one && samples > 1)
            fragment_color.w = 1.f;
         for (unsigned sample = 0; sample < samples; sample++) {
            if (!(coverage & (1u << sample)))
               continue;
            if (samples > 1 && state.multisample) {
               float2 pos = ir_sample_position(sample);
               float3 b = ir_pixel_barycentric(tri, state, x + pos.x, y + pos.y);
               z = ir_quantize_depth(sz[0] + b.y * (sz[1] - sz[0]) +
                                     b.z * (sz[2] - sz[0]) + tri.depth_bias,
                                     state.depth_format);
            }
            if (state.depth_output)
               z = ir_quantize_depth(fragment_depth,
                                     state.depth_format);
            bool depth_pass = !depth_ptr || !state.depth_test ||
                              ir_depth_compare(z, dst_z[sample], state.depth_func);
            if (stencil_ptr && state.stencil_enable) {
               unsigned face = (tri.top_left & IR_SETUP_FRONT) ? 0 : 1;
               const ir_stencil_state &stencil = state.stencil[face];
               bool stencil_pass = ir_depth_compare(stencil.ref & stencil.value_mask,
                                                   dst_stencil[sample] & stencil.value_mask,
                                                   stencil.func);
               unsigned op = !stencil_pass ? stencil.fail_op :
                             depth_pass ? stencil.zpass_op : stencil.zfail_op;
               dst_stencil[sample] = ir_stencil_op(dst_stencil[sample], op, stencil);
               stencil_dirty |= 1u << sample;
               if (!stencil_pass)
                  continue;
            }
            if ((late_tests || samples > 1) && !depth_pass)
               continue;

            if (color_ptr) {
               float4 source = fragment_color;
               if (state.blend_enable && !state.logicop_enable)
                  source = ir_blend_color(source, dst[sample], state);
               unsigned value = ir_pack_color(source, state.color_format);
               if (state.logicop_enable)
                  value = ir_logicop(value, dst[sample], state.logicop_func);
               unsigned mask =
                   ir_color_write_mask(state.color_mask, state.color_format);
               dst[sample] = (dst[sample] & ~mask) | (value & mask);
               color_dirty |= 1u << sample;
            }
            if (depth_ptr && state.depth_test && state.depth_write) {
               dst_z[sample] = z;
               depth_dirty |= 1u << sample;
            }
         }
      }
   }

   for (unsigned sample = 0; sample < samples; sample++) {
      if (color_ptr && (color_dirty & (1u << sample))) {
         if (color16)
            ((unsigned short *)color_ptr)[sample] = dst[sample];
         else {
            if (state.color_format == IR_COLOR_RGBX8 || state.color_format == IR_COLOR_BGRX8)
               dst[sample] |= 0xff000000u;
            ((unsigned *)color_ptr)[sample] = dst[sample];
         }
      }
      if (depth_ptr && (depth_dirty & (1u << sample)))
         ir_store_depth(depth_ptr + sample * ir_depth_bytes(state.depth_format),
                        state.depth_format, dst_z[sample]);
      if (stencil_ptr && (stencil_dirty & (1u << sample)))
         stencil_ptr[sample * state.stencil_bytes] = dst_stencil[sample];
   }
}
