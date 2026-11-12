/* Keep intermediate rounding stable across setup/raster kernel boundaries. */
#pragma clang fp contract(off)

__device__ bool
ir_depth_compare(float a, float b, unsigned func)
{
   switch (func) {
   case IR_FUNC_NEVER:
      return false;
   case IR_FUNC_LESS:
      return a < b;
   case IR_FUNC_EQUAL:
      return a == b;
   case IR_FUNC_LEQUAL:
      return a <= b;
   case IR_FUNC_GREATER:
      return a > b;
   case IR_FUNC_NOTEQUAL:
      return a != b;
   case IR_FUNC_GEQUAL:
      return a >= b;
   case IR_FUNC_ALWAYS:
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
      return __fdiv_rn((float)__double2uint_rn((double)z * 16777215.0), 16777215.f);
   if (fmt == 3)
      return __fdiv_rn((float)__float2uint_rn(z * 65535.f), 65535.f);
   return z;
}

/* Depth clamp follows fragment depth export and polygon offset. Its bounds
 * come from the selected viewport, including reversed depth ranges.
 */
__device__ float
ir_fragment_depth(float z, const ir_raster_state &state,
                  const ir_viewport_state &viewport)
{
   if (state.depth_clamp) {
      float a = viewport.translate[2] - (state.clip_halfz ? 0.f : viewport.scale[2]);
      float b = viewport.translate[2] + viewport.scale[2];
      z = fminf(fmaxf(z, fminf(a, b)), fmaxf(a, b));
   }
   return ir_quantize_depth(z, state.depth_format);
}

static __device__ __forceinline__ float
ir_triangle_depth(const ir_setup_triangle &tri, float3 bary)
{
   return tri.sz[0] + bary.y * (tri.sz[1] - tri.sz[0]) +
      bary.z * (tri.sz[2] - tri.sz[0]) + tri.depth_bias;
}

#if IR_DEPTH_BOUNDS
static __device__ bool
ir_depth_bounds_pass(float stored_z, const ir_raster_state &state)
{
   return stored_z >= state.depth_bounds_min && stored_z <= state.depth_bounds_max;
}

#endif

__device__ void
ir_store_depth(unsigned char *p, unsigned fmt, float z)
{
   if (fmt == 1) {
      unsigned old = *(unsigned *)p;
      unsigned z24 = __double2uint_rn((double)z * 16777215.0) & 0xffffffu;
      *(unsigned *)p = (old & 0xff000000u) | z24;
   } else if (fmt == 2 || fmt == 4) {
      *(float *)p = z;
   } else {
      *(unsigned short *)p = (unsigned short)__float2uint_rn(z * 65535.f);
   }
}

/* Raw storage keeps masked channels and half rounding exact between draws. */
struct ir_color_value {
   unsigned words[4];
};

static __device__ ir_color_value
ir_color_load(const unsigned char *p, unsigned bytes)
{
   ir_color_value value = {};
   if (bytes == 1)
      value.words[0] = *p;
   else if (bytes == 2)
      value.words[0] = *(const unsigned short *)p;
   else if (bytes % 4 == 0)
      for (unsigned w = 0; w < bytes / 4; w++)
         value.words[w] = ((const unsigned *)p)[w];
   else
      for (unsigned b = 0; b < bytes; b++)
         value.words[b / 4] |= (unsigned)p[b] << (8 * (b % 4));
   return value;
}

static __device__ void
ir_color_store(unsigned char *p, unsigned bytes, ir_color_value value)
{
   if (bytes == 1)
      *p = value.words[0];
   else if (bytes == 2)
      *(unsigned short *)p = value.words[0];
   else if (bytes % 4 == 0)
      for (unsigned w = 0; w < bytes / 4; w++)
         ((unsigned *)p)[w] = value.words[w];
   else
      for (unsigned b = 0; b < bytes; b++)
         p[b] = value.words[b / 4] >> (8 * (b % 4));
}

static __device__ float4
ir_color_decode(ir_color_value value, const ir_color_state &target)
{
   if (target.format >= IR_FORMAT_R11G11B10F && target.format <= IR_FORMAT_PACKED_LAST)
      return ir_packed_decode(value.words[0], target.format);
   if (target.format & IR_TEXTURE_BUFFER)
      return ir_plain_decode((const unsigned char *)value.words, target.format);
   return ir_unpack_color(value.words[0], target.format);
}

/* IR_BLENDFACTOR_* values have a common inversion bit (0x10). */
__device__ float
ir_blend_factor(unsigned factor, unsigned c, const float src[4],
                 const float dst[4], const float constant[4], const float src1[4])
{
   float value;
   switch (factor & ~IR_BLENDFACTOR_INVERT_BIT) {
   case IR_BLENDFACTOR_ONE: value = 1.f; break;
   case IR_BLENDFACTOR_SRC_COLOR: value = src[c]; break;
   case IR_BLENDFACTOR_SRC_ALPHA: value = src[3]; break;
   case IR_BLENDFACTOR_DST_ALPHA: value = dst[3]; break;
   case IR_BLENDFACTOR_DST_COLOR: value = dst[c]; break;
   case IR_BLENDFACTOR_SRC_ALPHA_SATURATE:
      value = c == 3 ? 1.f : fminf(src[3], 1.f - dst[3]);
      break;
   case IR_BLENDFACTOR_CONST_COLOR: value = constant[c]; break;
   case IR_BLENDFACTOR_CONST_ALPHA: value = constant[3]; break;
   case IR_BLENDFACTOR_SRC1_COLOR: value = src1[c]; break;
   default: value = src1[3]; break;                     /* SRC1_ALPHA */
   }
   return (factor & IR_BLENDFACTOR_INVERT_BIT) ? 1.f - value : value;
}

__device__ float4
ir_blend_color(float4 source, float4 secondary, ir_color_value raw_dest, const ir_color_state &target,
               const float constant[4])
{
   float4 dest = ir_color_decode(raw_dest, target);
   if (target.srgb)
      dest = target.format <= IR_TEXTURE_BGRX8 ?
         ir_srgb8_decode(raw_dest.words[0], target.format, dest.w) : ir_srgb_decode(dest);
   float src[4] = {source.x, source.y, source.z, source.w};
   float dst[4] = {dest.x, dest.y, dest.z, dest.w};
   float src1[4] = {secondary.x, secondary.y, secondary.z, secondary.w};
   float out[4], blend_constant[4];
   for (unsigned c = 0; c < 4; c++) {
      bool floating = ((target.format & IR_TEXTURE_BUFFER) &&
                       (target.format & IR_TEXTURE_BUFFER_TYPE) == IR_TEXTURE_BUFFER_FLOAT) ||
                      target.format == IR_FORMAT_R11G11B10F;
      float low = (target.format & IR_TEXTURE_BUFFER_TYPE) == IR_TEXTURE_BUFFER_SNORM ? -1.f : 0.f;
      blend_constant[c] = floating ? constant[c] : fminf(fmaxf(constant[c], low), 1.f);
      /* Normalized blending clamps the incoming color before applying factors. */
      if (!floating)
         src[c] = fminf(fmaxf(src[c], low), 1.f);
      if (!floating)
         src1[c] = fminf(fmaxf(src1[c], low), 1.f);
   }
#if IR_ADVANCED_BLEND
   if (target.advanced_blend) {
      float4 result = ir_advanced_blend(target.advanced_blend,
         make_float4(src[0], src[1], src[2], src[3]), dest);
      if (target.advanced_blend_clamp)
         result = make_float4(fminf(fmaxf(result.x, 0.f), 1.f), fminf(fmaxf(result.y, 0.f), 1.f),
                              fminf(fmaxf(result.z, 0.f), 1.f), fminf(fmaxf(result.w, 0.f), 1.f));
      return result;
   }
#endif
   for (unsigned c = 0; c < 4; c++) {
      unsigned i = c == 3;
      switch (target.blend_func[i]) {
      case IR_BLEND_MIN: out[c] = fminf(src[c], dst[c]); break;
      case IR_BLEND_MAX: out[c] = fmaxf(src[c], dst[c]); break;
      default: {
         float s = target.blend_src[i] == IR_BLENDFACTOR_ZERO ? 0.f :
            src[c] * ir_blend_factor(target.blend_src[i], c, src, dst, blend_constant, src1);
         float d = target.blend_dst[i] == IR_BLENDFACTOR_ZERO ? 0.f :
            dst[c] * ir_blend_factor(target.blend_dst[i], c, src, dst, blend_constant, src1);
         out[c] = target.blend_func[i] == IR_BLEND_SUBTRACT ? s - d :  /* SUBTRACT */
                  target.blend_func[i] == IR_BLEND_REVERSE_SUBTRACT ? d - s :  /* REVERSE_SUBTRACT */
                                             s + d; /* ADD */
         break;
      }
      }
   }
   return make_float4(out[0], out[1], out[2], out[3]);
}

/* IR_LOGICOP_* values, not the GL API enum values. */
__device__ unsigned
ir_logicop(unsigned src, unsigned dst, unsigned op)
{
   switch (op) {
   case IR_LOGICOP_CLEAR: return 0;
   case IR_LOGICOP_NOR: return ~(src | dst);
   case IR_LOGICOP_AND_INVERTED: return ~src & dst;
   case IR_LOGICOP_COPY_INVERTED: return ~src;
   case IR_LOGICOP_AND_REVERSE: return src & ~dst;
   case IR_LOGICOP_INVERT: return ~dst;
   case IR_LOGICOP_XOR: return src ^ dst;
   case IR_LOGICOP_NAND: return ~(src & dst);
   case IR_LOGICOP_AND: return src & dst;
   case IR_LOGICOP_EQUIV: return ~(src ^ dst);
   case IR_LOGICOP_NOOP: return dst;
   case IR_LOGICOP_OR_INVERTED: return ~src | dst;
   case IR_LOGICOP_COPY: return src;
   case IR_LOGICOP_OR_REVERSE: return src | ~dst;
   case IR_LOGICOP_OR: return src | dst;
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
   case IR_STENCIL_OP_KEEP: value = old; break;
   case IR_STENCIL_OP_ZERO: value = 0; break;
   case IR_STENCIL_OP_REPLACE: value = state.ref; break;
   case IR_STENCIL_OP_INCR: value = min(old + 1, 255u); break;
   case IR_STENCIL_OP_DECR: value = old ? old - 1 : 0; break;
   case IR_STENCIL_OP_INCR_WRAP: value = (old + 1) & 255u; break;
   case IR_STENCIL_OP_DECR_WRAP: value = (old - 1) & 255u; break;
   default: value = old ^ 255u; break;              /* INVERT */
   }
   return (old & ~state.write_mask) | (value & state.write_mask);
}

static __device__ bool
ir_target_logicop_enabled(const ir_raster_state &state, const ir_color_state &target)
{
   return state.logicop_enable &&
          !((state.logicop_enable & IR_LOGICOP_DISABLE_SRGB) && target.srgb);
}

/* Full opaque writes have no dependency on the previous attachment value.
 * Keep admission outside the generic blend/codec call so its callee-save live
 * set and destination load are absent on the common path. No application or
 * submit-pattern assumptions: partial masks, sRGB, blend and logic ops retain
 * the original implementation. */
#ifndef IR_OPAQUE_COLOR_WRITE
#define IR_OPAQUE_COLOR_WRITE 1
#endif
static __device__ __forceinline__ bool
ir_color_opaque(const ir_color_state &target, const ir_raster_state &state)
{
   bool rgba8 = target.format <= IR_COLOR_BGRX8 && target.bytes == 4;
   bool floating = (target.format & IR_TEXTURE_BUFFER) &&
      (target.format & IR_TEXTURE_BUFFER_TYPE) == IR_TEXTURE_BUFFER_FLOAT &&
      (target.format & 7u) == 4 && ((target.format >> 4) & 7u) == 4 &&
      target.bytes == 16;
   return IR_OPAQUE_COLOR_WRITE && !target.blend_enable && !target.srgb &&
      !ir_target_logicop_enabled(state, target) && (target.mask & 15u) == 15u &&
      (rgba8 || floating);
}

static __device__ __forceinline__ ir_color_value
ir_color_write_opaque(float4 source, unsigned format)
{
   ir_color_value value = {};
   if (format & IR_TEXTURE_BUFFER) {
      source = ir_plain_order(source, format);
      value.words[0] = __float_as_uint(source.x);
      value.words[1] = __float_as_uint(source.y);
      value.words[2] = __float_as_uint(source.z);
      value.words[3] = __float_as_uint(source.w);
   } else {
      value.words[0] = ir_pack_color(source, format);
   }
   return value;
}

static __device__ ir_color_value
ir_color_write(float4 source, float4 secondary, ir_color_value dest, const ir_color_state &target,
               const ir_raster_state &state)
{
   const bool logicop = ir_target_logicop_enabled(state, target);
   if ((target.format == IR_FORMAT_RGB10A2UI || target.format == IR_FORMAT_BGR10A2UI)) {
      unsigned value = ir_packed_encode(source, target.format);
      if (logicop)
         value = ir_logicop(value, dest.words[0], state.logicop_func);
      unsigned mask = ir_packed_mask(target.mask, target.format);
      dest.words[0] = (dest.words[0] & ~mask) | (value & mask);
      return dest;
   }
   bool floating = (target.format & IR_TEXTURE_BUFFER) &&
                   (target.format & IR_TEXTURE_BUFFER_TYPE) == IR_TEXTURE_BUFFER_FLOAT;
   if (target.blend_enable && (!logicop || floating ||
                               target.format == IR_FORMAT_R11G11B10F))
      source = ir_blend_color(source, secondary, dest, target,
                              state.blend_color);
   if (target.format == IR_FORMAT_R11G11B10F || (target.format == IR_FORMAT_RGB10A2 || target.format == IR_FORMAT_BGR10A2) || IR_FORMAT_IS_PACKED16(target.format) || target.format == IR_FORMAT_ALPHA8) {
      unsigned value = ir_packed_encode(source, target.format);
      if (logicop && ((target.format == IR_FORMAT_RGB10A2 || target.format == IR_FORMAT_BGR10A2) || IR_FORMAT_IS_PACKED16(target.format)))
         value = ir_logicop(value, dest.words[0], state.logicop_func);
      unsigned mask = ir_packed_mask(target.mask, target.format);
      dest.words[0] = (dest.words[0] & ~mask) | (value & mask);
   } else if (target.format & IR_TEXTURE_BUFFER) {
      unsigned bytes = target.format & 7u, bits = bytes * 8;
      unsigned components = (target.format >> 4) & 7u;
      source = ir_plain_order(source, target.format);
      unsigned write_mask = ir_plain_mask(target.mask, target.format);
      float channels[4] = {source.x, source.y, source.z, source.w};
      for (unsigned c = 0; c < components; c++) {
         if (!(write_mask & (1u << c)))
            continue;
         unsigned word = c * bytes / 4, shift = (c * bytes % 4) * 8;
         unsigned mask = bits == 32 ? ~0u : (1u << bits) - 1u;
         unsigned value = ir_plain_channel_encode(channels[c], target.format);
         if (logicop && !floating)
            value = ir_logicop(value, dest.words[word] >> shift, state.logicop_func);
         dest.words[word] = (dest.words[word] & ~(mask << shift)) | ((value & mask) << shift);
      }
   } else {
      if (target.srgb)
         source = ir_srgb_encode(source);
      unsigned value = ir_pack_color(source, target.format);
      if (logicop)
         value = ir_logicop(value, dest.words[0], state.logicop_func);
      unsigned mask = ir_color_write_mask(target.mask, target.format);
      dest.words[0] = (dest.words[0] & ~mask) | (value & mask);
   }
   return dest;
}

__device__ bool
ir_state_valid(const ir_raster_state &state)
{
   if (state.position_slot >= 64 || state.nr_cbufs > IR_MAX_RENDER_TARGETS ||
       state.depth_format > 4 || state.depth_func > 7 ||
       state.depth_output > 64 ||
       state.face_slot >= IR_RASTER_SLOTS ||
       (state.sample_count != 1 && state.sample_count != 2 && state.sample_count != 4 && state.sample_count != 8) || state.alpha_func > 7 || (state.logicop_enable && state.logicop_func > 15) ||
       (state.stencil_bytes && state.stencil_bytes != 1 &&
        state.stencil_bytes != 4 && state.stencil_bytes != 8))
      return false;

   for (unsigned rt = 0; rt < state.nr_cbufs; rt++) {
      if (state.cbufs[rt].format > IR_COLOR_B5G5R5A1 &&
          !IR_TEXTURE_IS_INTEGER(state.cbufs[rt].format) &&
          !(state.cbufs[rt].format & IR_TEXTURE_BUFFER) &&
          state.cbufs[rt].format != IR_FORMAT_R11G11B10F &&
          state.cbufs[rt].format != IR_FORMAT_RGB10A2 &&
          state.cbufs[rt].format != IR_FORMAT_BGR10A2 &&
          !IR_FORMAT_IS_PACKED16(state.cbufs[rt].format) &&
          state.cbufs[rt].format != IR_FORMAT_ALPHA8)
         return false;
   }
   for (unsigned face = 0; face < 2; face++) {
      const ir_stencil_state &stencil = state.stencil[face];
      if (stencil.func > 7 || stencil.fail_op > 7 || stencil.zfail_op > 7 ||
          stencil.zpass_op > 7 || stencil.ref > 255 ||
          stencil.value_mask > 255 || stencil.write_mask > 255)
         return false;
   }
   unsigned long long active = state.active_inputs[0] |
      ((unsigned long long)state.active_inputs[1] << 32);
   while (active) {
      unsigned slot = __ffsll(active) - 1;
      active &= active - 1;
      if (state.interpolation[slot] > IR_RASTER_INTERP_LINEAR)
         return false;
   }
   return true;
}

/* Color planes are sized to each attachment; only one pixel is materialized. */
static __device__ unsigned
ir_tile_color_offset(const ir_raster_state &state, unsigned target)
{
   unsigned words = 0;
   for (unsigned rt = 0; rt < target; rt++)
      words += max((state.cbufs[rt].bytes + 3) / 4, 1u);
   return words;
}

static __device__ ir_color_value
ir_tile_color_load(const unsigned *tile, unsigned offset, unsigned sample,
                   unsigned bytes, unsigned samples)
{
   ir_color_value value = {};
   unsigned words = max((bytes + 3) / 4, 1u);
   for (unsigned w = 0; w < words; w++)
      value.words[w] = tile[(offset * samples + sample * words + w) * blockDim.x];
   return value;
}

static __device__ void
ir_tile_color_store(unsigned *tile, unsigned offset, unsigned sample, unsigned bytes,
                    unsigned samples, ir_color_value value)
{
   unsigned words = max((bytes + 3) / 4, 1u);
   for (unsigned w = 0; w < words; w++)
      tile[(offset * samples + sample * words + w) * blockDim.x] = value.words[w];
}

static __device__ unsigned char *
ir_color_pointer(const ir_color_state &color, unsigned x, unsigned y, unsigned samples,
                 bool live, unsigned layer)
{
   return live && color.address && layer < color.layers ?
      (unsigned char *)color.address + (size_t)layer * color.layer_stride +
      y * (size_t)color.stride + (size_t)x * samples * color.bytes : nullptr;
}

/* Conservative 2x2 hierarchical Z: all four lanes remain active on a miss.
 * Bounds use the exact quantized per-lane depths, avoiding plane-rounding errors.
 */
static __device__ bool
ir_quad_depth_reject(float source, float dest, bool covered, unsigned func)
{
   bool less = func == 1 || func == 3;
   if (!less && func != 4 && func != 6)
      return false;
   float lo = covered ? (less ? source : dest) : __builtin_inff();
   float hi = covered ? (less ? dest : source) : -__builtin_inff();
   for (unsigned mask = 1; mask <= 16; mask *= 16) {
      lo = fminf(lo, __shfl_xor(lo, mask));
      hi = fmaxf(hi, __shfl_xor(hi, mask));
   }
   return (func == 1 || func == 4) ? lo >= hi : lo > hi;
}

/* Conservative: false only when no triangle can cover a sample in the tile. */
template<bool Compact = false>
static __device__ __forceinline__ bool
ir_raster_candidate(const ir_bins &bins, const ir_primitive *primitives,
                    const ir_epoch_command *commands, unsigned t, unsigned layer,
                    unsigned tx, unsigned ty, unsigned th, unsigned tile_x, unsigned tile_y,
                    const unsigned *ids = nullptr)
{
   /* Fine/large-list merge lanes may carry the ~0u end sentinel. Keep the
    * address safe even when the compiler predicates/speculates this helper
    * across the caller's `take &&` guard.
    */
   bool valid = t >= bins.first && t - bins.first < bins.count;
   unsigned relative = valid ? t - bins.first : 0;
   const ir_bin_bounds &bounds = bins.bounds[relative];
   if (!valid || bounds.layer != layer || !ir_bin_contains(bounds, tile_x, tile_y))
      return false;
   const ir_primitive &primitive = primitives[ir_bin_original_id<Compact>(ids, t)];
   const ir_epoch_command &cmd = commands[primitive.command];
   if (cmd.clear || primitive.raster_kind != IR_PRIMITIVE_TRIANGLE)
      return true;
   bool ms = cmd.state.sample_count > 1 && cmd.state.multisample;
   unsigned samples = ms ? cmd.state.sample_count : 1;
   const float eps = 1.f / 64.f;
   for (unsigned k = 0; k < primitive.count; k++) {
      const ir_setup_triangle &tri = primitive.triangles[k];
      float minx = fminf(fminf(tri.sx[0], tri.sx[1]), tri.sx[2]) - eps - tx;
      float maxx = fmaxf(fmaxf(tri.sx[0], tri.sx[1]), tri.sx[2]) + eps - tx;
      float miny = fminf(fminf(tri.sy[0], tri.sy[1]), tri.sy[2]) - eps - ty;
      float maxy = fmaxf(fmaxf(tri.sy[0], tri.sy[1]), tri.sy[2]) + eps - ty;
      if (!(maxx >= 0.f && maxy >= 0.f && minx < 16.f && miny < (float)th))
         continue;
      for (unsigned s = 0; s < samples; s++) {
         float2 pos = ms ? ir_sample_position(s, samples, cmd.state) : make_float2(.5f, .5f);
         float x0 = fmaxf(ceilf(minx - pos.x), 0.f), x1 = fminf(floorf(maxx - pos.x), 15.f);
         float y0 = fmaxf(ceilf(miny - pos.y), 0.f), y1 = fminf(floorf(maxy - pos.y), (float)th - 1.f);
         if (x0 <= x1 && y0 <= y1)
            return true;
      }
   }
   return false;
}

/* Per-candidate data for skipping triangles that cannot change the tile.
 * The test is conservative: coverage uses the exact fixed-point edges, and
 * depth rejection only compares a bound below every covered sample's depth. */
struct ir_fast_tri {
   long long constant[3];
   int ex[3], ey[3];
   float zmin;
   unsigned flags; /* 1 usable, 2 depth/stencil reject, 4 stencil, 8..32 edges inclusive,
                     64 multisample, 128 writes depth or stencil, 256 shares passes,
                     512 needs quads */
   unsigned depth_func, stencil_func, stencil_ref, stencil_mask, command;
};

static __device__ void
ir_fast_fill(ir_fast_tri &f, const ir_primitive *primitives, const ir_epoch_command *commands,
             unsigned t, bool has_depth)
{
   const ir_primitive &primitive = primitives[t];
   const ir_epoch_command &cmd = commands[primitive.command];
   f.flags = 0;
   if (cmd.clear || primitive.raster_kind != IR_PRIMITIVE_TRIANGLE || primitive.count != 1)
      return;
   const ir_raster_state &state = cmd.state;
   if (state.width > 32768 || state.height > 32768)
      return;
   const ir_setup_triangle &tri = primitive.triangles[0];
   unsigned flags = 1;
   for (unsigned j = 0; j < 3; j++) {
      f.constant[j] = tri.edges[j].constant;
      f.ex[j] = tri.edges[j].x;
      f.ey[j] = tri.edges[j].y;
      if (tri.top_left & (1u << j))
         flags |= 8u << j;
   }
   const ir_stencil_state &stencil = state.stencil[(tri.top_left & IR_SETUP_FRONT) ? 0 : 1];
   bool stencil_test = state.stencil_bytes && state.stencil_enable;
   bool reject = has_depth && !state.early_fragment_tests && !state.writes_memory &&
                 !state.depth_output && !(state.per_sample && state.multisample) &&
                 !state.depth_clamp &&
#if IR_DEPTH_BOUNDS
                 !(state.clip_plane_enable & IR_DEPTH_BOUNDS_ENABLE) &&
#endif
                 (!stencil_test || (!stencil.fail_op && !stencil.zfail_op)) &&
                 (!state.depth_test || state.depth_func == 1 || state.depth_func == 3);
   if (reject) {
      float lo = fminf(fminf(tri.sz[0], tri.sz[1]), tri.sz[2]);
      float hi = fmaxf(fmaxf(tri.sz[0], tri.sz[1]), tri.sz[2]);
      float ex = fmaxf(fmaxf(tri.sx[0], tri.sx[1]), tri.sx[2]) - fminf(fminf(tri.sx[0], tri.sx[1]), tri.sx[2]);
      float ey = fmaxf(fmaxf(tri.sy[0], tri.sy[1]), tri.sy[2]) - fminf(fminf(tri.sy[0], tri.sy[1]), tri.sy[2]);
      float area = fabsf(tri.denom);
      float ratio = area > 0.f ? (ex + 1.f) * (ey + 1.f) / area : __builtin_inff();
      /* Barycentric rounding grows with the sliver ratio; keep a wide margin. */
      float margin = 1e-6f + (hi - lo + fabsf(lo) + 1e-3f) * 1e-5f * fmaxf(ratio, 1.f);
      f.zmin = lo + tri.depth_bias - margin;
      if (isfinite(f.zmin) && isfinite(margin))
         flags |= 2;
   }
   f.depth_func = state.depth_test ? state.depth_func : 7;
   if (stencil_test) {
      flags |= 4;
      f.stencil_func = stencil.func;
      f.stencil_ref = stencil.ref & stencil.value_mask;
      f.stencil_mask = stencil.value_mask;
   }
   if (state.sample_count > 1 && state.multisample)
      flags |= 64;
   if ((state.depth_test && state.depth_write) || stencil_test)
      flags |= 128;
   /* Such fragments only touch their own pixel, and the depth rejection above
    * only grows stronger as LESS/LEQUAL writes lower the tile's depth. */
   if (!state.writes_memory && !stencil_test)
      flags |= 256;
   if (state.needs_quads)
      flags |= 512;
   f.command = primitive.command;
   f.flags = flags;
}

/* True when this lane has a sample that the full path could still write.
 * covered_out receives the exact geometric sample mask. */
static __device__ bool
ir_fast_live(const ir_fast_tri &f, unsigned x, unsigned y, unsigned samples, bool ms,
             const float *dst_z, const unsigned *dst_stencil, bool has_depth,
             unsigned &covered_out, const ir_raster_state &state)
{
   bool any = false;
   covered_out = 0;
   for (unsigned sample = 0; sample < samples; sample++) {
      float2 pos = ms ? ir_sample_position(sample, samples, state) : make_float2(.5f, .5f);
      int sx = x * 256 + (int)(pos.x * 256), sy = y * 256 + (int)(pos.y * 256);
      bool covered = true;
      for (unsigned j = 0; j < 3; j++) {
         long long value = (long long)f.ex[j] * sx + (long long)f.ey[j] * sy + f.constant[j];
         covered &= value > 0 || (value == 0 && (f.flags & (8u << j)));
      }
      if (!covered)
         continue;
      covered_out |= 1u << sample;
      if (!(f.flags & 2)) {
         any = true;
         continue;
      }
      bool pass = !has_depth || f.depth_func == 7 || dst_z[sample * blockDim.x] >= f.zmin;
      if (pass && (f.flags & 4))
         pass = ir_depth_compare(f.stencil_ref, dst_stencil[sample * blockDim.x] & f.stencil_mask,
                                 f.stencil_func);
      any |= pass;
   }
   return any;
}

/* Lanes a candidate occupies in one pass; derivative quads move together. */
static __device__ unsigned long long
ir_pass_lanes(unsigned long long hits, unsigned flags)
{
   if (!(flags & 512))
      return hits;
   hits |= ((hits & 0x5555555555555555ull) << 1) | ((hits >> 1) & 0x5555555555555555ull);
   return hits | ((hits & 0x0000ffff0000ffffull) << 16) | ((hits >> 16) & 0x0000ffff0000ffffull);
}

template<unsigned MaxThreads, bool Statistics, bool Compact = false>
__device__ __forceinline__ void
ir_raster_execute_counted(const unsigned char *arena, const unsigned char *scratch,
                 const ir_epoch_command *commands, const ir_primitive *primitives,
                 ir_bins initial_bins, unsigned char *depth,
                 const ir_raster_state &initial_state, unsigned *error, unsigned layer,
                 const typename ir_bin_policy<Compact>::Plane *planes, unsigned range_count,
                 unsigned tile_x, unsigned tile_y)
{
   using Policy = ir_bin_policy<Compact>;
   /* Each frameplane owns distinct attachment slices. Bins remain spatial and
    * stable; their flat layer key selects the primitives consumed by this tile.
    * Missing slices in valid mismatched-count layered FBOs have no storage.
    */
   depth = depth && layer < initial_state.depth_layers ?
      depth + (size_t)layer * initial_state.depth_layer_stride : nullptr;
   const ir_raster_state &state = initial_state;
   unsigned x = tile_x * 16 + threadIdx.x % 16;
   unsigned y = tile_y * initial_bins.tile_height + threadIdx.x / 16;
   bool live = x < state.width && y < state.height;
   unsigned lane = threadIdx.x & (IR_WAVE_SIZE - 1u);
   const unsigned long long wave_lanes = __ballot(true);
   unsigned long long quad = 0x30003ull << (lane & ~17u);

   if (!ir_state_valid(state)) {
      atomicOr(error, IR_RASTER_ERROR_STATE);
      return;
   }

   /* A tile with no candidates in any resident range cannot touch storage.
    * Large primitives and clears live in the separate coarse list. */
   bool empty = true;
   for (unsigned range = 0; range < range_count; range++) {
      const ir_bins &bins = Policy::bins(planes[range]);
      unsigned tile = tile_y * bins.tiles_x + tile_x;
      unsigned regions = bins.regions_x * bins.regions_y;
      if (bins.sparse && !Policy::parent(planes[range]).active_region_marks[
             (tile_y / 8) * bins.regions_x + tile_x / 8])
         continue;
      size_t tile_slot = bins.sparse ? (size_t)tile * 2 : tile;
      if (bins.tiles[tile_slot] != bins.tiles[tile_slot + 1] ||
          bins.offsets[regions * bins.chunks] != bins.offsets[(regions + 1) * bins.chunks]) {
         empty = false;
         break;
      }
   }
   if (empty)
      return;

   unsigned samples = state.sample_count;
   unsigned long long fs_count = 0;
   unsigned all_samples = (1u << samples) - 1;
   extern __shared__ unsigned tile_storage[];
   unsigned *dst = tile_storage + threadIdx.x;
   float *dst_z = (float *)(tile_storage +
      ir_tile_color_offset(state, state.nr_cbufs) * samples * blockDim.x) + threadIdx.x;
   unsigned *dst_stencil = (unsigned *)(dst_z + samples * blockDim.x);
   unsigned *color_dirty = dst_stencil + samples * blockDim.x;
   for (unsigned rt = 0; rt < state.nr_cbufs; rt++) {
      const ir_color_state &color = state.cbufs[rt];
      color_dirty[rt * blockDim.x] = 0;
      unsigned char *ptr = ir_color_pointer(color, x, y, samples, live, layer);
      if (ptr) {
         unsigned offset = ir_tile_color_offset(state, rt);
         for (unsigned sample = 0; sample < samples; sample++)
            ir_tile_color_store(dst, offset, sample, color.bytes, samples,
                                ir_color_load(ptr + sample * color.bytes, color.bytes));
      }
   }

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
   unsigned depth_dirty = 0, stencil_dirty = 0;
   for (unsigned sample = 0; sample < samples; sample++) {
      dst_z[sample * blockDim.x] = depth_ptr ? ir_load_depth(depth_ptr + sample * ir_depth_bytes(state.depth_format),
                                               state.depth_format) : 1.f;
      dst_stencil[sample * blockDim.x] = stencil_ptr ? stencil_ptr[sample * state.stencil_bytes] : 0;
   }

   if (*error)
      return;
   /* Ranges are contiguous immutable descriptors from one epoch. Tile state
    * remains resident while their individually stable bins run in range order.
    */
   unsigned rgbx_targets = 0;
   for (unsigned rt = 0; rt < state.nr_cbufs; rt++)
      if (state.cbufs[rt].format == IR_COLOR_RGBX8 || state.cbufs[rt].format == IR_COLOR_BGRX8)
         rgbx_targets |= 1u << rt;
   const typename Policy::Plane *range_plane = planes;
   unsigned remaining_ranges = range_count;
   ir_bins bins = initial_bins;
   do {
   unsigned tile = tile_y * bins.tiles_x + tile_x;
   bool region_live = !bins.sparse || Policy::parent(*range_plane).active_region_marks[
      (tile_y / 8) * bins.regions_x + tile_x / 8];
   size_t tile_slot = bins.sparse ? (size_t)tile * 2 : tile;
   unsigned long long at = region_live ? bins.tiles[tile_slot] : 0;
   unsigned long long end = region_live ? bins.tiles[tile_slot + 1] : 0;
   unsigned regions = bins.regions_x * bins.regions_y;
   unsigned long long large = bins.offsets[regions * bins.chunks];
   unsigned long long large_end = bins.offsets[(regions + 1) * bins.chunks];
   unsigned long long passed_samples = 0;
   unsigned long long *occlusion = nullptr;
   /* Each native wave merges and filters its candidates against its own rows,
    * then runs survivors in primitive order; waves of a tall tile proceed
    * independently. */
   __shared__ ir_fast_tri fast_storage[(MaxThreads + IR_WAVE_SIZE - 1) / IR_WAVE_SIZE][IR_WAVE_SIZE];
   ir_fast_tri *fast = fast_storage[threadIdx.x / IR_WAVE_SIZE];
   unsigned wave_row = (threadIdx.x & ~(IR_WAVE_SIZE - 1u)) / 16;
   unsigned wave_rows = min(IR_WAVE_SIZE / 16u, bins.tile_height - min(wave_row, bins.tile_height));
   unsigned long long pending = 0;
   unsigned candidate = 0;
   while (true) {
      if (!pending) {
         if ((__ballot(at >= end && large >= large_end) & wave_lanes) == wave_lanes)
            break;
         unsigned b = large < large_end ? bins.coarse[large] : ~0u;
         unsigned long long index = at + lane;
         candidate = index < end ? bins.fine[index] : ~0u;
         unsigned long long fine_mask = __ballot(candidate < b) & wave_lanes;
         bool take = candidate < b;
         if (fine_mask) {
            at += __popcll(fine_mask);
         } else {
            candidate = b;
            take = lane == 0;
            large++;
         }
         pending = __ballot(take && ir_raster_candidate<Compact>(bins, primitives, commands, candidate, layer,
                                                        tile_x * 16,
                                                        tile_y * bins.tile_height + wave_row,
                                                        wave_rows, tile_x, tile_y, Policy::ids(*range_plane))) & wave_lanes;
         if (pending & (1ull << lane))
            ir_fast_fill(fast[lane], primitives, commands, ir_bin_original_id<Compact>(Policy::ids(*range_plane), candidate),
                         depth && state.depth_format);
         __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
         __builtin_amdgcn_wave_barrier();
         __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
         /* Coverage and conservative depth/stencil of a fast candidate do not
          * depend on earlier candidates' writes unless one of them can write
          * this tile's depth or stencil; prune whole-wave rejections up front
          * while every candidate so far is read-only for the tile's z/s. */
         unsigned long long scan = pending;
         while (scan) {
            unsigned c = __ffsll(scan) - 1;
            scan &= scan - 1;
            const ir_fast_tri &f = fast[c];
            if (!(f.flags & 1))
               break;
            bool ms = samples > 1 && (f.flags & 64);
            unsigned covered = 0;
            bool hit = live && ir_fast_live(f, x, y, ms ? samples : 1, ms,
                                            dst_z, dst_stencil, depth_ptr != nullptr, covered, commands[f.command].state);
            if (!(__ballot(hit) & wave_lanes))
               pending &= ~(1ull << c);
            /* Later tests would need the tile values this candidate may write. */
            else if (f.flags & 128)
               break;
         }
         continue;
      }
      unsigned source = __ffsll(pending) - 1;
      pending &= pending - 1;
      unsigned t = __shfl(candidate, source, IR_WAVE_SIZE);
      unsigned fast_coverage = ~0u;
      if (fast[source].flags & 1) {
         const ir_fast_tri &f = fast[source];
         bool ms = samples > 1 && (f.flags & 64);
         unsigned covered = 0;
         bool hit = live && ir_fast_live(f, x, y, ms ? samples : 1, ms,
                                         dst_z, dst_stencil, depth_ptr != nullptr, covered, commands[f.command].state);
         unsigned long long busy = ir_pass_lanes(__ballot(hit) & wave_lanes, f.flags) & wave_lanes;
         if (!busy)
            continue;
         fast_coverage = live ? (ms ? covered : (covered ? all_samples : 0u)) : 0u;
         /* Fragment distribution (Laine and Karras, 5.4): later triangles of the
          * same draw take lanes this pass leaves idle. A skipped triangle keeps
          * every pixel it covers for a later pass, so each pixel still sees its
          * triangles in primitive order. */
         unsigned long long scan = pending, blocked = 0, idle = wave_lanes & ~__ballot(live);
         while ((f.flags & 256) && scan && (busy | idle) != wave_lanes) {
            unsigned c = __ffsll(scan) - 1;
            scan &= scan - 1;
            const ir_fast_tri &g = fast[c];
            if (!(g.flags & 256))
               break;
            hit = live && ir_fast_live(g, x, y, ms ? samples : 1, ms,
                                       dst_z, dst_stencil, depth_ptr != nullptr, covered, commands[g.command].state);
            unsigned long long lanes = ir_pass_lanes(__ballot(hit) & wave_lanes, g.flags) & wave_lanes;
            unsigned long long touched = __ballot(covered != 0) & wave_lanes;
            if (g.command != f.command || (lanes & busy) || (touched & blocked)) {
               blocked |= touched;
               continue;
            }
            pending &= ~(1ull << c);
            unsigned id = __shfl(candidate, c, IR_WAVE_SIZE);
            if (lanes & (1ull << lane)) {
               t = id;
               fast_coverage = live ? (ms ? covered : (covered ? all_samples : 0u)) : 0u;
            }
            busy |= lanes;
         }
      }
      t = ir_bin_original_id<Compact>(Policy::ids(*range_plane), t);
      const ir_primitive &primitive = primitives[t];
      /* Packed triangles share one draw, so its state stays wave-uniform. */
      const ir_epoch_command &cmd =
         commands[__builtin_amdgcn_readfirstlane(primitive.command)];
      if (cmd.clear) {
         const ir_epoch_clear &c = cmd.c;
         if (live && x >= c.x && x - c.x < c.width &&
             y >= c.y && y - c.y < c.height) {
            for (unsigned sample = 0; sample < samples; sample++) {
               alignas(16) unsigned char value[16] = {};
               if (!c.depth) {
                  ir_color_store(value, c.bytes, ir_tile_color_load(dst,
                     ir_tile_color_offset(state, c.target), sample, c.bytes, samples));
               } else {
                  if (depth_ptr)
                     ir_store_depth(value, state.depth_format, dst_z[sample * blockDim.x]);
                  if (stencil_ptr)
                     value[state.stencil_bytes == 4 ? 3 : state.stencil_bytes == 8 ? 4 : 0] = dst_stencil[sample * blockDim.x];
               }
               for (unsigned b = 0; b < c.bytes; b++)
                  value[b] = (value[b] & ~c.mask[b]) | (c.value[b] & c.mask[b]);
               if (!c.depth) {
                  ir_tile_color_store(dst, ir_tile_color_offset(state, c.target), sample,
                                      c.bytes, samples, ir_color_load(value, c.bytes));
                  color_dirty[c.target * blockDim.x] |= 1u << sample;
               } else {
                  if (depth_ptr) {
                     dst_z[sample * blockDim.x] = ir_load_depth(value, state.depth_format);
                     depth_dirty |= 1u << sample;
                  }
                  if (stencil_ptr) {
                     dst_stencil[sample * blockDim.x] = value[state.stencil_bytes == 4 ? 3 : state.stencil_bytes == 8 ? 4 : 0];
                     stencil_dirty |= 1u << sample;
                  }
               }
            }
         }
         continue;
      }
      /* Setup-generated polygon lines/points override only primitive geometry,
       * not the immutable command descriptor. */
      const ir_raster_state &state = cmd.state;
      unsigned kind = primitive.raster_kind;
      float line_size = kind != state.primitive_kind ?
         state.polygon_line_width : state.primitive_size;
      const float4 *vertices = (const float4 *)(scratch + cmd.output);
      const unsigned char *const *ubos = cmd.device_ubos ?
         (const unsigned char *const *)cmd.device_ubos : (const unsigned char *const *)(arena + cmd.ubos[1]);
      const ir_shader_resources *resources = cmd.resources[1] ?
         (const ir_shader_resources *)(arena + cmd.resources[1]) : nullptr;
      const ir_viewport_state &viewport = ((const ir_viewport_state *)(arena + cmd.viewports))[primitive.viewport];
      bool draw_live = live;
      if (state.polygon_stipple_enable && kind == IR_PRIMITIVE_TRIANGLE &&
          !(state.polygon_stipple[y & 31u] & (0x80000000u >> (x & 31u))))
         draw_live = false;
      if (state.scissor_enable &&
          (x < viewport.minx || y < viewport.miny ||
           x >= viewport.maxx || y >= viewport.maxy))
         draw_live = false;

      if (state.width > 32768 || state.height > 32768) {
         atomicOr(error, IR_RASTER_ERROR_RANGE);
         return;
      }

      /* llvmpipe replaces XY clipping with a viewport scissor for its no-depth
       * guard band.  Preserve its half-pixel rounding, including negative y scale.
       */
      if ((!state.depth_format && !state.stencil_bytes &&
           !(kind == IR_PRIMITIVE_LINE && state.sample_count > 1 && state.multisample)) ||
          (kind != IR_PRIMITIVE_TRIANGLE && state.point_line_tri_clip)) {
         float half_height = fabsf(viewport.scale[1]);
         float x0 = viewport.translate[0] - viewport.scale[0];
         float y0 = viewport.translate[1] - half_height;
         float bounds[4] = {x0 + .499f, y0 + .499f,
                           viewport.scale[0] * 2.f + x0 - .501f,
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

#if IR_DEPTH_BOUNDS
      const bool depth_bounds = (state.clip_plane_enable & IR_DEPTH_BOUNDS_ENABLE) != 0;
#endif
      bool early_reject = depth_ptr && !state.early_fragment_tests && !state.writes_memory &&
                          !state.depth_output && !(state.per_sample && state.multisample);
      bool late_tests = state.writes_memory || state.needs_quads || state.depth_output ||
                        state.alpha_enable || (stencil_ptr && state.stencil_enable)
#if IR_DEPTH_BOUNDS
                        || depth_bounds
#endif
                        ;
      for (unsigned k = 0; k < primitive.count; k++) {
         /* Only stippled line segments change interpolation coordinates.
          * Keep the ordinary setup record immutable instead of copying it
          * into every pixel's private storage. */
         ir_setup_triangle shader_tri;
         bool override_triangle = state.line_stipple_factor &&
            state.line_stipple_pattern != 0xffffu &&
            kind == IR_PRIMITIVE_LINE;
         if (override_triangle)
            shader_tri = primitive.triangles[k];
         const ir_setup_triangle &tri = override_triangle ?
            shader_tri : primitive.triangles[k];
         const float *sx = tri.sx, *sy = tri.sy, *sz = tri.sz, *iw = tri.iw;
         unsigned geometric = 0;
         if (fast_coverage != ~0u) {
            /* Single-triangle records were tested exactly by the fast path. */
            geometric = draw_live ? fast_coverage : 0u;
         } else if (draw_live) {
            if (samples == 1 || !state.multisample ||
                (state.sample_locations && kind == IR_PRIMITIVE_LINE &&
                 !state.line_rectangular && !state.line_smooth)) {
               if (ir_sample_covered(tri, kind, x * 256 + 128, y * 256 + 128))
                  geometric = all_samples;
            } else {
               for (unsigned sample = 0; sample < samples; sample++) {
                  float2 pos = ir_sample_position(sample, samples, state);
                  if (ir_sample_covered(tri, kind,
                                        x * 256 + (int)(pos.x * 256),
                                        y * 256 + (int)(pos.y * 256)))
                     geometric |= 1u << sample;
               }
            }
         }
         float smooth_coverage = 1.f;
         if (draw_live && state.line_stipple_factor && state.line_stipple_pattern != 0xffffu &&
             kind == IR_PRIMITIVE_LINE) {
            geometric = 0;
            if (state.line_smooth) smooth_coverage = 0.f;
            float dx = sx[1] - sx[0], dy = sy[1] - sy[0];
            bool rectangular = state.line_rectangular;
            float length = rectangular ? sqrtf(dx * dx + dy * dy) : fmaxf(fabsf(dx), fabsf(dy));
            if (!(length > 0.f)) continue;
            float distance = rectangular ?
               ((x + .5f - sx[0]) * dx + (y + .5f - sy[0]) * dy) / length :
               fabsf(dx) >= fabsf(dy) ?
               (x + .5f - sx[0]) * (dx < 0 ? -1.f : 1.f) :
               (y + .5f - sy[0]) * (dy < 0 ? -1.f : 1.f);
            int step = (int)floorf(distance);
            int factor = state.line_stipple_factor;
            int phase = tri.stipple_phase;
            /* Mesa stipples before wide-line rasterization. Reuse our ordinary
             * line edge setup for the nearest on-run, including diamond exits.
             * A transition can affect the neighboring major-axis pixel.
             */
            float shader_lo = 0.f, shader_hi = length;
            for (int neighbor = -1; neighbor <= 1; neighbor++) {
               int candidate = step + neighbor;
               if (candidate < 0 || candidate >= (int)tri.stipple_length)
                  continue;
               int bit = (phase + candidate) / factor;
               if (!(state.line_stipple_pattern & (1u << (bit & 15))))
                  continue;
               int begin = bit, end = bit + 1;
               for (unsigned j = 0; j < 15; j++) {
                  if (!(state.line_stipple_pattern & (1u << ((begin - 1) & 15)))) break;
                  begin--;
               }
               for (unsigned j = 0; j < 15; j++) {
                  if (!(state.line_stipple_pattern & (1u << (end & 15)))) break;
                  end++;
               }
               float lo = fmaxf((float)(begin * factor - phase), 0.f);
               float hi = fminf((float)(end * factor - phase), length);
               if (lo >= hi || length == 0.f) continue;
               unsigned previous_geometric = geometric;
               ir_setup_triangle segment = tri;
               segment.sx[0] = sx[0] + dx * (lo / length);
               segment.sy[0] = sy[0] + dy * (lo / length);
               segment.sx[1] = sx[0] + dx * (hi / length);
               segment.sy[1] = sy[0] + dy * (hi / length);
               if (state.line_smooth) {
                  ir_smooth_line_edges(segment, line_size);
                  if (ir_sample_covered(segment, IR_PRIMITIVE_LINE, x * 256 + 128, y * 256 + 128)) {
                     float midpoint = (lo + hi) * .5f;
                     float along = fabsf(distance - midpoint);
                     float perpendicular = fabsf((x + .5f - sx[0]) * dy - (y + .5f - sy[0]) * dx) / length;
                     float side = fminf(fmaxf((line_size + 1.f) * .5f - perpendicular, 0.f), 1.f);
                     float ends = fminf(fmaxf((hi - lo + 1.f) * .5f - along, 0.f), 1.f);
                     float coverage = side * fminf(ends, hi - lo);
                     if (coverage > smooth_coverage) {
                        smooth_coverage = coverage;
                        shader_lo = lo; shader_hi = hi;
                     }
                     geometric = all_samples;
                  }
               } else if (state.line_rectangular) {
                  ir_multisample_line_edges(segment, line_size);
                  for (unsigned sample = 0; sample < samples; sample++) {
                     float2 pos = ir_sample_position(sample, samples, state);
                     if (ir_sample_covered(segment, IR_PRIMITIVE_LINE,
                           x * 256 + (int)(pos.x * 256), y * 256 + (int)(pos.y * 256)))
                        geometric |= 1u << sample;
                  }
               } else {
                  ir_line_edges(segment, line_size);
                  if (ir_sample_covered(segment, IR_PRIMITIVE_LINE, x * 256 + 128, y * 256 + 128))
                     geometric = all_samples;
               }
               if (!state.line_smooth && geometric != previous_geometric) {
                  shader_lo = lo; shader_hi = hi;
               }
            }
            if (geometric) {
               float t0 = shader_lo / length, t1 = shader_hi / length;
               ir_setup_triangle original = shader_tri;
               for (unsigned j = 0; j < 2; j++) {
                  float t = j ? t1 : t0;
                  shader_tri.sx[j] = original.sx[0] + (original.sx[1] - original.sx[0]) * t;
                  shader_tri.sy[j] = original.sy[0] + (original.sy[1] - original.sy[0]) * t;
                  shader_tri.sz[j] = original.sz[0] + (original.sz[1] - original.sz[0]) * t;
                  shader_tri.iw[j] = original.iw[0] + (original.iw[1] - original.iw[0]) * t;
                  for (unsigned c = 0; c < 3; c++)
                     shader_tri.weight[j][c] = original.weight[0][c] +
                        (original.weight[1][c] - original.weight[0][c]) * t;
               }
            }
         }
         if (state.line_smooth && kind == IR_PRIMITIVE_LINE && !state.line_stipple_factor) {
            float dx = sx[1] - sx[0], dy = sy[1] - sy[0];
            float length = sqrtf(dx * dx + dy * dy);
            if (!(length > 0.f)) continue;
            float along = fabsf(((x + .5f - sx[0]) * dx + (y + .5f - sy[0]) * dy) / length - .5f * length);
            float perpendicular = fabsf((x + .5f - sx[0]) * dy - (y + .5f - sy[0]) * dx) / length;
            float side = fminf(fmaxf((line_size + 1.f) * .5f - perpendicular, 0.f), 1.f);
            float ends = fminf(fmaxf((length + 1.f) * .5f - along, 0.f), 1.f);
            smooth_coverage = side * fminf(ends, length);
         }
         if (state.point_smooth && kind == IR_PRIMITIVE_POINT) {
            float radius = tri.point_size * .5f;
            float px = (x + .5f - sx[0]) / radius;
            float py = (y + .5f - sy[0]) / radius;
            float distance = px * px + py * py;
            float k = 1.f - 1.f / radius;
            k *= k;
            smooth_coverage = fminf(fmaxf((1.f - distance) / (1.f - k), 0.f), 1.f);
            if (distance > 1.f) geometric = 0;
         }
         unsigned pixel_coverage = geometric & state.sample_mask;
         bool per_sample = state.per_sample && state.multisample;
         unsigned invocations = per_sample ? samples : 1;
         for (unsigned invocation = 0; invocation < invocations; invocation++) {
            unsigned coverage = pixel_coverage & (per_sample ? 1u << invocation : all_samples);
            if (state.early_fragment_tests) {
               for (unsigned sample = 0; sample < samples; sample++) {
                  if (!(coverage & (1u << sample)))
                     continue;
#if IR_DEPTH_BOUNDS
                  /* Bounds compare the stored sample, before any z/s update. */
                  if (depth_bounds && depth_ptr &&
                      !ir_depth_bounds_pass(dst_z[sample * blockDim.x], state)) {
                     coverage &= ~(1u << sample);
                     continue;
                  }
#endif
                  float2 pos = samples > 1 && state.multisample ?
                     ir_sample_position(sample, samples, state) : make_float2(.5f, .5f);
                  float3 b = ir_pixel_barycentric(tri, state, kind, x + pos.x, y + pos.y);
                  float early_z = ir_fragment_depth(sz[0] + b.y * (sz[1] - sz[0]) +
                     b.z * (sz[2] - sz[0]) + tri.depth_bias, state, viewport);
                  bool depth_pass = !depth_ptr || !state.depth_test ||
                     ir_depth_compare(early_z, dst_z[sample * blockDim.x], state.depth_func);
                  bool stencil_pass = true;
                  if (stencil_ptr && state.stencil_enable) {
                     const ir_stencil_state &stencil = state.stencil[(tri.top_left & IR_SETUP_FRONT) ? 0 : 1];
                     stencil_pass = ir_depth_compare(stencil.ref & stencil.value_mask,
                        dst_stencil[sample * blockDim.x] & stencil.value_mask, stencil.func);
                     unsigned op = !stencil_pass ? stencil.fail_op :
                        depth_pass ? stencil.zpass_op : stencil.zfail_op;
                     dst_stencil[sample * blockDim.x] = ir_stencil_op(dst_stencil[sample * blockDim.x], op, stencil);
                     stencil_dirty |= 1u << sample;
                  }
                  if (!depth_pass || !stencil_pass) {
                     coverage &= ~(1u << sample);
                     continue;
                  }
                  if (depth_ptr && state.depth_test && state.depth_write) {
                     dst_z[sample * blockDim.x] = early_z;
                     depth_dirty |= 1u << sample;
                  }
                  if (state.occlusion) {
                     occlusion = (unsigned long long *)state.occlusion;
                     passed_samples++;
                  }
               }
            }
            /* Exact early rejection: the later test sees the same tile values,
             * and stencil KEEP ops make failing samples side-effect free.
             * Centroid and sample-mask inputs keep the unrejected coverage. */
            unsigned input_coverage = coverage;
            if (early_reject && coverage) {
               const ir_stencil_state &stencil = state.stencil[(tri.top_left & IR_SETUP_FRONT) ? 0 : 1];
               bool stencil_test = stencil_ptr && state.stencil_enable;
               if (!stencil_test || (!stencil.fail_op && !stencil.zfail_op)) {
                  for (unsigned sample = 0; sample < samples; sample++) {
                     if (!(coverage & (1u << sample)))
                        continue;
#if IR_DEPTH_BOUNDS
                     if (depth_bounds &&
                         !ir_depth_bounds_pass(dst_z[sample * blockDim.x], state)) {
                        coverage &= ~(1u << sample);
                        continue;
                     }
#endif
                     float sz_value;
                     if (samples > 1 && state.multisample) {
                        float2 pos = ir_sample_position(sample, samples, state);
                        float3 b = ir_pixel_barycentric(tri, state, kind, x + pos.x, y + pos.y);
                        sz_value = ir_fragment_depth(sz[0] + b.y * (sz[1] - sz[0]) +
                                                     b.z * (sz[2] - sz[0]) + tri.depth_bias, state, viewport);
                     } else {
                        float3 b = ir_pixel_barycentric(tri, state, kind, x + .5f, y + .5f);
                        sz_value = ir_fragment_depth(sz[0] + b.y * (sz[1] - sz[0]) +
                                                     b.z * (sz[2] - sz[0]) + tri.depth_bias, state, viewport);
                     }
                     bool pass = !state.depth_test || ir_depth_compare(sz_value, dst_z[sample * blockDim.x], state.depth_func);
                     if (stencil_test)
                        pass &= ir_depth_compare(stencil.ref & stencil.value_mask,
                                                 dst_stencil[sample * blockDim.x] & stencil.value_mask, stencil.func);
                     if (!pass)
                        coverage &= ~(1u << sample);
                  }
               }
            }
            bool covered = coverage != 0;
            if (state.needs_quads) {
               if (!(__ballot(covered) & quad))
                  continue;
            } else if (!covered) {
               continue;
            }

            float2 invocation_pos = per_sample && samples > 1 ?
               ir_sample_position(invocation, samples, state) : make_float2(.5f, .5f);
            float fx = x + invocation_pos.x, fy = y + invocation_pos.y;
            float3 bary = ir_pixel_barycentric(tri, state, kind, fx, fy);
            float b0 = bary.x, b1 = bary.y, b2 = bary.z;
            float frag_z = ir_triangle_depth(tri, bary);
            float z = ir_fragment_depth(frag_z, state, viewport);
            if (samples == 1 && !state.early_fragment_tests && !state.writes_memory && state.needs_quads && depth && state.depth_format && state.depth_test &&
                !state.depth_output && !state.stencil_enable &&
#if IR_DEPTH_BOUNDS
                !depth_bounds &&
#endif
                ir_quad_depth_reject(z, dst_z[0], covered, state.depth_func))
               continue;
            if (samples == 1 && !state.early_fragment_tests && !late_tests && depth_ptr &&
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
            if (!per_sample && samples > 1 && input_coverage != all_samples && input_coverage) {
               unsigned sample = __ffs((int)input_coverage) - 1;
               float2 pos = ir_sample_position(sample, samples, state);
               centroid = ir_interpolation_weights(tri,
                  ir_pixel_barycentric(tri, state, kind, x + pos.x, y + pos.y));
            }
            float4 fragment_color[IR_MAX_RENDER_TARGETS] = {};
            float4 fragment_secondary = {};
            float fragment_depth = 0.f;
            unsigned shader_mask = input_coverage;
            bool keep = ir_run_fs(cmd.fs, vertices, primitive, state, tri, weight, centroid,
                                 make_float4(fx, fy, frag_z, reciprocal_w),
                                 (tri.top_left & IR_SETUP_FRONT) != 0, fragment_color, fragment_secondary, fragment_depth,
                                 ir_sample_info{invocation, state.multisample ? input_coverage : 1u,
                                                invocation_pos.x, invocation_pos.y},
                                 shader_mask, ubos, resources, ir_draw_id{0,0,0,0,0,state.view_index}, !covered,
                                 cmd.fs_split_queue ? (ir_fs_split_queue *)(scratch + cmd.fs_split_queue) : nullptr,
                                 cmd.fs_split_capacity, x, y, error);
            /* Include helper invocations and shader-discarded fragments;
             * depth-rejected lanes never enter the shader call region. */
            if (Statistics) fs_count++;
            coverage &= shader_mask;
            if (!covered || !keep)
               continue;

            if ((state.point_smooth && kind == IR_PRIMITIVE_POINT) ||
                (state.line_smooth && kind == IR_PRIMITIVE_LINE)) {
               for (unsigned rt = 0; rt < state.nr_cbufs; rt++)
                  if (!IR_TEXTURE_IS_INTEGER(state.cbufs[rt].format))
                     fragment_color[rt].w *= smooth_coverage;
               fragment_secondary.w *= smooth_coverage;
            }
            if (state.alpha_enable && !IR_TEXTURE_IS_INTEGER(state.cbufs[0].format)) {
               float alpha = fragment_color[0].w;
               float ref = state.alpha_ref;
               if (state.alpha_unorm8) {
                  alpha = ir_unorm8(alpha);
                  ref = ir_unorm8(ref);
               }
               if (!ir_depth_compare(alpha, ref, state.alpha_func))
                  continue;
            }
            if (state.alpha_to_coverage && (samples > 1 || state.single_sample_coverage) && !IR_TEXTURE_IS_INTEGER(state.cbufs[0].format)) {
               float alpha = fragment_color[0].w;
               if (state.alpha_to_coverage_dither) {
                  /* Match Mesa llvmpipe's ordered 2x2 coverage thresholds.
                   * Coverage dithering is independent of color dithering.
                   */
                  const float thresholds[4] = {.125f, .625f, .875f, .375f};
                  unsigned index = (x & 1u) | ((y & 1u) << 1);
                  alpha -= thresholds[index] / samples;
               }
               for (unsigned sample = 0; sample < samples; sample++) {
                  if (!(alpha > (float)sample / samples))
                     coverage &= ~(1u << sample);
               }
            }
            if (state.alpha_to_one && (samples > 1 || state.single_sample_coverage)) {
               for (unsigned rt = 0; rt < state.nr_cbufs; rt++)
                  if (!IR_TEXTURE_IS_INTEGER(state.cbufs[rt].format))
                     fragment_color[rt].w = 1.f;
               if (!IR_TEXTURE_IS_INTEGER(state.cbufs[0].format))
                  fragment_secondary.w = 1.f;
            }
            for (unsigned sample = 0; sample < samples; sample++) {
               if (!(coverage & (1u << sample)))
                  continue;
#if IR_DEPTH_BOUNDS
               if (!state.early_fragment_tests && depth_bounds && depth_ptr &&
                   !ir_depth_bounds_pass(dst_z[sample * blockDim.x], state))
                  continue;
#endif
               if (samples > 1 && state.multisample) {
                  float2 pos = ir_sample_position(sample, samples, state);
                  float3 b = ir_pixel_barycentric(tri, state, kind, x + pos.x, y + pos.y);
                  z = ir_fragment_depth(sz[0] + b.y * (sz[1] - sz[0]) +
                                        b.z * (sz[2] - sz[0]) + tri.depth_bias,
                                        state, viewport);
               }
               if (state.depth_output)
                  z = ir_fragment_depth(fragment_depth, state, viewport);
               if (!state.early_fragment_tests) {
                  bool depth_pass = !depth_ptr || !state.depth_test ||
                                    ir_depth_compare(z, dst_z[sample * blockDim.x], state.depth_func);
                  if (stencil_ptr && state.stencil_enable) {
                     unsigned face = (tri.top_left & IR_SETUP_FRONT) ? 0 : 1;
                     const ir_stencil_state &stencil = state.stencil[face];
                     bool stencil_pass = ir_depth_compare(stencil.ref & stencil.value_mask,
                                                         dst_stencil[sample * blockDim.x] & stencil.value_mask,
                                                         stencil.func);
                     unsigned op = !stencil_pass ? stencil.fail_op :
                                   depth_pass ? stencil.zpass_op : stencil.zfail_op;
                     dst_stencil[sample * blockDim.x] = ir_stencil_op(dst_stencil[sample * blockDim.x], op, stencil);
                     stencil_dirty |= 1u << sample;
                     if (!stencil_pass)
                        continue;
                  }
                  if ((late_tests || samples > 1) && !depth_pass)
                     continue;

                  if (state.occlusion) {
                     occlusion = (unsigned long long *)state.occlusion;
                     passed_samples++;
                  }
               }
               for (unsigned rt = 0; rt < state.nr_cbufs; rt++) {
                  if (!live || !state.cbufs[rt].address || layer >= state.cbufs[rt].layers ||
                      !(state.color_outputs & (1u << rt)))
                     continue;
                  const ir_color_state &target = state.cbufs[rt];
                  unsigned offset = ir_tile_color_offset(state, rt);
                  ir_color_value value = ir_tile_color_load(dst, offset, sample, target.bytes, samples);
                  value = ir_color_write(fragment_color[rt], fragment_secondary, value, target, state);
                  ir_tile_color_store(dst, offset, sample, target.bytes, samples, value);
                  color_dirty[rt * blockDim.x] |= 1u << sample;
               }
               if (!state.early_fragment_tests && depth_ptr && state.depth_test && state.depth_write) {
                  dst_z[sample * blockDim.x] = z;
                  depth_dirty |= 1u << sample;
               }
            }
         }
      }
   }

      /* Dead pixels still reach this range boundary with zero samples. Error
       * paths can return earlier, so use only active sources in that case. */
      unsigned long long active = __ballot(true);
      unsigned long long queries = __ballot(passed_samples != 0);
      while (queries) {
         unsigned leader = __ffsll(queries) - 1;
         unsigned long long address = __shfl((unsigned long long)occlusion, leader, IR_WAVE_SIZE);
         bool member = (queries & (1ull << lane)) &&
                       (unsigned long long)occlusion == address;
         unsigned long long group = __ballot(member);
         unsigned long long total = member ? passed_samples : 0;
         if (active == ~0ull) {
            for (unsigned delta = 32; delta; delta >>= 1)
               total += __shfl_down(total, delta, IR_WAVE_SIZE);
         } else {
            total = 0;
            unsigned long long sources = group;
            while (sources) {
               unsigned source = __ffsll(sources) - 1;
               total += __shfl(passed_samples, source, IR_WAVE_SIZE);
               sources &= sources - 1;
            }
         }
         if (lane == (unsigned)(__ffsll(active) - 1))
            atomicAdd((unsigned long long *)address, total);
         queries &= ~group;
      }
      /* Match the old range-end RGBX canonicalization without spilling tiles. */
      for (unsigned rt = 0; rt < state.nr_cbufs; rt++) {
         if (!(rgbx_targets & (1u << rt)))
            continue;
         const ir_color_state &target = state.cbufs[rt];
         unsigned offset = ir_tile_color_offset(state, rt);
         for (unsigned sample = 0; sample < samples; sample++) {
            if (!(color_dirty[rt * blockDim.x] & (1u << sample)))
               continue;
            ir_color_value value = ir_tile_color_load(dst, offset, sample, target.bytes, samples);
            value.words[0] |= 0xff000000u;
            ir_tile_color_store(dst, offset, sample, target.bytes, samples, value);
         }
      }
      if (--remaining_ranges == 0)
         break;
      bins = Policy::bins(*++range_plane);
   } while (true);
   if (Statistics)
      ir_statistics_add(commands[0].statistics, 7, fs_count);
   for (unsigned rt = 0; rt < state.nr_cbufs; rt++) {
      const ir_color_state &target = state.cbufs[rt];
      unsigned char *ptr = ir_color_pointer(target, x, y, samples, live, layer);
      unsigned offset = ir_tile_color_offset(state, rt);
      for (unsigned sample = 0; sample < samples; sample++) {
         if (!ptr || !(color_dirty[rt * blockDim.x] & (1u << sample)))
            continue;
         ir_color_value value = ir_tile_color_load(dst, offset, sample, target.bytes, samples);
         if (target.format == IR_COLOR_RGBX8 || target.format == IR_COLOR_BGRX8)
            value.words[0] |= 0xff000000u;
         ir_color_store(ptr + sample * target.bytes, target.bytes, value);
      }
   }
   for (unsigned sample = 0; sample < samples; sample++) {
      if (depth_ptr && (depth_dirty & (1u << sample)))
         ir_store_depth(depth_ptr + sample * ir_depth_bytes(state.depth_format),
                        state.depth_format, dst_z[sample * blockDim.x]);
      if (stencil_ptr && (stencil_dirty & (1u << sample)))
         stencil_ptr[sample * state.stencil_bytes] = dst_stencil[sample * blockDim.x];
   }
}

/* Select once per tile, before the inner raster loops. The uncounted
 * specialization has no fs_count register or increments, ballots or atomics.
 * Epoch compatibility requires a common statistics address across ranges. */
template<unsigned MaxThreads = IR_RASTER_MAX_THREADS>
__device__ __forceinline__ void
ir_raster_execute(const unsigned char *arena, const unsigned char *scratch,
                  const ir_epoch_command *commands, const ir_primitive *primitives,
                  ir_bins bins, unsigned char *depth, const ir_raster_state &state,
                  unsigned *error, unsigned layer, const ir_frame_plane *planes,
                  unsigned ranges, unsigned tile_x, unsigned tile_y)
{
#if IR_PIPELINE_STATISTICS
   if (commands[0].statistics)
      ir_raster_execute_counted<MaxThreads, true>(arena, scratch, commands, primitives,
         bins, depth, state, error, layer, planes, ranges, tile_x, tile_y);
   else
#endif
      ir_raster_execute_counted<MaxThreads, false>(arena, scratch, commands, primitives,
         bins, depth, state, error, layer, planes, ranges, tile_x, tile_y);
}

/* Host tile selection only reduces this shared maximum. Two waves per SIMD
 * help non-spilling Genesis modules (128 VGPRs), but cap the big SAPIEN module
 * at 256 arch VGPRs and cause 750 spills versus 155 uncapped. The runtime
 * retries only heavily spilling modules without this occupancy cap. */
#if !defined(IR_RASTER_UNCAPPED) && IR_TARGET_RASTER_WAVES > 0
#define IR_RASTER_OCCUPANCY __attribute__((amdgpu_waves_per_eu(IR_TARGET_RASTER_WAVES)))
#else
#define IR_RASTER_OCCUPANCY
#endif
/* One block per camera scans tile work counts. Range-local chunks ensure an
 * item never traverses more than C candidates, even across many bin ranges. */
template<bool Compact>
static __device__ __forceinline__ void
ir_raster_vb_work_prefix_body(const typename ir_bin_policy<Compact>::Plane *const *cameras)
{
   using Policy = ir_bin_policy<Compact>;
   const auto *planes = cameras[blockIdx.z];
   const ir_frame_plane &p = Policy::parent(planes[0]);
   if (p.vb_post && *p.vb_post) return;
   unsigned ranges;
   if constexpr (Compact) ranges = ir_compact_ranges(planes[0]);
   else ranges = p.raster_ranges;
   unsigned tiles = p.bins.tiles_x * p.bins.tiles_y;
   unsigned parts = (16 * p.bins.tile_height + 31) / 32;
   __shared__ unsigned long long scan[256];
   unsigned long long carry = 0;
   for (unsigned base = 0; base < tiles; base += 256) {
      unsigned tile = base + threadIdx.x;
      unsigned long long work = 0;
      if (tile < tiles) {
         for (unsigned r = 0; r < ranges; r++) {
            const ir_bins &bins = Policy::bins(planes[r]);
            unsigned regions = bins.regions_x * bins.regions_y;
            unsigned long long count = bins.tiles[tile + 1] - bins.tiles[tile] +
               bins.offsets[(regions + 1) * bins.chunks] - bins.offsets[regions * bins.chunks];
            work += (count + IR_VB_CANDIDATE_CHUNK - 1) / IR_VB_CANDIDATE_CHUNK;
         }
      }
      work *= parts;
      scan[threadIdx.x] = work;
      __syncthreads();
      for (unsigned step = 1; step < 256; step *= 2) {
         unsigned long long add = threadIdx.x >= step ? scan[threadIdx.x - step] : 0;
         __syncthreads();
         scan[threadIdx.x] += add;
         __syncthreads();
      }
      if (tile < tiles) p.vb_work_offsets[tile] = carry + scan[threadIdx.x] - work;
      carry += scan[255];
      __syncthreads();
   }
   if (!threadIdx.x) p.vb_work_offsets[tiles] = carry;
}

extern "C" __global__ __launch_bounds__(256) void
ir_raster_vb_work_prefix_batch(const ir_frame_plane *const *cameras)
{
   ir_raster_vb_work_prefix_body<false>(cameras);
}

extern "C" __global__ __launch_bounds__(256) void
ir_raster_vb_work_prefix_batch_compact(const ir_compact_plane *const *cameras)
{
   ir_raster_vb_work_prefix_body<true>(cameras);
}

/* Independent candidate slices remove the single-wave hot-tile tail. Each
 * lane keeps the same pixel; no fragment shader executes in this pass. */
template<bool Compact, bool Batched = false, bool Chunked = false>
static __device__ __forceinline__ void
ir_raster_vb_body(const typename ir_bin_policy<Compact>::Plane *planes, unsigned slice, unsigned slices,
                  unsigned tx = blockIdx.x, unsigned ty = blockIdx.y,
                  unsigned lane = threadIdx.x, unsigned work_range = 0,
                  unsigned long long work_begin = 0)
{
   using Policy = ir_bin_policy<Compact>;
   const ir_frame_plane &p = Policy::parent(planes[0]);
   if (p.vb_post && *p.vb_post) return;
   unsigned ranges;
   if constexpr (Compact)
      ranges = ir_compact_ranges(planes[0]);
   else
      ranges = p.raster_ranges;
   const ir_raster_state &initial = p.state;
   /* Batched grids cover the largest camera. */
   if (Batched && (tx >= p.bins.tiles_x || ty >= p.bins.tiles_y)) return;
   unsigned x = tx * 16 + lane % 16;
   unsigned y = ty * p.bins.tile_height + lane / 16;
   if (!ir_state_valid(initial)) {
      atomicOr(p.error, IR_RASTER_ERROR_STATE);
      return;
   }
   if (x >= initial.width || y >= initial.height) return;
   float z0 = 0.f;
   if (p.depth)
      z0 = ir_load_depth(p.depth + (size_t)y * initial.depth_stride +
         (size_t)x * ir_depth_bytes(initial.depth_format), initial.depth_format);
   unsigned long long best = ~0ull;
   unsigned range_begin = Chunked ? work_range : 0;
   unsigned range_end = Chunked ? work_range + 1 : ranges;
   for (unsigned range = range_begin; range < range_end; range++) {
      const ir_bins &bins = Policy::bins(planes[range]);
      unsigned tile = ty * bins.tiles_x + tx;
      unsigned regions = bins.regions_x * bins.regions_y;
      unsigned long long begin = bins.tiles[tile], end = bins.tiles[tile + 1];
      unsigned long long large = bins.offsets[regions * bins.chunks];
      unsigned long long large_end = bins.offsets[(regions + 1) * bins.chunks];
      unsigned long long fine_count = end - begin;
      unsigned long long candidate_end = fine_count + large_end - large;
      unsigned long long candidate_begin = Chunked ? work_begin : slice;
      if constexpr (Chunked)
         candidate_end = min(candidate_end, work_begin + IR_VB_CANDIDATE_CHUNK);
      for (unsigned long long at = candidate_begin; at < candidate_end; at += Chunked ? 1 : slices) {
         unsigned t = at < fine_count ? bins.fine[begin + at] : bins.coarse[large + at - fine_count];
         if (!ir_raster_candidate<Compact>(bins, p.primitives, p.commands, t, p.layer,
                tx * 16, ty * bins.tile_height, bins.tile_height, tx, ty, Policy::ids(planes[range]))) continue;
         t = ir_bin_original_id<Compact>(Policy::ids(planes[range]), t);
         const ir_primitive &primitive = p.primitives[t];
         const ir_epoch_command &cmd = p.commands[primitive.command];
         if (cmd.clear || primitive.raster_kind != IR_PRIMITIVE_TRIANGLE) continue;
         const ir_raster_state &state = cmd.state;
         const ir_viewport_state &viewport = ((const ir_viewport_state *)(p.arena + cmd.viewports))[primitive.viewport];
         if (state.scissor_enable && (x < viewport.minx || y < viewport.miny ||
             x >= viewport.maxx || y >= viewport.maxy)) continue;
         for (unsigned k = 0; k < primitive.count; k++) {
            const ir_setup_triangle &tri = primitive.triangles[k];
            if (!ir_sample_covered(tri, IR_PRIMITIVE_TRIANGLE, x * 256 + 128, y * 256 + 128)) continue;
            unsigned depth_bits = 0;
            if (p.depth) {
               float3 bary = ir_pixel_barycentric(tri, state, IR_PRIMITIVE_TRIANGLE, x + .5f, y + .5f);
               float z = ir_fragment_depth(ir_triangle_depth(tri, bary), state, viewport);
               if (!ir_depth_compare(z, z0, state.depth_func)) continue;
               depth_bits = z == 0.f ? 0u : __float_as_uint(z);
            }
            /* With no depth, opaque API order is last writer wins. The same
             * atomicMin key uses depth zero and reversed primitive order. */
            unsigned order = p.depth && state.depth_func == IR_FUNC_LESS ? t : ~t;
            unsigned long long key = ((unsigned long long)depth_bits << 32) | order;
            best = min(best, key);
         }
      }
   }
   if (best != ~0ull) atomicMin(p.vb_keys + (size_t)y * initial.width + x, best);
}

/* Two independent 32-pixel items share a full wave. A fixed worker grid
 * grid-strides the flattened item list; no queue atomics or host readback. */
template<bool Compact>
static __device__ __forceinline__ void
ir_raster_vb_chunk_batch_body(const typename ir_bin_policy<Compact>::Plane *const *cameras)
{
   using Policy = ir_bin_policy<Compact>;
   const auto *planes = cameras[blockIdx.z];
   const ir_frame_plane &p = Policy::parent(planes[0]);
   if (p.vb_post && *p.vb_post) return;
   unsigned ranges;
   if constexpr (Compact) ranges = ir_compact_ranges(planes[0]);
   else ranges = p.raster_ranges;
   unsigned tiles = p.bins.tiles_x * p.bins.tiles_y;
   unsigned parts = (16 * p.bins.tile_height + 31) / 32;
   unsigned long long total = p.vb_work_offsets[tiles];
   for (unsigned long long item = (unsigned long long)blockIdx.x * 2 + threadIdx.x / 32;
        item < total; item += (unsigned long long)gridDim.x * 2) {
      unsigned low = 0, high = tiles;
      while (low + 1 < high) {
         unsigned mid = low + (high - low) / 2;
         if (p.vb_work_offsets[mid] <= item) low = mid;
         else high = mid;
      }
      unsigned long long local = item - p.vb_work_offsets[low];
      unsigned lane = (local % parts) * 32 + threadIdx.x % 32;
      if (lane >= 16 * p.bins.tile_height) continue;
      unsigned long long chunk = local / parts;
      unsigned range = 0;
      for (; range < ranges; range++) {
         const ir_bins &bins = Policy::bins(planes[range]);
         unsigned regions = bins.regions_x * bins.regions_y;
         unsigned long long count = bins.tiles[low + 1] - bins.tiles[low] +
            bins.offsets[(regions + 1) * bins.chunks] - bins.offsets[regions * bins.chunks];
         unsigned long long chunks = (count + IR_VB_CANDIDATE_CHUNK - 1) / IR_VB_CANDIDATE_CHUNK;
         if (chunk < chunks) break;
         chunk -= chunks;
      }
      ir_raster_vb_body<Compact, true, true>(planes, 0, 1,
         low % p.bins.tiles_x, low / p.bins.tiles_x, lane, range,
         chunk * IR_VB_CANDIDATE_CHUNK);
   }
}

extern "C" __global__ __launch_bounds__(64) void
ir_raster_vb_chunk_batch_kernel(const ir_frame_plane *const *cameras)
{
   ir_raster_vb_chunk_batch_body<false>(cameras);
}

extern "C" __global__ __launch_bounds__(64) void
ir_raster_vb_chunk_batch_kernel_compact(const ir_compact_plane *const *cameras)
{
   ir_raster_vb_chunk_batch_body<true>(cameras);
}

extern "C" __global__ __launch_bounds__(IR_RASTER_MAX_THREADS) void
ir_raster_vb_kernel(const ir_frame_plane *planes)
{
   ir_raster_vb_body<false>(planes, blockIdx.z, gridDim.z);
}

/* Cross-camera batches stack cameras in z: camera z / slices, slice z % slices. */
extern "C" __global__ __launch_bounds__(IR_RASTER_MAX_THREADS) void
ir_raster_vb_batch_kernel(const ir_frame_plane *const *cameras, unsigned slices)
{
   ir_raster_vb_body<false, true>(cameras[blockIdx.z / slices], blockIdx.z % slices, slices);
}


/* Single-sample VB shading has no tile storage or legacy replay live set.
 * Each 16x4 block contains sixteen derivative quads. Draw selection is
 * wave-uniform, while each quad can shade a different winner. gridDim.z is
 * layers x split: split waves share one block and stripe its shading passes.
 * Lanes and quads are unchanged, so derivatives and helpers are identical;
 * only the serial pass loop per wave gets shorter.
 */
static __device__ __forceinline__ void
ir_vb_shade_body(const ir_frame_plane *planes, unsigned split)
{
   const ir_frame_plane &p = planes[blockIdx.z / split];
   unsigned x = blockIdx.x * 16 + threadIdx.x % 16;
   unsigned y = blockIdx.y * 4 + threadIdx.x / 16;
   unsigned lane = threadIdx.x & (IR_WAVE_SIZE - 1u);
   bool live = x < p.state.width && y < p.state.height;
   unsigned long long quad = 0x30003ull << (lane & ~17u);
   bool post = p.vb_post && *p.vb_post;
   unsigned long long key = live && !post ? p.vb_keys[(size_t)y * p.state.width + x] : ~0ull;
   unsigned winner = key == ~0ull ? ~0u :
      p.depth && p.state.depth_func == IR_FUNC_LESS ? (unsigned)key : ~(unsigned)key;
   if (post && live) winner = p.bins.first;
   bool done = winner == ~0u;
   unsigned pass = 0, part = blockIdx.z % split;
   while (true) {
      unsigned long long owners = __ballot(!done);
      if (!owners) break;
      unsigned first = __shfl(winner, __ffsll(owners) - 1, IR_WAVE_SIZE);
      unsigned command = __builtin_amdgcn_readfirstlane(p.primitives[first].command);
      unsigned long long quad_owners = owners & quad;
      unsigned t = quad_owners ? __shfl(winner, __ffsll(quad_owners) - 1, IR_WAVE_SIZE) : first;
      bool participate = quad_owners && p.primitives[t].command == command;
      if (!participate) t = first;
      done |= participate && winner == t;
      /* Passes are disjoint in the pixels they finish, so sub-waves can own
       * every split-th pass and only replay selection for the rest. */
      if (pass++ % split != part) continue;
      const ir_primitive &primitive = p.primitives[t];
      const ir_epoch_command &cmd = p.commands[command];
      const ir_raster_state &state = cmd.state;
      const ir_viewport_state &viewport =
         ((const ir_viewport_state *)(p.arena + cmd.viewports))[primitive.viewport];
      const float4 *vertices = (const float4 *)(p.scratch + cmd.output);
      const unsigned char *const *ubos = cmd.device_ubos ?
         (const unsigned char *const *)cmd.device_ubos :
         (const unsigned char *const *)(p.arena + cmd.ubos[1]);
      const ir_shader_resources *resources = cmd.resources[1] ?
         (const ir_shader_resources *)(p.arena + cmd.resources[1]) : nullptr;
      for (unsigned k = 0; k < primitive.count; k++) {
         const ir_setup_triangle &tri = primitive.triangles[k];
         bool covered = live && participate && winner == t &&
            ir_sample_covered(tri, IR_PRIMITIVE_TRIANGLE, x * 256 + 128, y * 256 + 128);
         if (!(__ballot(covered) & quad)) continue;
         float fx = x + .5f, fy = y + .5f;
         float3 bary = ir_pixel_barycentric(tri, state, IR_PRIMITIVE_TRIANGLE, fx, fy);
         float frag_z = ir_triangle_depth(tri, bary);
         float reciprocal_w = bary.x * tri.iw[0] + bary.y * tri.iw[1] + bary.z * tri.iw[2];
         bool invalid = covered && (!isfinite(reciprocal_w) || reciprocal_w <= 0.f);
         if (__ballot(invalid) & quad) {
            atomicOr(p.error, IR_RASTER_ERROR_RANGE);
            continue;
         }
         float4 weights = ir_interpolation_weights(tri, bary);
         float4 color[IR_MAX_RENDER_TARGETS] = {}, secondary = {};
         float shader_depth = 0.f;
         unsigned mask = covered ? 1u : 0u;
         bool keep = ir_run_fs(cmd.fs, vertices, primitive, state, tri,
            make_float3(weights.x, weights.y, weights.z), weights,
            make_float4(fx, fy, frag_z, reciprocal_w),
            (tri.top_left & IR_SETUP_FRONT) != 0, color, secondary, shader_depth,
            ir_sample_info{0, state.multisample ? (covered ? 1u : 0u) : 1u, .5f, .5f}, mask, ubos, resources,
            ir_draw_id{0,0,0,0,0,state.view_index}, !covered, nullptr, 0, x, y, p.error);
         if (!post && covered && (!keep || !(mask & 1u)))
            atomicOr(p.vb_fallback + (y / p.bins.tile_height) * p.bins.tiles_x + x / 16, (!keep ? 1u : 0u) | (!(mask & 1u) ? 2u : 0u));
         if (!covered || !keep || !(mask & 1u)) continue;
         for (unsigned rt = 0; rt < state.nr_cbufs; rt++) {
            const ir_color_state &target = state.cbufs[rt];
            if (!(state.color_outputs & (1u << rt))) continue;
            unsigned char *ptr = ir_color_pointer(target, x, y, 1, true, p.layer);
            if (!ptr) continue;
            ir_color_value value;
            if (ir_color_opaque(target, state))
               value = ir_color_write_opaque(color[rt], target.format);
            else
               value = ir_color_write(color[rt], secondary,
                  ir_color_load(ptr, target.bytes), target, state);
            if (post) {
               ir_color_store(ptr, target.bytes, value);
               continue;
            }
            unsigned offset = ir_tile_color_offset(state, rt);
            size_t pixel = (size_t)y * state.width + x;
            for (unsigned w = 0; w < (target.bytes + 3) / 4; w++)
               p.vb_colors[pixel * p.bins.tile_words + offset + w] = value.words[w];
         }
         if (p.depth)
            p.vb_depth[(size_t)y * state.width + x] = ir_fragment_depth(frag_z, state, viewport);
      }
   }
}

extern "C" __global__ __launch_bounds__(64) void
ir_vb_shade_kernel(const ir_frame_plane *planes)
{
   ir_vb_shade_body(planes, gridDim.z / planes[0].state.layers);
}

/* Cross-camera batches: z is cameras x split over one-layer planes. */
extern "C" __global__ __launch_bounds__(64) void
ir_vb_shade_batch_kernel(const ir_frame_plane *planes, unsigned split)
{
   ir_vb_shade_body(planes, split);
}

/* Cross-camera batches clear each camera's visibility keys and fallback
 * flags in one launch: z selects the camera, x strides its pixels. */
extern "C" __global__ __launch_bounds__(256) void
ir_vb_clear_batch_kernel(const ir_frame_plane *planes)
{
   const ir_frame_plane &p = planes[blockIdx.z];
   if (!blockIdx.x && !threadIdx.x && p.vb_replay_count)
      *p.vb_replay_count = 0;
   if (p.vb_post && *p.vb_post) return;
   size_t pixels = (size_t)p.state.width * p.state.height;
   size_t tiles = (size_t)p.bins.tiles_x * p.bins.tiles_y;
   for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < pixels; i += (size_t)gridDim.x * 256) {
      p.vb_keys[i] = ~0ull;
      if (i < tiles) p.vb_fallback[i] = 0;
   }
}

/* Debug-only launch, after shade and before replay. Reason counts overlap when
 * a fragment both discards and masks its sample; unknown bits are separate. */
extern "C" __global__ __launch_bounds__(64) void
ir_vb_replay_census_kernel(const ir_frame_plane *planes, unsigned launch_x, unsigned launch_y)
{
   if (threadIdx.x) return;
   const ir_frame_plane &p = planes[blockIdx.z];
   unsigned tiles = p.bins.tiles_x * p.bins.tiles_y;
   unsigned flagged = 0, discard = 0, masked = 0, other = 0;
   bool post = p.vb_post && *p.vb_post;
   if (!post) {
      for (unsigned i = 0; i < tiles; i++) {
         unsigned reason = p.vb_fallback[i];
         flagged += reason != 0;
         discard += (reason & 1u) != 0;
         masked += (reason & 2u) != 0;
         other += (reason & ~3u) != 0;
      }
   }
   unsigned launched = launch_x * launch_y;
   unsigned work = p.vb_replay_tiles ? min(flagged, launched) : flagged;
   printf("VB_REPLAY epoch=%p camera=%u tiles=%u discard=%u masked=%u other=%u flagged=%u launched=%u work=%u early=%u post=%u\n",
          (const void *)p.vb_keys, blockIdx.z, tiles, discard, masked, other,
          flagged, launched, work, launched - work, (unsigned)post);
}

/* Publish only complete legacy tiles. A discarded winner needs the next
 * closest primitive, so the replay launch must see the original attachments. */
extern "C" __global__ __launch_bounds__(64) void
ir_vb_commit_kernel(const ir_frame_plane *planes)
{
   const ir_frame_plane &p = planes[blockIdx.z];
   if (p.vb_post && *p.vb_post) return;
   unsigned x = blockIdx.x * 16 + threadIdx.x % 16;
   unsigned y = blockIdx.y * 4 + threadIdx.x / 16;
   if (x >= p.state.width || y >= p.state.height) return;
   unsigned tile = (y / p.bins.tile_height) * p.bins.tiles_x + x / 16;
   size_t pixel = (size_t)y * p.state.width + x;
   if (p.vb_fallback[tile]) {
      /* Exactly the top-left lane of each tile owns its list entry. The
       * kernel boundary publishes the list before any replay worker reads it. */
      if (p.vb_replay_tiles && !(threadIdx.x % 16) && !(y % p.bins.tile_height)) {
         unsigned slot = atomicAdd(p.vb_replay_count, 1u);
         p.vb_replay_tiles[slot] = tile;
      }
      return;
   }
   if (p.vb_keys[pixel] == ~0ull) return;
   const ir_raster_state &state = p.state;
   for (unsigned rt = 0; rt < state.nr_cbufs; rt++) {
      if (!(state.color_outputs & (1u << rt))) continue;
      const ir_color_state &target = state.cbufs[rt];
      unsigned char *ptr = ir_color_pointer(target, x, y, 1, true, p.layer);
      if (!ptr) continue;
      ir_color_value value = {};
      unsigned offset = ir_tile_color_offset(state, rt);
      for (unsigned w = 0; w < (target.bytes + 3) / 4; w++)
         value.words[w] = p.vb_colors[pixel * p.bins.tile_words + offset + w];
      ir_color_store(ptr, target.bytes, value);
   }
   if (p.depth)
      ir_store_depth(p.depth + (size_t)y * state.depth_stride +
         (size_t)x * ir_depth_bytes(state.depth_format), state.depth_format, p.vb_depth[pixel]);
}

template<bool Compact, bool Batched = false>
static __device__ __forceinline__ void
ir_vb_replay_body(const typename ir_bin_policy<Compact>::Plane *planes)
{
   using Policy = ir_bin_policy<Compact>;
   const ir_frame_plane &p = Policy::parent(planes[0]);
   if (p.vb_post && *p.vb_post) return;
   bool listed = p.vb_replay_tiles != nullptr;
   if (!listed && Batched &&
       (blockIdx.x >= p.bins.tiles_x || blockIdx.y >= p.bins.tiles_y)) return;
   unsigned count = listed ? *p.vb_replay_count : 1;
   unsigned ranges;
   if constexpr (Compact)
      ranges = ir_compact_ranges(planes[0]);
   else
      ranges = max(p.raster_ranges, 1u);
   for (unsigned i = listed ? blockIdx.x : 0; i < count;
        i += listed ? gridDim.x : 1) {
      unsigned tile = listed ? p.vb_replay_tiles[i] :
         blockIdx.y * p.bins.tiles_x + blockIdx.x;
      if (!listed && !p.vb_fallback[tile]) return;
      unsigned tile_x = tile % p.bins.tiles_x, tile_y = tile / p.bins.tiles_x;
      ir_raster_execute_counted<IR_RASTER_MAX_THREADS, false, Compact>(p.arena, p.scratch,
         p.commands, p.primitives, Policy::bins(planes[0]), p.depth, p.state, p.error, p.layer,
         planes, ranges, tile_x, tile_y);
      /* All waves must finish their tile before shared raster staging is reused. */
      if (listed) __syncthreads();
   }
}

extern "C" __global__ __launch_bounds__(IR_RASTER_MAX_THREADS) IR_RASTER_OCCUPANCY void
ir_vb_replay_kernel(const ir_frame_plane *planes)
{
   ir_vb_replay_body<false>(planes);
}

extern "C" __global__ __launch_bounds__(IR_RASTER_MAX_THREADS) IR_RASTER_OCCUPANCY void
ir_vb_replay_batch_kernel(const ir_frame_plane *const *cameras)
{
   ir_vb_replay_body<false, true>(cameras[blockIdx.z]);
}

extern "C" __global__ __launch_bounds__(IR_RASTER_MAX_THREADS) IR_RASTER_OCCUPANCY void
ir_raster_kernel(const ir_frame_plane *planes)
{
   const ir_frame_plane &p = planes[blockIdx.z];
   /* Cross-context grids may be larger than this plane's framebuffer. */
   if (blockIdx.x >= p.bins.tiles_x || blockIdx.y >= p.bins.tiles_y)
      return;
   ir_raster_execute(p.arena, p.scratch, p.commands, p.primitives,
                     p.bins, p.depth, p.state, p.error, p.layer,
                     planes + blockIdx.z, max(p.raster_ranges, 1u), blockIdx.x, blockIdx.y);
}

#if IR_DEVICE_INDIRECT_RASTER
template<unsigned MaxThreads>
__device__ __forceinline__ void
ir_raster_active_execute(const ir_frame_plane *planes)
{
   const ir_frame_plane &p = planes[blockIdx.z];
   unsigned count = *p.active_tile_count;
   for (unsigned i = blockIdx.x; i < count; i += gridDim.x) {
      unsigned tile = p.active_tiles[i];
      ir_raster_execute<MaxThreads>(p.arena, p.scratch, p.commands, p.primitives, p.bins,
         p.depth, p.state, p.error, p.layer, planes + blockIdx.z, max(p.raster_ranges, 1u),
         tile % p.bins.tiles_x, tile / p.bins.tiles_x);
      __syncthreads();
   }
}

extern "C" __global__ __launch_bounds__(64) void
ir_raster_active_small_kernel(const ir_frame_plane *planes)
{
   ir_raster_active_execute<64>(planes);
}

extern "C" __global__ __launch_bounds__(IR_RASTER_MAX_THREADS) void
ir_raster_active_kernel(const ir_frame_plane *planes)
{
   ir_raster_active_execute<IR_RASTER_MAX_THREADS>(planes);
}
#endif

/* Opt-in, separate launches: census never changes the timed raster kernel.
 * Counts setup survivors, tile references, and exact single-sample fragments. */
extern "C" __global__ void
ir_depth_setup_census_kernel(const ir_frame_plane *planes, unsigned capacity,
                            unsigned long long *stats)
{
   unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
   unsigned live = 0, triangles = 0;
   if (i < capacity) {
      triangles = planes[0].primitives[i].count;
      live = triangles != 0;
   }
   for (unsigned shift = 32; shift; shift /= 2) {
      live += __shfl_down(live, shift);
      triangles += __shfl_down(triangles, shift);
   }
   if (!(threadIdx.x & (IR_WAVE_SIZE - 1u))) {
      atomicAdd(stats, (unsigned long long)live);
      atomicAdd(stats + 1, (unsigned long long)triangles);
   }
}

template<bool Compact>
static __device__ void
ir_depth_bin_census(const typename ir_bin_policy<Compact>::Plane *planes,
                    unsigned long long *stats)
{
   using Policy = ir_bin_policy<Compact>;
   const ir_frame_plane &p = Policy::parent(planes[0]);
   unsigned tx = blockIdx.x, ty = blockIdx.y;
   unsigned ranges;
   if constexpr (Compact) ranges = ir_compact_ranges(planes[0]);
   else ranges = max(p.raster_ranges, 1u);
   unsigned long long fragments = 0, strips = 0, refs = 0;
   for (unsigned range = 0; range < ranges; range++) {
      const ir_frame_plane &r = Policy::parent(planes[range]);
      const ir_bins &b = Policy::bins(planes[range]);
      unsigned tile = ty * b.tiles_x + tx, regions = b.regions_x * b.regions_y;
      unsigned long long first = b.tiles[tile], fine = b.tiles[tile + 1] - first;
      unsigned long long large = b.offsets[regions * b.chunks];
      unsigned long long count = fine + b.offsets[(regions + 1) * b.chunks] - large;
      refs += count;
      if (!threadIdx.x) {
         atomicAdd(stats + 2, fine);
         atomicAdd(stats + 3, count - fine);
      }
      for (unsigned long long i = threadIdx.x; i < count; i += blockDim.x) {
         unsigned ordinal = i < fine ? b.fine[first + i] : b.coarse[large + i - fine];
         for (unsigned row = 0; row < b.tile_height; row += 4)
            strips += ir_raster_candidate<Compact>(b, r.primitives, r.commands, ordinal,
               p.layer, tx * 16, ty * b.tile_height + row, min(4u, b.tile_height - row),
               tx, ty, Policy::ids(planes[range]));
         unsigned id = ir_bin_original_id<Compact>(Policy::ids(planes[range]), ordinal);
         const ir_primitive &primitive = r.primitives[id];
         const ir_epoch_command &cmd = r.commands[primitive.command];
         if (!cmd.state.depth_write || cmd.state.depth_func == IR_FUNC_NEVER ||
             !(cmd.state.sample_mask & 1u) || primitive.layer != p.layer) continue;
         const ir_viewport_state &v = ((const ir_viewport_state *)(r.arena + cmd.viewports))[primitive.viewport];
         for (unsigned k = 0; k < primitive.count; k++) {
            const ir_setup_triangle &tri = primitive.triangles[k];
            for (unsigned y = ty * b.tile_height; y < min((ty + 1) * b.tile_height, p.state.height); y++)
               for (unsigned x = tx * 16; x < min(tx * 16 + 16, p.state.width); x++) {
                  if (cmd.state.scissor_enable && (x < v.minx || y < v.miny || x >= v.maxx || y >= v.maxy)) continue;
                  fragments += ir_sample_covered(tri, IR_PRIMITIVE_TRIANGLE, x * 256 + 128, y * 256 + 128);
               }
         }
      }
   }
   for (unsigned shift = 32; shift; shift /= 2) {
      fragments += __shfl_down(fragments, shift);
      strips += __shfl_down(strips, shift);
   }
   if (!(threadIdx.x & (IR_WAVE_SIZE - 1u))) {
      atomicAdd(stats + 4, strips);
      atomicAdd(stats + 5, fragments);
   }
   if (!threadIdx.x) {
      atomicAdd(stats + 6, (unsigned long long)(refs != 0));
      atomicMax(stats + 7, refs);
      unsigned bucket = refs == 0 ? 0 : refs <= 4 ? 1 : refs <= 16 ? 2 :
                        refs <= 64 ? 3 : refs <= 256 ? 4 : refs <= 1024 ? 5 : 6;
      atomicAdd(stats + 8 + bucket, 1ull);
   }
}

extern "C" __global__ void
ir_depth_bin_census_kernel(const ir_frame_plane *planes, unsigned long long *stats)
{
   ir_depth_bin_census<false>(planes, stats);
}
#if IR_COMPACT_BIN_VARIANTS
extern "C" __global__ void
ir_depth_bin_census_kernel_compact(const ir_compact_plane *planes, unsigned long long *stats)
{
   ir_depth_bin_census<true>(planes, stats);
}
#endif

/* Single-sample depth-only raster keeps each pixel resident in a register.
 * Each wave owns a 16x4 strip and independently merges the stable fine and
 * large lists. No shader dispatch, color storage or fragment redistribution.
 */
template<bool Compact = false>
static __device__ __forceinline__ void
ir_raster_depth_execute(const typename ir_bin_policy<Compact>::Plane *planes,
                        unsigned tile_x, unsigned tile_y)
{
   using Policy = ir_bin_policy<Compact>;
   const ir_frame_plane &p = Policy::parent(*planes);
   const ir_raster_state &target = p.state;
   if (tile_x >= p.bins.tiles_x || tile_y >= p.bins.tiles_y)
      return;
   if (!ir_state_valid(target)) {
      atomicOr(p.error, IR_RASTER_ERROR_STATE);
      return;
   }
   if (*p.error || !p.depth || p.layer >= target.depth_layers)
      return;
   unsigned x = tile_x * 16 + threadIdx.x % 16;
   unsigned y = tile_y * p.bins.tile_height + threadIdx.x / 16;
   bool live = x < target.width && y < target.height;
   unsigned char *ptr = live ? p.depth + (size_t)p.layer * target.depth_layer_stride +
      (size_t)y * target.depth_stride + (size_t)x * ir_depth_bytes(target.depth_format) : nullptr;
   float depth = ptr ? ir_load_depth(ptr, target.depth_format) : 1.f;
   bool dirty = false;
   unsigned lane = threadIdx.x & (IR_WAVE_SIZE - 1u);
   const unsigned long long wave_lanes = __ballot(true);
   unsigned row = (threadIdx.x & ~(IR_WAVE_SIZE - 1u)) / 16;
   unsigned rows = min(IR_WAVE_SIZE / 16u, p.bins.tile_height - min(row, p.bins.tile_height));
   unsigned ranges;
   if constexpr (Compact)
      ranges = ir_compact_ranges(planes[0]);
   else
      ranges = max(p.raster_ranges, 1u);
   for (unsigned range = 0; range < ranges; range++) {
      const ir_frame_plane &r = Policy::parent(planes[range]);
      const ir_bins &bins = Policy::bins(planes[range]);
      unsigned tile = tile_y * bins.tiles_x + tile_x;
      unsigned regions = bins.regions_x * bins.regions_y;
      bool region_live = !bins.sparse || r.active_region_marks[
         (tile_y / 8) * bins.regions_x + tile_x / 8];
      size_t tile_slot = bins.sparse ? (size_t)tile * 2 : tile;
      unsigned long long at = region_live ? bins.tiles[tile_slot] : 0;
      unsigned long long end = region_live ? bins.tiles[tile_slot + 1] : 0;
      unsigned long long large = bins.offsets[regions * bins.chunks];
      unsigned long long large_end = bins.offsets[(regions + 1) * bins.chunks];
      while (__ballot(at < end || large < large_end) & wave_lanes) {
         unsigned b = large < large_end ? bins.coarse[large] : ~0u;
         unsigned long long index = at + lane;
         unsigned candidate = index < end ? bins.fine[index] : ~0u;
         unsigned long long fine = __ballot(candidate < b) & wave_lanes;
         bool take = candidate < b;
         if (fine) {
            at += __popcll(fine);
         } else {
            candidate = b;
            take = lane == 0;
            large++;
         }
         unsigned long long pending = __ballot(take &&
            ir_raster_candidate<Compact>(bins, r.primitives, r.commands, candidate, p.layer,
               tile_x * 16, tile_y * bins.tile_height + row, rows, tile_x, tile_y,
               Policy::ids(planes[range]))) & wave_lanes;
         while (pending) {
            unsigned source = __ffsll(pending) - 1;
            pending &= pending - 1;
            unsigned id = ir_bin_original_id<Compact>(Policy::ids(planes[range]),
                                                       __shfl(candidate, source));
            const ir_primitive &primitive = r.primitives[id];
            const ir_epoch_command &cmd = r.commands[primitive.command];
            const ir_raster_state &state = cmd.state;
            if (!state.depth_write || state.depth_func == IR_FUNC_NEVER || !(state.sample_mask & 1u))
               continue;
            const ir_viewport_state &viewport =
               ((const ir_viewport_state *)(r.arena + cmd.viewports))[primitive.viewport];
            bool draw_live = live && (!state.scissor_enable ||
               (x >= viewport.minx && y >= viewport.miny && x < viewport.maxx && y < viewport.maxy));
            for (unsigned k = 0; k < primitive.count; k++) {
               const ir_setup_triangle &tri = primitive.triangles[k];
               bool covered = draw_live &&
                  ir_sample_covered(tri, IR_PRIMITIVE_TRIANGLE, x * 256 + 128, y * 256 + 128);
               if (!(__ballot(covered) & wave_lanes))
                  continue;
               if (covered) {
                  float3 bary = ir_pixel_barycentric(tri, state, IR_PRIMITIVE_TRIANGLE, x + .5f, y + .5f);
                  float z = ir_fragment_depth(ir_triangle_depth(tri, bary), state, viewport);
                  if (ir_depth_compare(z, depth, state.depth_func)) {
                     depth = z;
                     dirty = true;
                  }
               }
            }
         }
      }
   }
   if (dirty)
      ir_store_depth(ptr, target.depth_format, depth);
}

extern "C" __global__ __launch_bounds__(IR_RASTER_MAX_THREADS) void
ir_raster_depth_kernel(const ir_frame_plane *planes)
{
   ir_raster_depth_execute<false>(planes + blockIdx.z, blockIdx.x, blockIdx.y);
}

#if IR_COMPACT_BIN_VARIANTS
/* A work item is one wave64 over a 16x4 strip of a primitive's conservative
 * projected bounds. No per-tile primitive loop: hot tiles are distributed
 * across independent work items, with exact monotonic D32 updates. */
static __device__ uint4
ir_depth_work_bounds(const ir_compact_plane &p, unsigned ordinal)
{
   const ir_frame_plane &r = p.plane;
   const ir_primitive &primitive = r.primitives[p.compact_ids[ordinal]];
   const ir_epoch_command &cmd = r.commands[primitive.command];
   const ir_raster_state &s = cmd.state;
   if (!primitive.count || primitive.layer != r.layer || !s.depth_write ||
       s.depth_func == IR_FUNC_NEVER || !(s.sample_mask & 1))
      return uint4{0,0,0,0};
   float x0 = __builtin_inff(), y0 = x0, x1 = -x0, y1 = x1;
   for (unsigned k = 0; k < primitive.count; k++)
      for (unsigned j = 0; j < 3; j++) {
         x0 = fminf(x0, primitive.triangles[k].sx[j]);
         y0 = fminf(y0, primitive.triangles[k].sy[j]);
         x1 = fmaxf(x1, primitive.triangles[k].sx[j]);
         y1 = fmaxf(y1, primitive.triangles[k].sy[j]);
      }
   const ir_viewport_state &v = ((const ir_viewport_state *)(r.arena + cmd.viewports))[primitive.viewport];
   /* Match ir_raster_candidate's allowance for fixed-point snapping. */
   int ix0 = max(0, (int)ceilf(x0 - .5f - 1.f/64.f));
   int iy0 = max(0, (int)ceilf(y0 - .5f - 1.f/64.f));
   int ix1 = min((int)s.width, (int)floorf(x1 - .5f + 1.f/64.f) + 1);
   int iy1 = min((int)s.height, (int)floorf(y1 - .5f + 1.f/64.f) + 1);
   if (s.scissor_enable) {
      ix0 = max(ix0, (int)v.minx); iy0 = max(iy0, (int)v.miny);
      ix1 = min(ix1, (int)v.maxx); iy1 = min(iy1, (int)v.maxy);
   }
   if (ix0 >= ix1 || iy0 >= iy1) return uint4{0,0,0,0};
   return uint4{(unsigned)ix0 / 16, (unsigned)iy0 / 4,
                ((unsigned)ix1 + 15) / 16, ((unsigned)iy1 + 3) / 4};
}

extern "C" __global__ void
ir_depth_work_count(const ir_compact_plane *planes)
{
   const ir_compact_plane &p = planes[0];
   unsigned i = blockIdx.x * 256 + threadIdx.x;
   unsigned total = *p.compact_total;
   /* Offsets past the survivors are never read: only blocks holding
    * survivors count (block-uniform exit). */
   if (blockIdx.x * 256 >= total) return;
   unsigned long long n = 0;
   if (i < total) {
      uint4 b = ir_depth_work_bounds(p, i);
      n = (unsigned long long)(b.z - b.x) * (b.w - b.y);
   }
   __shared__ unsigned long long sums[256];
   sums[threadIdx.x] = n;
   __syncthreads();
   for (unsigned stride = 1; stride < 256; stride *= 2) {
      unsigned long long other = threadIdx.x >= stride ? sums[threadIdx.x - stride] : 0;
      __syncthreads();
      sums[threadIdx.x] += other;
      __syncthreads();
   }
   if (i < p.compact_capacity)
      p.depth_work_offsets[i] = threadIdx.x ? sums[threadIdx.x - 1] : 0;
   if (!threadIdx.x) p.compact_counts[blockIdx.x] = (unsigned)sums[255];
}

extern "C" __global__ void
ir_depth_work_prefix(const ir_compact_plane *planes)
{
   const ir_compact_plane &p = planes[0];
   unsigned groups = (*p.compact_total + 255) / 256;
   unsigned span = (groups + 255) / 256;
   unsigned first = threadIdx.x * span, end = min(first + span, groups);
   unsigned long long sum = 0;
   for (unsigned i = first; i < end; i++) sum += p.compact_counts[i];
   __shared__ unsigned long long sums[256];
   sums[threadIdx.x] = sum;
   __syncthreads();
   for (unsigned stride = 1; stride < 256; stride *= 2) {
      unsigned long long other = threadIdx.x >= stride ? sums[threadIdx.x - stride] : 0;
      __syncthreads();
      sums[threadIdx.x] += other;
      __syncthreads();
   }
   unsigned long long prefix = threadIdx.x ? sums[threadIdx.x - 1] : 0;
   for (unsigned i = first; i < end; i++) {
      p.depth_work_offsets[i * 256] = prefix;
      prefix += p.compact_counts[i];
   }
   if (!threadIdx.x) p.depth_work_offsets[p.compact_capacity] = sums[255];
}

extern "C" __global__ void
ir_depth_work_prefix_add(const ir_compact_plane *planes)
{
   const ir_compact_plane &p = planes[0];
   unsigned i = blockIdx.x * 256 + threadIdx.x;
   if (blockIdx.x * 256 >= *p.compact_total) return;
   unsigned long long prefix = p.depth_work_offsets[blockIdx.x * 256];
   if (threadIdx.x && i < p.compact_capacity)
      p.depth_work_offsets[i] += prefix;
}

extern "C" __global__ __launch_bounds__(256) void
ir_raster_depth_atomic_kernel(const ir_compact_plane *planes)
{
   const ir_compact_plane &p = planes[0];
   const ir_frame_plane &r = p.plane;
   if (!ir_state_valid(r.state)) {
      atomicOr(r.error, IR_RASTER_ERROR_STATE);
      return;
   }
   if (*r.error || !r.depth || r.layer >= r.state.depth_layers) return;
   unsigned total = *p.compact_total;
   unsigned long long end = p.depth_work_offsets[p.compact_capacity];
   unsigned lane = threadIdx.x & (IR_WAVE_SIZE - 1u);
   unsigned long long first = (unsigned long long)blockIdx.x * 4 + threadIdx.x / IR_WAVE_SIZE;
   for (unsigned long long at = first; at < end; at += (unsigned long long)gridDim.x * 4) {
      unsigned lo = 0, hi = total;
      while (lo < hi) {
         unsigned mid = lo + (hi - lo) / 2;
         if (p.depth_work_offsets[mid] <= at) lo = mid + 1;
         else hi = mid;
      }
      unsigned ordinal = lo - 1;
      uint4 b = ir_depth_work_bounds(p, ordinal);
      unsigned long long local = at - p.depth_work_offsets[ordinal];
      unsigned x = (b.x + local % (b.z - b.x)) * 16 + lane % 16;
      unsigned y = (b.y + local / (b.z - b.x)) * 4 + lane / 16;
      if (x >= r.state.width || y >= r.state.height) continue;
      const ir_primitive &primitive = r.primitives[p.compact_ids[ordinal]];
      const ir_epoch_command &cmd = r.commands[primitive.command];
      const ir_raster_state &s = cmd.state;
      const ir_viewport_state &v = ((const ir_viewport_state *)(r.arena + cmd.viewports))[primitive.viewport];
      if (s.scissor_enable && (x < v.minx || y < v.miny || x >= v.maxx || y >= v.maxy)) continue;
      unsigned *ptr = (unsigned *)(r.depth + (size_t)y * s.depth_stride + (size_t)x * 4);
      for (unsigned k = 0; k < primitive.count; k++) {
         const ir_setup_triangle &tri = primitive.triangles[k];
         if (!ir_sample_covered(tri, IR_PRIMITIVE_TRIANGLE, x * 256 + 128, y * 256 + 128)) continue;
         float3 bary = ir_pixel_barycentric(tri, s, IR_PRIMITIVE_TRIANGLE, x + .5f, y + .5f);
         float z = ir_fragment_depth(ir_triangle_depth(tri, bary), s, v);
         /* Conversion, bias, and viewport clamp are verbatim ordered helpers.
          * CAS comparison handles NaN clears and +/-zero exactly as float
          * depth compare, unlike unsigned atomicMin on arbitrary clear bits. */
         unsigned old = atomicAdd(ptr, 0u);
         while (ir_depth_compare(z, __uint_as_float(old), s.depth_func)) {
            unsigned seen = atomicCAS(ptr, old, __float_as_uint(z));
            if (seen == old) break;
            old = seen;
         }
      }
   }
}

/* Monotonic D32 update of one covered fragment, exactly as the CAS loop of
 * ir_raster_depth_atomic_kernel. Quantized depth is never NaN. For z > +0 a
 * signed integer min (direction 1) or max (direction 2) orders like the float
 * compare against every non-NaN stored value, and agrees for ties. A stored
 * NaN never passes the float compare: the one thread whose atomic replaced it
 * observes it and puts the same bits back, after any later writer's update. */
template<bool Single>
static __device__ __forceinline__ void
ir_depth_atomic_update(unsigned *ptr, float z, unsigned func, unsigned direction, bool clean)
{
   unsigned bits = __float_as_uint(z);
   /* clean: the target held no NaN when the epoch began. Quantized depth is
    * never NaN, so none appears, and the update needs no returned value. */
   if (Single && clean && bits - 1u < 0x7f800000u) {
      if (direction == 1) atomicMin((int *)ptr, (int)bits);
      else atomicMax((int *)ptr, (int)bits);
      return;
   }
   if (Single && bits - 1u < 0x7f800000u) {
      int old = direction == 1 ? atomicMin((int *)ptr, (int)bits) : atomicMax((int *)ptr, (int)bits);
      unsigned u = (unsigned)old;
      if ((u & 0x7fffffffu) > 0x7f800000u && u != bits)
         atomicExch(ptr, u);
      return;
   }
   unsigned old = atomicAdd(ptr, 0u);
   while (ir_depth_compare(z, __uint_as_float(old), func)) {
      unsigned seen = atomicCAS(ptr, old, bits);
      if (seen == old) break;
      old = seen;
   }
}

/* Wave-uniform state of one compacted primitive, loaded once per primitive
 * a wave visits rather than once per work item. */
struct ir_depth_item {
   uint4 b;
   const ir_primitive *primitive;
   const ir_raster_state *s;
   const ir_viewport_state *v;
   ir_setup_triangle tri;
   unsigned count, width, height, stride, func;
   bool scissor;
};

static __device__ __forceinline__ void
ir_depth_item_load(const ir_compact_plane &p, unsigned ordinal, ir_depth_item &it)
{
   const ir_frame_plane &r = p.plane;
   it.b = ir_depth_work_bounds(p, ordinal);
   it.primitive = &r.primitives[p.compact_ids[ordinal]];
   const ir_epoch_command &cmd = r.commands[it.primitive->command];
   it.s = &cmd.state;
   it.v = &((const ir_viewport_state *)(r.arena + cmd.viewports))[it.primitive->viewport];
   it.count = it.primitive->count;
   it.tri = it.primitive->triangles[0];
   it.width = it.s->width;
   it.height = it.s->height;
   it.stride = it.s->depth_stride;
   it.func = it.s->depth_func;
   it.scissor = it.s->scissor_enable;
}

template<bool Single>
static __device__ __forceinline__ void
ir_depth_atomic_fragment(const ir_setup_triangle &tri, const ir_depth_item &it, unsigned *ptr,
                         unsigned x, unsigned y, unsigned direction, bool clean)
{
   if (!ir_sample_covered(tri, IR_PRIMITIVE_TRIANGLE, x * 256 + 128, y * 256 + 128)) return;
   float3 bary = ir_pixel_barycentric(tri, *it.s, IR_PRIMITIVE_TRIANGLE, x + .5f, y + .5f);
   float z = ir_fragment_depth(ir_triangle_depth(tri, bary), *it.s, *it.v);
   ir_depth_atomic_update<Single>(ptr, z, it.func, direction, clean);
}

/* Same work items and per-pixel updates as ir_raster_depth_atomic_kernel, but
 * each wave owns one contiguous range of items: one binary search finds its
 * first primitive, later items advance the (wave-uniform) ordinal linearly,
 * and a primitive's state is loaded once per wave, not once per item. */
template<bool Single, bool NoReturn>
static __device__ __forceinline__ void
ir_raster_depth_atomic_chunk(const ir_compact_plane *planes)
{
   const ir_compact_plane &p = planes[0];
   const ir_frame_plane &r = p.plane;
   if (!ir_state_valid(r.state)) {
      atomicOr(r.error, IR_RASTER_ERROR_STATE);
      return;
   }
   if (*r.error || !r.depth || r.layer >= r.state.depth_layers) return;
   unsigned total = *p.compact_total;
   unsigned long long end = p.depth_work_offsets[p.compact_capacity];
   unsigned lane = threadIdx.x & (IR_WAVE_SIZE - 1u);
   unsigned long long waves = (unsigned long long)gridDim.x * 4;
   unsigned long long wave = (unsigned long long)blockIdx.x * 4 + threadIdx.x / IR_WAVE_SIZE;
   unsigned long long chunk = (end + waves - 1) / waves;
   unsigned long long at = wave * chunk, stop = min(end, at + chunk);
   if (at >= stop) return;
   unsigned lo = 0, hi = total;
   while (lo < hi) {
      unsigned mid = lo + (hi - lo) / 2;
      if (p.depth_work_offsets[mid] <= at) lo = mid + 1;
      else hi = mid;
   }
   unsigned ordinal = lo - 1;
   unsigned long long first = p.depth_work_offsets[ordinal];
   unsigned long long next = ordinal + 1 < total ? p.depth_work_offsets[ordinal + 1] : end;
   ir_depth_item it;
   ir_depth_item_load(p, ordinal, it);
   bool clean = NoReturn && p.depth_nan && !*p.depth_nan;
   for (; at < stop; at++) {
      if (at >= next) {
         do {
            ordinal++;
            first = next;
            next = ordinal + 1 < total ? p.depth_work_offsets[ordinal + 1] : end;
         } while (at >= next);
         ir_depth_item_load(p, ordinal, it);
      }
      unsigned long long local = at - first;
      unsigned x = (it.b.x + local % (it.b.z - it.b.x)) * 16 + lane % 16;
      unsigned y = (it.b.y + local / (it.b.z - it.b.x)) * 4 + lane / 16;
      if (x >= it.width || y >= it.height) continue;
      if (it.scissor && (x < it.v->minx || y < it.v->miny || x >= it.v->maxx || y >= it.v->maxy)) continue;
      unsigned *ptr = (unsigned *)(r.depth + (size_t)y * it.stride + (size_t)x * 4);
      ir_depth_atomic_fragment<Single>(it.tri, it, ptr, x, y, p.depth_atomic, clean);
      for (unsigned k = 1; k < it.count; k++)
         ir_depth_atomic_fragment<Single>(it.primitive->triangles[k], it, ptr, x, y, p.depth_atomic, clean);
   }
}

extern "C" __global__ __launch_bounds__(256) void
ir_raster_depth_atomic_chunk_kernel(const ir_compact_plane *planes)
{
   ir_raster_depth_atomic_chunk<true, true>(planes);
}

extern "C" __global__ __launch_bounds__(256) void
ir_raster_depth_atomic_chunk_return_kernel(const ir_compact_plane *planes)
{
   ir_raster_depth_atomic_chunk<true, false>(planes);
}

extern "C" __global__ __launch_bounds__(256) void
ir_raster_depth_atomic_chunk_cas_kernel(const ir_compact_plane *planes)
{
   ir_raster_depth_atomic_chunk<false, false>(planes);
}

/* Flags a NaN anywhere in the single-layer D32 target (grid strides rows).
 * Runs after the survivor bitmap clear zeroed the flag, before setup. */
extern "C" __global__ __launch_bounds__(256) void
ir_depth_nan_scan(const ir_frame_plane *planes)
{
   const ir_frame_plane &r = planes[0];
   const ir_frame_plane &p = r;
   if (!r.depth || !p.depth_nan) return;
   bool nan = false;
   for (unsigned y = blockIdx.x; y < r.state.height; y += gridDim.x) {
      const unsigned *row = (const unsigned *)(r.depth + (size_t)y * r.state.depth_stride);
      for (unsigned x = threadIdx.x; x < r.state.width; x += 256)
         nan |= (row[x] & 0x7fffffffu) > 0x7f800000u;
   }
   if (__ballot(nan) && !(threadIdx.x & (IR_WAVE_SIZE - 1u))) atomicOr(p.depth_nan, 1u);
}

/* Setup-time depth update of one triangle of an atomic depth epoch: exactly
 * the fragments and monotonic updates ir_raster_depth_atomic_kernel would
 * make for it (same bounds allowance, coverage, depth and scissor). Returns
 * false, leaving it to the work-item raster, when its candidate pixel area
 * exceeds IR_DEPTH_INLINE_PIXELS. Updates commute, so issuing them during
 * setup rather than after compaction leaves the final target unchanged. */
__device__ bool
ir_depth_inline(const ir_frame_plane &plane, const ir_epoch_command &cmd,
                const ir_primitive &primitive, const ir_setup_triangle &tri)
{
   const ir_raster_state &s = cmd.state;
   if (primitive.layer != plane.layer || !s.depth_write || s.depth_func == IR_FUNC_NEVER ||
       !(s.sample_mask & 1))
      return true;
   const ir_viewport_state &v = ((const ir_viewport_state *)(plane.arena + cmd.viewports))[primitive.viewport];
   float x0 = fminf(fminf(tri.sx[0], tri.sx[1]), tri.sx[2]);
   float y0 = fminf(fminf(tri.sy[0], tri.sy[1]), tri.sy[2]);
   float x1 = fmaxf(fmaxf(tri.sx[0], tri.sx[1]), tri.sx[2]);
   float y1 = fmaxf(fmaxf(tri.sy[0], tri.sy[1]), tri.sy[2]);
   int ix0 = max(0, (int)ceilf(x0 - .5f - 1.f/64.f));
   int iy0 = max(0, (int)ceilf(y0 - .5f - 1.f/64.f));
   int ix1 = min((int)min(s.width, plane.state.width), (int)floorf(x1 - .5f + 1.f/64.f) + 1);
   int iy1 = min((int)min(s.height, plane.state.height), (int)floorf(y1 - .5f + 1.f/64.f) + 1);
   if (s.scissor_enable) {
      ix0 = max(ix0, (int)v.minx); iy0 = max(iy0, (int)v.miny);
      ix1 = min(ix1, (int)v.maxx); iy1 = min(iy1, (int)v.maxy);
   }
   if (ix0 >= ix1 || iy0 >= iy1) return true;
   if ((ix1 - ix0) * (iy1 - iy0) > IR_DEPTH_INLINE_PIXELS) return false;
   bool clean = plane.depth_nan && !*plane.depth_nan;
   for (int y = iy0; y < iy1; y++)
      for (int x = ix0; x < ix1; x++) {
         if (!ir_sample_covered(tri, IR_PRIMITIVE_TRIANGLE, x * 256 + 128, y * 256 + 128)) continue;
         float3 bary = ir_pixel_barycentric(tri, s, IR_PRIMITIVE_TRIANGLE, x + .5f, y + .5f);
         float z = ir_fragment_depth(ir_triangle_depth(tri, bary), s, v);
         unsigned *ptr = (unsigned *)(plane.depth + (size_t)y * s.depth_stride + (size_t)x * 4);
         ir_depth_atomic_update<true>(ptr, z, s.depth_func, plane.depth_inline, clean);
      }
   return true;
}
#else
/* Without compact variants no epoch enables depth_inline. */
__device__ bool
ir_depth_inline(const ir_frame_plane &, const ir_epoch_command &,
                const ir_primitive &, const ir_setup_triangle &)
{
   return false;
}
#endif

#if IR_COMPACT_BIN_VARIANTS
extern "C" __global__ __launch_bounds__(IR_RASTER_MAX_THREADS) void
ir_raster_depth_kernel_compact(const ir_compact_plane *planes)
{
   ir_raster_depth_execute<true>(planes + blockIdx.z, blockIdx.x, blockIdx.y);
}
#endif

#if IR_DEVICE_INDIRECT_RASTER
extern "C" __global__ __launch_bounds__(IR_RASTER_MAX_THREADS) void
ir_raster_depth_active_kernel(const ir_frame_plane *planes)
{
   const ir_frame_plane &p = planes[blockIdx.z];
   unsigned count = *p.active_tile_count;
   for (unsigned i = blockIdx.x; i < count; i += gridDim.x) {
      unsigned tile = p.active_tiles[i];
      ir_raster_depth_execute<false>(planes + blockIdx.z, tile % p.bins.tiles_x, tile / p.bins.tiles_x);
      __syncthreads();
   }
}
#endif

/* A preceding raster dispatch owns all destination updates for this epoch.
 * Dense workers reuse the exact tile output conversion/blend helpers, and no
 * later epoch is dispatched until this continuation kernel completes. */
extern "C" __global__ void
ir_fs_split_reset(unsigned char *scratch, const ir_epoch_command *commands)
{
   ((ir_fs_split_queue *)(scratch + commands[0].fs_split_queue))->count = 0;
}

extern "C" __global__ void
ir_fs_split_finish(const unsigned char *arena, unsigned char *scratch,
                   const ir_epoch_command *commands, unsigned *error)
{
   if (*error) return;
   const ir_epoch_command &cmd = commands[0];
   const ir_raster_state &state = cmd.state;
   ir_fs_split_queue *queue = (ir_fs_split_queue *)(scratch + cmd.fs_split_queue);
   unsigned count = min(queue->count, cmd.fs_split_capacity);
   if (!count) return;
   const unsigned char *const *ubos = (const unsigned char *const *)(arena + cmd.ubos[1]);
   const ir_shader_resources *resources = cmd.resources[1] ?
      (const ir_shader_resources *)(arena + cmd.resources[1]) : nullptr;
   const unsigned *records = (const unsigned *)(queue + 1);
   const ir_primitive *primitives = (const ir_primitive *)(scratch + cmd.fs_split_primitives);
   const ir_primitive &primitive = primitives[0];
   const ir_setup_triangle &tri = primitive.triangles[0];
   const float4 *vertices = (const float4 *)(scratch + cmd.output);
   /* Match the raster ABI's 16-column 2x2 quads, including y-neighbours at
    * lane XOR 16. Consecutive records fill every quad of the queried wave. */
   unsigned local_quad = (threadIdx.x / 32) * 8 + (threadIdx.x % 16) / 2;
   unsigned quads = blockDim.x / 4;
   unsigned corner = (threadIdx.x & 1u) | ((threadIdx.x & 16u) >> 3);
   for (unsigned index = blockIdx.x * quads + local_quad; index < count;
        index += gridDim.x * quads) {
      unsigned record = records[index];
      unsigned x = (record & 0x3fffu) * 2 + (corner & 1);
      unsigned y = ((record >> 14) & 0x3fffu) * 2 + (corner >> 1);
      bool covered = (record >> (28 + corner)) & 1u;
      float3 bary = ir_pixel_barycentric(tri, state, IR_PRIMITIVE_TRIANGLE, x + .5f, y + .5f);
      float4 weights = ir_interpolation_weights(tri, bary);
      float reciprocal_w = bary.x * tri.iw[0] + bary.y * tri.iw[1] + bary.z * tri.iw[2];
      float4 color[IR_MAX_RENDER_TARGETS] = {}, secondary = {};
      float depth = 0.f; unsigned mask = covered ? 1 : 0;
      bool keep = ir_run_fs(cmd.fs, vertices, primitive, state, tri,
         make_float3(weights.x, weights.y, weights.z), weights,
         make_float4(x + .5f, y + .5f, ir_triangle_depth(tri, bary), reciprocal_w),
         (tri.top_left & IR_SETUP_FRONT) != 0, color, secondary, depth,
         ir_sample_info{0, mask, .5f, .5f}, mask, ubos, resources,
         ir_draw_id{0,0,0,0,0,state.view_index}, !covered, nullptr, 0, x, y, error);
      if (!covered || !keep) continue;
      for (unsigned rt = 0; rt < state.nr_cbufs; rt++) {
         if (!(state.color_outputs & (1u << rt))) continue;
         const ir_color_state &target = state.cbufs[rt];
         unsigned char *ptr = ir_color_pointer(target, x, y, 1, true, 0);
         if (!ptr) continue;
         ir_color_value value = ir_color_write(color[rt], secondary,
            ir_color_load(ptr, target.bytes), target, state);
         if (target.format == IR_COLOR_RGBX8 || target.format == IR_COLOR_BGRX8)
            value.words[0] |= 0xff000000u;
         ir_color_store(ptr, target.bytes, value);
      }
   }
}

#if IR_COMPACT_BIN_VARIANTS
extern "C" __global__ __launch_bounds__(IR_RASTER_MAX_THREADS) void
ir_raster_vb_kernel_compact(const ir_compact_plane *planes)
{
   ir_raster_vb_body<true>(planes, blockIdx.z, gridDim.z);
}

extern "C" __global__ __launch_bounds__(IR_RASTER_MAX_THREADS) void
ir_raster_vb_batch_kernel_compact(const ir_compact_plane *const *cameras, unsigned slices)
{
   ir_raster_vb_body<true, true>(cameras[blockIdx.z / slices], blockIdx.z % slices, slices);
}

extern "C" __global__ __launch_bounds__(IR_RASTER_MAX_THREADS) IR_RASTER_OCCUPANCY void
ir_vb_replay_kernel_compact(const ir_compact_plane *planes)
{
   ir_vb_replay_body<true>(planes);
}

extern "C" __global__ __launch_bounds__(IR_RASTER_MAX_THREADS) IR_RASTER_OCCUPANCY void
ir_vb_replay_batch_kernel_compact(const ir_compact_plane *const *cameras)
{
   ir_vb_replay_body<true, true>(cameras[blockIdx.z]);
}
#endif
