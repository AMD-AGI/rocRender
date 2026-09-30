/* Normalized coordinates are reduced before conversion to integer texels. */
static __device__ float
ir_texture_coord(float s, unsigned wrap)
{
   if (!isfinite(s))
      return 0.0f;

   switch (wrap) {
   case IR_WRAP_REPEAT:
      return fmodf(s, 1.0f);
   case IR_WRAP_MIRROR:
      return fmodf(s, 2.0f);
   case IR_WRAP_CLAMP:
   case IR_WRAP_EDGE:
      return fminf(fmaxf(s, 0.0f), 1.0f);
   default:
      return fminf(fmaxf(s, -1.0f), 2.0f);
   }
}

/* Rectangle coordinates are already in texels; avoid divide/multiply rounding. */
static __device__ float
ir_texture_texel(float s, unsigned wrap, unsigned size, bool unnormalized)
{
   if (!unnormalized)
      return ir_texture_coord(s, wrap) * size;
   if (!isfinite(s))
      return 0.0f;
   float low = wrap == IR_WRAP_BORDER ? -1.0f : 0.0f;
   float high = wrap == IR_WRAP_BORDER ? size + 1.0f : (float)size;
   return fminf(fmaxf(s, low), high);
}

static __device__ int
ir_texture_index(int i, unsigned size, unsigned wrap, bool linear)
{
   if (wrap == IR_WRAP_REPEAT) {
      int r = i % (int)size;
      return r < 0 ? r + size : r;
   }
   if (wrap == IR_WRAP_MIRROR) {
      int period = 2 * (int)size;
      int r = i % period;
      if (r < 0)
         r += period;
      return r < size ? r : period - 1 - r;
   }
   if (wrap == IR_WRAP_EDGE || (wrap == IR_WRAP_CLAMP && !linear))
      return min(max(i, 0), (int)size - 1);
   return i;
}

static __device__ float4
ir_texture_load(const ir_texture &texture, const ir_texture_level &level,
                int x, int y)
{
   const unsigned char *p = (const unsigned char *)level.address +
      (unsigned long long)y * level.stride + (unsigned long long)x * texture.bytes;
   if (texture.format == IR_TEXTURE_R8)
      return make_float4(p[0] * (1.0f / 255.0f), 0.f, 0.f, 1.f);
   if (texture.format >= IR_TEXTURE_Z16) {
      float depth;
      if (texture.format == IR_TEXTURE_Z16)
         depth = __fdiv_rn((float)*(const unsigned short *)p, 65535.f);
      else if (texture.format == IR_TEXTURE_Z24)
         depth = __fdiv_rn((float)(*(const unsigned *)p & 0xffffffu), 16777215.f);
      else
         depth = *(const float *)p;
      return make_float4(depth, 0.f, 0.f, 1.f);
   }
   bool bgra = texture.format == IR_TEXTURE_BGRA8 ||
               texture.format == IR_TEXTURE_BGRX8;
   bool opaque = texture.format == IR_TEXTURE_RGBX8 ||
                 texture.format == IR_TEXTURE_BGRX8;
   return make_float4(p[bgra ? 2 : 0] * (1.0f / 255.0f),
                     p[1] * (1.0f / 255.0f),
                     p[bgra ? 0 : 2] * (1.0f / 255.0f),
                     opaque ? 1.0f : p[3] * (1.0f / 255.0f));
}

static __device__ float4
ir_texture_swizzle(const ir_texture &texture, float4 value)
{
   float channels[6] = {value.x, value.y, value.z, value.w, 0.0f, 1.0f};
   return make_float4(channels[texture.swizzle[0]], channels[texture.swizzle[1]],
                     channels[texture.swizzle[2]], channels[texture.swizzle[3]]);
}

/* PIPE_FUNC_* compares reference against the depth sample, before filtering. */
static __device__ float
ir_shadow_compare(float reference, float depth, unsigned func)
{
   switch (func) {
   case 0: return 0.f;
   case 1: return reference < depth;
   case 2: return reference == depth;
   case 3: return reference <= depth;
   case 4: return reference > depth;
   case 5: return reference != depth;
   case 6: return reference >= depth;
   default: return 1.f;
   }
}

static __device__ float4
ir_texture_fetch(const ir_texture &texture, const ir_sampler &sampler,
                 const ir_texture_level &level, bool linear, int x, int y,
                 bool shadow, float reference)
{
   x = ir_texture_index(x, level.width, sampler.wrap_s, linear);
   y = ir_texture_index(y, level.height, sampler.wrap_t, linear);
   float4 value;
   if (x < 0 || y < 0 || x >= level.width || y >= level.height) {
      float border[4];
      for (unsigned c = 0; c < 4; c++)
         border[c] = texture.format == IR_TEXTURE_Z32F ? sampler.border[c] :
                     fminf(fmaxf(sampler.border[c], 0.f), 1.f);
      value = make_float4(border[0], border[1], border[2], border[3]);
   } else {
      value = ir_texture_load(texture, level, x, y);
   }
   if (shadow && sampler.compare) {
      float result = ir_shadow_compare(reference, value.x, sampler.compare_func);
      return make_float4(result, result, result, result);
   }
   return value;
}

static __device__ float4
ir_texel_fetch_2d(const ir_texture &texture, int x, int y, int lod)
{
   if (lod < 0 || (unsigned)lod > texture.last_level)
      return make_float4(0.f, 0.f, 0.f, 0.f);
   const ir_texture_level &level = texture.levels[lod];
   if (x < 0 || y < 0 || (unsigned)x >= level.width || (unsigned)y >= level.height)
      return make_float4(0.f, 0.f, 0.f, 0.f);
   return ir_texture_swizzle(texture, ir_texture_load(texture, level, x, y));
}

static __device__ float4
ir_texture_mix(float4 a, float4 b, float w)
{
   return make_float4(a.x * (1.0f - w) + b.x * w,
                     a.y * (1.0f - w) + b.y * w,
                     a.z * (1.0f - w) + b.z * w,
                     a.w * (1.0f - w) + b.w * w);
}

static __device__ float4
ir_sample_level(const ir_texture &texture, const ir_sampler &sampler,
                unsigned lod, bool linear, float s, float t,
                bool shadow, float reference)
{
   const ir_texture_level &level = texture.levels[lod];
   float u = ir_texture_texel(s, sampler.wrap_s, level.width, sampler.unnormalized);
   float v = ir_texture_texel(t, sampler.wrap_t, level.height, sampler.unnormalized);

   if (!linear)
      return ir_texture_fetch(texture, sampler, level, false,
                              (int)floorf(u), (int)floorf(v), shadow, reference);

   u -= 0.5f;
   v -= 0.5f;
   int x = (int)floorf(u), y = (int)floorf(v);
   float wx = u - floorf(u), wy = v - floorf(v);
   float4 a = ir_texture_mix(
      ir_texture_fetch(texture, sampler, level, true, x, y, shadow, reference),
      ir_texture_fetch(texture, sampler, level, true, x + 1, y, shadow, reference), wx);
   float4 b = ir_texture_mix(
      ir_texture_fetch(texture, sampler, level, true, x, y + 1, shadow, reference),
      ir_texture_fetch(texture, sampler, level, true, x + 1, y + 1, shadow, reference), wx);
   return ir_texture_mix(a, b, wy);
}

static __device__ float
ir_texture_lod(const ir_texture &texture, const ir_sampler &sampler,
               float dsdx, float dtdx,
                float dsdy, float dtdy)
{
   const ir_texture_level &base = texture.levels[0];
   float width = sampler.unnormalized ? 1.0f : (float)base.width;
   float height = sampler.unnormalized ? 1.0f : (float)base.height;
   float rho = fmaxf(fmaxf(fabsf(dsdx), fabsf(dsdy)) * width,
                     fmaxf(fabsf(dtdx), fabsf(dtdy)) * height);
   return log2f(rho);
}

static __device__ float4
ir_sample_2d(const ir_shader_resources *resources, unsigned texture_index,
             unsigned sampler_index, float s, float t, float lod,
             bool shadow, bool shadow_scalar, float reference)
{
   const ir_texture &texture = resources->textures[texture_index];
   const ir_sampler &sampler = resources->samplers[sampler_index];
   if (shadow && texture.format != IR_TEXTURE_Z32F)
      reference = fminf(fmaxf(reference, 0.f), 1.f);
   bool linear = sampler.min_linear;
   unsigned level = 0;
   float weight = 0.0f;

   if (sampler.mip_filter != IR_MIP_NONE ||
       sampler.min_linear != sampler.mag_linear) {
      lod += sampler.lod_bias;
      lod = fmaxf(fminf(lod, sampler.max_lod), sampler.min_lod);
      bool minify = lod > 0.0f;
      linear = minify ? sampler.min_linear : sampler.mag_linear;
      if (minify && sampler.mip_filter != IR_MIP_NONE) {
         lod = fminf(fmaxf(lod, 0.0f), (float)texture.last_level);
         if (sampler.mip_filter == IR_MIP_NEAREST) {
            /* The lower level wins the half-integer tie. */
            level = (unsigned)fmaxf(ceilf(lod + 0.5f) - 1.0f, 0.0f);
         } else {
            level = (unsigned)floorf(lod);
            weight = lod - level;
         }
      }
   }

   float4 value = ir_sample_level(texture, sampler, level, linear, s, t, shadow, reference);
   if (weight > 0.0f && level < texture.last_level)
      value = ir_texture_mix(value,
         ir_sample_level(texture, sampler, level + 1, linear, s, t, shadow, reference), weight);

   return shadow_scalar ? value : ir_texture_swizzle(texture, value);
}
