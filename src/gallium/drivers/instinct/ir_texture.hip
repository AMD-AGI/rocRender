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

static __device__ bool
ir_texture_float(unsigned format)
{
   return (format >= IR_TEXTURE_R16F && format <= IR_TEXTURE_RGBA32F) ||
          format == IR_TEXTURE_Z32F;
}

static __device__ float4
ir_texture_load(const ir_texture &texture, const ir_texture_level &level,
                int x, int y, unsigned layer, unsigned sample = 0)
{
   const unsigned char *p = (const unsigned char *)level.address +
      (unsigned long long)layer * level.layer_stride +
      (unsigned long long)y * level.stride +
      ((unsigned long long)x * texture.sample_count + sample) * texture.bytes;
   if (texture.format >= IR_TEXTURE_R16F && texture.format <= IR_TEXTURE_RGBA32F) {
      bool half = texture.format <= IR_TEXTURE_RGBA16F;
      unsigned components = texture.bytes / (half ? 2 : 4);
      float value[4] = {0.f, 0.f, 0.f, 1.f};
      for (unsigned c = 0; c < components; c++)
         value[c] = half ? ir_half_to_float(((const unsigned short *)p)[c]) :
                           ((const float *)p)[c];
      return make_float4(value[0], value[1], value[2], value[3]);
   }
   if (texture.format == IR_TEXTURE_R8)
      return make_float4(p[0] * (1.0f / 255.0f), 0.f, 0.f, 1.f);
   if (texture.format == IR_TEXTURE_B5G6R5 ||
       texture.format == IR_TEXTURE_B4G4R4A4 ||
       texture.format == IR_TEXTURE_B5G5R5A1) {
      unsigned value = p[0] | ((unsigned)p[1] << 8);
      if (texture.format == IR_TEXTURE_B5G6R5)
         return make_float4((value >> 11) * (1.f / 31.f),
                            ((value >> 5) & 63) * (1.f / 63.f),
                            (value & 31) * (1.f / 31.f), 1.f);
      if (texture.format == IR_TEXTURE_B4G4R4A4)
         return make_float4(((value >> 8) & 15) * (1.f / 15.f),
                            ((value >> 4) & 15) * (1.f / 15.f),
                            (value & 15) * (1.f / 15.f),
                            (value >> 12) * (1.f / 15.f));
      return make_float4(((value >> 10) & 31) * (1.f / 31.f),
                         ((value >> 5) & 31) * (1.f / 31.f),
                         (value & 31) * (1.f / 31.f), (float)(value >> 15));
   }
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
                 int layer, bool shadow, float reference)
{
   if (texture.dimension == 3)
      layer = ir_texture_index(layer, level.depth, sampler.wrap_r, linear);
   x = ir_texture_index(x, level.width, sampler.wrap_s, linear);
   y = texture.dimension == 1 ? 0 :
       ir_texture_index(y, level.height, sampler.wrap_t, linear);
   float4 value;
   if (x < 0 || y < 0 || x >= level.width || y >= level.height ||
       (texture.dimension == 3 && (layer < 0 || (unsigned)layer >= level.depth))) {
      float border[4];
      for (unsigned c = 0; c < 4; c++)
         border[c] = ir_texture_float(texture.format) ? sampler.border[c] :
                     fminf(fmaxf(sampler.border[c], 0.f), 1.f);
      value = make_float4(border[0], border[1], border[2], border[3]);
   } else {
      value = ir_texture_load(texture, level, x, y, layer);
   }
   if (shadow && sampler.compare) {
      float result = ir_shadow_compare(reference, value.x, sampler.compare_func);
      return make_float4(result, result, result, result);
   }
   return value;
}

/* Multisample fetches never apply sampler filtering, wrapping or comparison. */
static __device__ float4
ir_texel_fetch_ms(const ir_texture &texture, int x, int y, int sample)
{
   const ir_texture_level &level = texture.levels[0];
   if (x < 0 || y < 0 || sample < 0 ||
       (unsigned)x >= level.width || (unsigned)y >= level.height ||
       (unsigned)sample >= texture.sample_count)
      return make_float4(0.f, 0.f, 0.f, 0.f);
   return ir_texture_swizzle(texture, ir_texture_load(texture, level, x, y, 0, sample));
}

static __device__ float4
ir_texel_fetch_2d(const ir_texture &texture, int x, int y, int layer, int lod)
{
   if (lod < 0 || (unsigned)lod > texture.last_level || layer < 0)
      return make_float4(0.f, 0.f, 0.f, 0.f);
   const ir_texture_level &level = texture.levels[lod];
   if (x < 0 || y < 0 || (unsigned)x >= level.width || (unsigned)y >= level.height ||
       (unsigned)layer >= (texture.dimension == 3 ? level.depth : texture.layers))
      return make_float4(0.f, 0.f, 0.f, 0.f);
   return ir_texture_swizzle(texture, ir_texture_load(texture, level, x, y, layer));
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
ir_sample_plane(const ir_texture &texture, const ir_sampler &sampler,
                unsigned lod, bool linear, float s, float t, int layer,
                bool shadow, float reference)
{
   const ir_texture_level &level = texture.levels[lod];
   float u = ir_texture_texel(s, sampler.wrap_s, level.width, sampler.unnormalized);
   float v = texture.dimension == 1 ? 0.5f :
      ir_texture_texel(t, sampler.wrap_t, level.height, sampler.unnormalized);

   if (!linear)
      return ir_texture_fetch(texture, sampler, level, false,
                              (int)floorf(u), (int)floorf(v), layer, shadow, reference);

   u -= 0.5f;
   v -= 0.5f;
   int x = (int)floorf(u), y = (int)floorf(v);
   float wx = u - floorf(u), wy = v - floorf(v);
   float4 a = ir_texture_mix(
      ir_texture_fetch(texture, sampler, level, true, x, y, layer, shadow, reference),
      ir_texture_fetch(texture, sampler, level, true, x + 1, y, layer, shadow, reference), wx);
   if (texture.dimension == 1)
      return a;
   float4 b = ir_texture_mix(
      ir_texture_fetch(texture, sampler, level, true, x, y + 1, layer, shadow, reference),
      ir_texture_fetch(texture, sampler, level, true, x + 1, y + 1, layer, shadow, reference), wx);
   return ir_texture_mix(a, b, wy);
}

/* 3D filtering reuses the bilinear plane filter, including border taps. */
static __device__ float4
ir_sample_level(const ir_texture &texture, const ir_sampler &sampler,
                unsigned lod, bool linear, float s, float t, float layer_coord,
                bool shadow, float reference)
{
   if (texture.dimension != 3) {
      float rounded = floorf(layer_coord + 0.5f);
      unsigned layer = (unsigned)fminf(fmaxf(rounded, 0.f), (float)(texture.layers - 1));
      return ir_sample_plane(texture, sampler, lod, linear, s, t, layer, shadow, reference);
   }

   float z = ir_texture_texel(layer_coord, sampler.wrap_r,
                              texture.levels[lod].depth, false);
   if (!linear)
      return ir_sample_plane(texture, sampler, lod, false, s, t,
                             (int)floorf(z), shadow, reference);
   z -= 0.5f;
   int layer = (int)floorf(z);
   return ir_texture_mix(
      ir_sample_plane(texture, sampler, lod, true, s, t, layer, shadow, reference),
      ir_sample_plane(texture, sampler, lod, true, s, t, layer + 1, shadow, reference),
      z - floorf(z));
}

static __device__ float
ir_texture_lod(const ir_texture &texture, const ir_sampler &sampler,
               float dsdx, float dtdx,
                float dsdy, float dtdy, float drdx = 0.f, float drdy = 0.f)
{
   const ir_texture_level &base = texture.levels[0];
   float width = sampler.unnormalized ? 1.0f : (float)base.width;
   float height = texture.dimension == 1 ? 0.0f :
                  sampler.unnormalized ? 1.0f : (float)base.height;
   float dxs = dsdx * width, dxt = dtdx * height;
   float dys = dsdy * width, dyt = dtdy * height;
   float dx2 = dxs * dxs + dxt * dxt;
   float dy2 = dys * dys + dyt * dyt;
   if (texture.dimension == 3) {
      float dxr = drdx * base.depth, dyr = drdy * base.depth;
      dx2 += dxr * dxr;
      dy2 += dyr * dyr;
   }
   return 0.5f * log2f(fmaxf(dx2, dy2));
}

static __device__ float4
ir_sample_2d(const ir_shader_resources *resources, unsigned texture_index,
             unsigned sampler_index, float s, float t, float layer_coord, float lod,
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

   float4 value = ir_sample_level(texture, sampler, level, linear, s, t, layer_coord, shadow, reference);
   if (weight > 0.0f && level < texture.last_level)
      value = ir_texture_mix(value,
         ir_sample_level(texture, sampler, level + 1, linear, s, t, layer_coord, shadow, reference), weight);

   return shadow_scalar ? value : ir_texture_swizzle(texture, value);
}

/* OpenGL face order: +X, -X, +Y, -Y, +Z, -Z. Ties follow llvmpipe. */
static __device__ unsigned
ir_cube_face(float3 p)
{
   float x = fabsf(p.x), y = fabsf(p.y), z = fabsf(p.z);
   unsigned axis = z >= fmaxf(x, y) ? 2 : x > y ? 0 : 1;
   float major = axis == 0 ? p.x : axis == 1 ? p.y : p.z;
   return 2 * axis + (major < 0.f);
}

/* Return signed minor coordinates and the positive major coordinate. */
static __device__ float3
ir_cube_coords(float3 p, unsigned face)
{
   switch (face) {
   case 0: return make_float3(-p.z, -p.y, p.x);
   case 1: return make_float3(p.z, -p.y, -p.x);
   case 2: return make_float3(p.x, p.z, p.y);
   case 3: return make_float3(p.x, -p.z, -p.y);
   case 4: return make_float3(p.x, -p.y, p.z);
   default: return make_float3(-p.x, -p.y, -p.z);
   }
}

static __device__ float2
ir_cube_project(float3 p, unsigned face)
{
   float3 q = ir_cube_coords(p, face);
   return make_float2(0.5f * (q.x / q.z + 1.f),
                      0.5f * (q.y / q.z + 1.f));
}

/* Differentiate the quotient on this fragment's face, never face IDs or
 * already projected neighboring coordinates (which jump at cube edges).
 */
static __device__ float
ir_cube_lod(const ir_texture &texture, const ir_sampler &sampler,
            float3 p, float3 dx, float3 dy, unsigned face)
{
   float3 q = ir_cube_coords(p, face);
   float3 x = ir_cube_coords(dx, face), y = ir_cube_coords(dy, face);
   float s = q.x / q.z, t = q.y / q.z;
   float scale = 0.5f / q.z;
   return ir_texture_lod(texture, sampler,
                         (x.x - s * x.z) * scale,
                         (x.y - t * x.z) * scale,
                         (y.x - s * y.z) * scale,
                         (y.y - t * y.z) * scale);
}
