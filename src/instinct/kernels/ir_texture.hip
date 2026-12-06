/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

/* NIR-known shape and operation traits. Negative boolean traits and dimension
 * zero retain the descriptor/argument-driven path for generic callers. Formats,
 * filtering, wrapping and LOD clamps deliberately remain descriptor state.
 * FragmentFast admits the small UNORM sampler only in fragment-stage callers.
 */
template <unsigned Dim = 0, int Cube = -1, int Array = -1,
          int Shadow = -1, int ShadowScalar = -1, int Offsets = -1,
          int ShaderBias = -1, bool FragmentFast = false>
struct ir_texture_traits {
   static constexpr bool fragment_fast = FragmentFast;
   template <class Texture>
   static __device__ unsigned dimension(const Texture &texture)
   { return Dim ? Dim : texture.dimension; }
   template <class Texture>
   static __device__ bool cube(const Texture &texture)
   { return Cube < 0 ? texture.cube : Cube != 0; }
   static __device__ bool shadow(bool value)
   { return Shadow < 0 ? value : Shadow != 0; }
   static __device__ bool shadow_scalar(bool value)
   { return ShadowScalar < 0 ? value : ShadowScalar != 0; }
   static __device__ int offset(int value)
   { return Offsets == 0 ? 0 : value; }
   static __device__ float bias(float value)
   { return ShaderBias == 0 ? 0.f : value; }
   static __device__ float layer(float value)
   { return Array == 0 && Dim != 3 && Cube == 0 ? 0.f : value; }
};

/* Immutable per-call state. Levels remain addressed lazily, after LOD and
 * tap validity checks; only the small texture header is snapshotted. */
struct ir_sample_texture {
   const ir_texture_level *levels;
   unsigned last_level, layers, dimension, sample_count;
   unsigned format, bytes, cube, srgb;
   unsigned swizzle[4];
   bool unorm8;
};

/* Shape and storage admission is checked before constructing this header.
 * Constant members let the shared inline footprint discard cube/3D/MSAA/BC
 * handling without duplicating its coordinate or interpolation arithmetic. */
struct ir_fast_sample_texture {
   const ir_texture_level *levels;
   unsigned last_level, format, bytes, srgb;
   unsigned swizzle[4];
   bool unorm8;
   static constexpr unsigned layers = 1, dimension = 2, sample_count = 1, cube = 0;
};

template <class Texture>
static __device__ bool
ir_texture_compressed(const Texture &texture)
{
#ifdef IR_ENABLE_BC
   return texture.format & IR_FORMAT_BC;
#else
   return false;
#endif
}

static __device__ bool
ir_texture_compressed(const ir_fast_sample_texture &texture)
{
   return false;
}

template <class Texture>
static __device__ bool
ir_texture_integer(const Texture &texture)
{
   return IR_TEXTURE_IS_INTEGER(texture.format);
}

static __device__ bool
ir_texture_integer(const ir_fast_sample_texture &texture)
{
   return false;
}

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
   case IR_WRAP_MIRROR_EDGE:
      return fminf(fabsf(s), 1.0f);
   case IR_WRAP_CLAMP:
   case IR_WRAP_EDGE:
      return fminf(fmaxf(s, 0.0f), 1.0f);
   default:
      return fminf(fmaxf(s, -1.0f), 2.0f);
   }
}

/* Rectangle coordinates are already in texels; avoid divide/multiply rounding. */
static __device__ float
ir_texture_texel(float s, unsigned wrap, unsigned size, bool unnormalized, int offset = 0)
{
   if (!isfinite(s))
      s = 0.f;
   float texel;
   if (!unnormalized && (wrap == IR_WRAP_REPEAT || wrap == IR_WRAP_MIRROR))
      texel = ir_texture_coord(s, wrap) * size + offset;
   else {
      /* Apply texel offsets before clamping coordinates. Restrict only values
       * too far outside for the offset to bring them back into the image.
       */
      float limit = (float)size + fabsf((float)offset) + 1.f;
      texel = fminf(fmaxf(unnormalized ? s : s * size, -limit), limit) + offset;
      if (wrap == IR_WRAP_MIRROR_EDGE)
         texel = fabsf(texel);
      float low = wrap == IR_WRAP_BORDER ? -1.f : 0.f;
      float high = wrap == IR_WRAP_BORDER ? size + 1.f : (float)size;
      texel = fminf(fmaxf(texel, low), high);
   }
   return texel;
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
   if (wrap == IR_WRAP_MIRROR_EDGE)
      i = i < 0 ? ~i : i;
   if (wrap == IR_WRAP_EDGE || wrap == IR_WRAP_MIRROR_EDGE || (wrap == IR_WRAP_CLAMP && !linear))
      return min(max(i, 0), (int)size - 1);
   return i;
}

static __device__ bool
ir_texture_float(unsigned format)
{
   return format == IR_TEXTURE_Z32F || format == IR_FORMAT_R11G11B10F ||
          format == IR_FORMAT_RGB9E5 ||
#ifdef IR_ENABLE_BC
          ((format & IR_FORMAT_BC) && ((format & IR_FORMAT_BC_TYPE) == 8 ||
                                      (format & IR_FORMAT_BC_TYPE) == 9)) ||
#endif
          ((format & IR_TEXTURE_BUFFER) &&
           (format & IR_TEXTURE_BUFFER_TYPE) == IR_TEXTURE_BUFFER_FLOAT);
}

/* Decode an already addressed texel (or BC block). Addressing is shared by
 * the bilinear footprint, while all format completion remains in one codec. */
template <class Texture>
static __device__ __attribute__((always_inline)) float4
ir_texture_decode(const Texture &texture, const unsigned char *p, int x, int y)
{
#ifdef IR_ENABLE_BC
   if (texture.format & IR_FORMAT_BC) {
      float4 value = ir_bc_decode(p, x & 3, y & 3, texture.format);
      return texture.srgb ? ir_srgb_decode(value) : value;
   }
#endif
   if (texture.format & IR_TEXTURE_STENCIL) {
      unsigned offset = texture.format & IR_TEXTURE_STENCIL_OFFSET;
      return make_float4(__uint_as_float(p[offset]), 0.f, 0.f, __uint_as_float(1u));
   }
   if (texture.format & IR_TEXTURE_BUFFER) {
      unsigned bytes = texture.format & 7u;
      unsigned components = (texture.format >> 4) & 7u;
      if ((texture.format & IR_TEXTURE_BUFFER_TYPE) == IR_TEXTURE_BUFFER_FLOAT && components == 4) {
         /* Vector loads need stronger alignment than the byte codec. Preserve
          * arbitrary texel alignment and storage permutations in the fallback. */
         if (bytes == 4 && !((unsigned long long)p & 15u))
            return ir_plain_order(*(const float4 *)p, texture.format);
         if (bytes == 2 && !((unsigned long long)p & 7u)) {
            unsigned long long raw = *(const unsigned long long *)p;
            return ir_plain_order(make_float4(
               ir_plain_channel_decode((unsigned)raw & 0xffffu, texture.format),
               ir_plain_channel_decode((unsigned)(raw >> 16) & 0xffffu, texture.format),
               ir_plain_channel_decode((unsigned)(raw >> 32) & 0xffffu, texture.format),
               ir_plain_channel_decode((unsigned)(raw >> 48), texture.format)), texture.format);
         }
      }
      return ir_plain_decode(p, texture.format);
   }
   /* ROCm packed codec codegen can drop the raw R/B copy on the RGB10A2UI
    * branch of the dynamic packed codec. Specialize integer bit transport. */
   if (texture.format == IR_FORMAT_RGB10A2UI)
      return ir_packed_decode(*(const unsigned *)p, IR_FORMAT_RGB10A2UI);
   if (texture.format == IR_FORMAT_BGR10A2UI)
      return ir_packed_decode(*(const unsigned *)p, IR_FORMAT_BGR10A2UI);
   if (texture.format >= IR_FORMAT_R11G11B10F && texture.format <= IR_FORMAT_PACKED_LAST)
      return ir_packed_decode(texture.bytes == 1 ? *p : texture.bytes == 2 ? *(const unsigned short *)p : *(const unsigned *)p, texture.format);
   if (texture.format >= IR_TEXTURE_B5G6R5 &&
       texture.format <= IR_TEXTURE_B5G5R5A1) {
      unsigned value = p[0] | ((unsigned)p[1] << 8);
      return ir_unpack_color(value, texture.format);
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
   unsigned packed = p[0] | ((unsigned)p[1] << 8) |
                     ((unsigned)p[2] << 16) | ((unsigned)p[3] << 24);
   float4 value = ir_unpack_color(packed, texture.format);
   return texture.srgb ? ir_srgb8_decode(packed, texture.format, value.w) : value;
}


/* Reuse the exact codec with a compile-time format, rather than carrying the
 * full packed/depth/integer/BC decoder into every hot tap. Alignment fallbacks
 * and the sRGB8 LUT are consequently identical to the generic decoder. */
template <unsigned Format>
struct ir_fast_decode_texture {
   static constexpr unsigned format = Format;
   static constexpr unsigned bytes = (Format & IR_TEXTURE_BUFFER) ? Format & 7u : 4;
   unsigned srgb;
};

static __device__ __attribute__((always_inline)) float4
ir_texture_decode(const ir_fast_sample_texture &texture, const unsigned char *p, int x, int y)
{
#define IR_FAST_DECODE(F) case F: return ir_texture_decode(ir_fast_decode_texture<F>{texture.srgb}, p, x, y)
   switch (texture.format) {
   IR_FAST_DECODE(IR_TEXTURE_RGBA8);
   IR_FAST_DECODE(IR_TEXTURE_BGRA8);
   IR_FAST_DECODE(IR_TEXTURE_RGBX8);
   IR_FAST_DECODE(IR_TEXTURE_BGRX8);
   IR_FAST_DECODE(IR_TEXTURE_BUFFER | 0x11u);
   IR_FAST_DECODE(IR_TEXTURE_BUFFER | 0x21u);
   }
#undef IR_FAST_DECODE
   __builtin_unreachable(); /* ir_sample_2d admission lists these exact formats. */
}

template <class Texture>
static __device__ __attribute__((always_inline)) float4
ir_texture_load(const Texture &texture, const ir_texture_level &level,
                int x, int y, unsigned layer, unsigned sample = 0)
{
#ifdef IR_ENABLE_BC
   if (ir_texture_compressed(texture)) {
      const unsigned char *block = (const unsigned char *)level.address +
         (unsigned long long)layer * level.layer_stride +
         (unsigned long long)(y >> 2) * level.stride + (unsigned long long)(x >> 2) * texture.bytes;
      return ir_texture_decode(texture, block, x, y);
   }
#endif
   const unsigned char *p = (const unsigned char *)level.address +
      (unsigned long long)layer * level.layer_stride +
      (unsigned long long)y * level.stride +
      ((unsigned long long)x * texture.sample_count + sample) * texture.bytes;
   return ir_texture_decode(texture, p, x, y);
}

/* Image coordinates never wrap. Validate signed coordinates before any
 * address arithmetic; each descriptor names exactly one level/layer range.
 */
static __device__ unsigned char *
ir_image_pointer(const ir_texture &image, int x, int y, int z, int sample)
{
   const ir_texture_level &level = image.levels[0];
   if (!level.address || x < 0 || y < 0 || z < 0 || sample < 0 ||
       (unsigned)sample >= image.sample_count ||
       (unsigned)x >= level.width || (unsigned)y >= level.height ||
       (unsigned)z >= (image.dimension == 3 ? level.depth : image.layers))
      return nullptr;
   return (unsigned char *)level.address + (unsigned long long)z * level.layer_stride +
      (unsigned long long)y * level.stride +
      ((unsigned long long)x * image.sample_count + sample) * image.bytes;
}

template <typename T = unsigned>
static __device__ bool
ir_image_atomic_valid(const ir_texture &image, const unsigned char *ptr,
                      bool exchange)
{
   if (!ptr || ((unsigned long long)ptr & (sizeof(T) - 1)) || image.bytes != sizeof(T))
      return false;
   if (sizeof(T) == 8)
      return image.format == IR_FORMAT_R64UI || image.format == IR_FORMAT_R64I;
   /* Float exchange is a bit-preserving 32-bit exchange, not float arithmetic.
    * Other image atomic operations retain integer-only format admission. */
   return image.format == (IR_TEXTURE_BUFFER | IR_TEXTURE_BUFFER_UINT | 0x14u) ||
          image.format == (IR_TEXTURE_BUFFER | IR_TEXTURE_BUFFER_SINT | 0x14u) ||
          (exchange && image.format == (IR_TEXTURE_BUFFER | IR_TEXTURE_BUFFER_FLOAT | 0x14u));
}

/* 64-bit images hold one raw R64 texel; loads complete as (r, 0, 0, 1).
 * Invalid texels and non-R64 views read zero and ignore stores. */
static __device__ bool
ir_image_valid64(const ir_texture &image, const unsigned char *ptr)
{
   return ptr && !((unsigned long long)ptr & 7u) && image.bytes == 8 &&
      (image.format == IR_FORMAT_R64UI || image.format == IR_FORMAT_R64I);
}

static __device__ unsigned long long
ir_image_load64(const ir_texture &image, const unsigned char *ptr)
{
   return ir_image_valid64(image, ptr) ? *(const volatile unsigned long long *)ptr : 0ull;
}

static __device__ void
ir_image_store64(const ir_texture &image, unsigned char *ptr, unsigned long long value)
{
   if (ir_image_valid64(image, ptr))
      *(volatile unsigned long long *)ptr = value;
}

/* Snapshot through volatile bytes so coherent loads cannot be hoisted across
 * shader barriers. Reuse the texture codec, without sampler swizzles/filtering.
 */
static __device__ float4
ir_image_load(const ir_texture &image, const unsigned char *ptr)
{
   if (!image.levels[0].address)
      return make_float4(0.f, 0.f, 0.f, 0.f);
   /* Invalid texels have zero stored components, then undergo the same format
    * completion as valid loads (including absent alpha and integer bit types).
    */
   alignas(16) unsigned char texel[16] = {};
   if (ptr) {
      if (image.bytes % 4 == 0 && !((unsigned long long)ptr & 3u)) {
         for (unsigned w = 0; w < image.bytes / 4; w++)
            ((unsigned *)texel)[w] = ((const volatile unsigned *)ptr)[w];
      } else {
         for (unsigned b = 0; b < image.bytes; b++)
            texel[b] = ((const volatile unsigned char *)ptr)[b];
      }
   }
   ir_texture_level level = {};
   level.address = (unsigned long long)texel;
   return ir_texture_load(image, level, 0, 0, 0);
}

/* Plain image formats use the same channel representation as texture loads.
 * Integer values travel through float4 as bit patterns, never conversions.
 */
static __device__ void
ir_image_store(const ir_texture &image, unsigned char *ptr, float4 value)
{
   if (!ptr)
      return;
   if (image.format <= IR_TEXTURE_BGRX8) {
      unsigned channels[4];
      float values[4] = {value.x, value.y, value.z, value.w};
      for (unsigned c = 0; c < 4; c++)
         channels[c] = (unsigned)__float2int_rn(fminf(fmaxf(values[c], 0.f), 1.f) * 255.f);
      if (image.format & 1) { unsigned r = channels[0]; channels[0] = channels[2]; channels[2] = r; }
      *(volatile unsigned *)ptr = channels[0] | (channels[1] << 8) | (channels[2] << 16) | (channels[3] << 24);
      return;
   }
   if (image.format == IR_FORMAT_R11G11B10F || (image.format == IR_FORMAT_RGB10A2 || image.format == IR_FORMAT_BGR10A2) ||
       (image.format == IR_FORMAT_RGB10A2UI || image.format == IR_FORMAT_BGR10A2UI) || IR_FORMAT_IS_PACKED16(image.format) || image.format == IR_FORMAT_ALPHA8) {
      if (image.bytes == 1)
         *ptr = ir_packed_encode(value, image.format);
      else if (image.bytes == 2)
         *(volatile unsigned short *)ptr = ir_packed_encode(value, image.format);
      else
         *(volatile unsigned *)ptr = ir_packed_encode(value, image.format);
      return;
   }
   if (image.format >= IR_TEXTURE_B5G6R5 && image.format <= IR_TEXTURE_B5G5R5A1) {
      *(volatile unsigned short *)ptr = ir_pack_color(value, image.format);
      return;
   }
   unsigned bytes = image.format & 7u;
   unsigned channels = (image.format >> 4) & 7u;
   value = ir_plain_order(value, image.format);
   float v[4] = {value.x, value.y, value.z, value.w};
   for (unsigned c = 0; c < channels; c++) {
      unsigned raw = ir_plain_channel_encode(v[c], image.format);
      if (bytes == 4 && !((unsigned long long)ptr & 3u))
         ((volatile unsigned *)ptr)[c] = raw;
      else if (bytes == 2 && !((unsigned long long)ptr & 1u))
         ((volatile unsigned short *)ptr)[c] = raw;
      else
         for (unsigned b = 0; b < bytes; b++)
            ((volatile unsigned char *)ptr)[c * bytes + b] = raw >> (8 * b);
   }
}

template <class Texture>
static __device__ float4
ir_texture_swizzle(const Texture &texture, float4 value)
{
   bool integer = ir_texture_integer(texture);
   float channels[6] = {value.x, value.y, value.z, value.w, 0.0f,
                        integer ? __uint_as_float(1u) : 1.0f};
   return make_float4(channels[texture.swizzle[0]], channels[texture.swizzle[1]],
                     channels[texture.swizzle[2]], channels[texture.swizzle[3]]);
}

/* IR_FUNC_* compares reference against the depth sample, before filtering. */
static __device__ float
ir_shadow_compare(float reference, float depth, unsigned func)
{
   switch (func) {
   case IR_FUNC_NEVER: return 0.f;
   case IR_FUNC_LESS: return reference < depth;
   case IR_FUNC_EQUAL: return reference == depth;
   case IR_FUNC_LEQUAL: return reference <= depth;
   case IR_FUNC_GREATER: return reference > depth;
   case IR_FUNC_NOTEQUAL: return reference != depth;
   case IR_FUNC_GEQUAL: return reference >= depth;
   default: return 1.f;
   }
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

/* Reconstruct a direction for a face-local tap, then reuse cube projection. */
static __device__ float3
ir_cube_direction(float s, float t, unsigned face)
{
   switch (face) {
   case 0: return make_float3(1.f, -t, -s);
   case 1: return make_float3(-1.f, -t, s);
   case 2: return make_float3(s, 1.f, t);
   case 3: return make_float3(s, -1.f, -t);
   case 4: return make_float3(s, -t, 1.f);
   default: return make_float3(-s, -t, -1.f);
   }
}

template <class Traits = ir_texture_traits<>, class Texture = ir_texture>
static __device__ float4
ir_cube_tap(const Texture &texture, const ir_sampler &sampler,
            const ir_texture_level &level, int x, int y, unsigned face,
            bool shadow, float reference)
{
   shadow = Traits::shadow(shadow);
   unsigned cube_base = face - face % 6;
   face %= 6;
   int size = level.width;
   if (x < 0 || y < 0 || x >= size || y >= size) {
      float3 direction = ir_cube_direction(2.f * (x + .5f) / size - 1.f,
                                          2.f * (y + .5f) / size - 1.f, face);
      face = ir_cube_face(direction);
      float2 coord = ir_cube_project(direction, face);
      x = min(max((int)floorf(coord.x * size), 0), size - 1);
      y = min(max((int)floorf(coord.y * size), 0), size - 1);
   }
   float4 value = ir_texture_load(texture, level, x, y, cube_base + face);
   if (shadow && sampler.compare) {
      float result = ir_shadow_compare(reference, value.x, sampler.compare_func);
      return make_float4(result, result, result, result);
   }
   return value;
}

template <class Traits = ir_texture_traits<>, class Texture = ir_texture>
static __device__ float4
ir_cube_fetch(const Texture &texture, const ir_sampler &sampler,
              const ir_texture_level &level, int x, int y, unsigned face,
              bool shadow, float reference)
{
   shadow = Traits::shadow(shadow);
   int size = level.width;
   if ((x < 0 || x >= size) && (y < 0 || y >= size)) {
      /* The missing fourth corner tap is the mean of the three real taps.
       * Comparison filtering compares those taps before taking the mean.
       */
      int cx = min(max(x, 0), size - 1), cy = min(max(y, 0), size - 1);
      float4 a = ir_cube_tap<Traits>(texture, sampler, level, cx, cy, face, shadow, reference);
      float4 b = ir_cube_tap<Traits>(texture, sampler, level, x, cy, face, shadow, reference);
      float4 c = ir_cube_tap<Traits>(texture, sampler, level, cx, y, face, shadow, reference);
      return make_float4((a.x + b.x + c.x) * (1.f / 3.f),
                         (a.y + b.y + c.y) * (1.f / 3.f),
                         (a.z + b.z + c.z) * (1.f / 3.f),
                         (a.w + b.w + c.w) * (1.f / 3.f));
   }
   return ir_cube_tap<Traits>(texture, sampler, level, x, y, face, shadow, reference);
}

/* Border conversion is independent of the tap coordinates. */
template <class Texture>
static __device__ __attribute__((always_inline)) float4
ir_texture_border(const Texture &texture, const ir_sampler &sampler)
{
   float border[4];
   for (unsigned c = 0; c < 4; c++) {
      if (IR_TEXTURE_IS_INTEGER(texture.format))
         border[c] = __uint_as_float(ir_integer_clamp(__float_as_uint(sampler.border[c]),
            (texture.format == IR_FORMAT_RGB10A2UI || texture.format == IR_FORMAT_BGR10A2UI) ? (c == 3 ? 2 : 10) :
               (texture.format & IR_TEXTURE_STENCIL) ? 8 : (texture.format & 7u) * 8,
            (texture.format & IR_TEXTURE_BUFFER_TYPE) == IR_TEXTURE_BUFFER_SINT));
      else if (texture.format == IR_FORMAT_R11G11B10F)
         border[c] = fmaxf(sampler.border[c], 0.f);
      else if (texture.format == IR_FORMAT_RGB9E5)
         border[c] = fminf(fmaxf(sampler.border[c], 0.f), 65408.f);
      else
         border[c] = ir_texture_float(texture.format) ? sampler.border[c] :
                     fminf(fmaxf(sampler.border[c],
                        (texture.format & IR_TEXTURE_BUFFER_TYPE) == IR_TEXTURE_BUFFER_SNORM ?
                        -1.f : 0.f), 1.f);
   }
   return make_float4(border[0], border[1], border[2], border[3]);
}

static __device__ __attribute__((always_inline)) float4
ir_texture_border(const ir_fast_sample_texture &texture, const ir_sampler &sampler)
{
   float border[4];
   for (unsigned c = 0; c < 4; c++)
      border[c] = fminf(fmaxf(sampler.border[c], 0.f), 1.f);
   return make_float4(border[0], border[1], border[2], border[3]);
}

template <class Traits = ir_texture_traits<>, class Texture = ir_texture>
static __device__ __attribute__((always_inline)) float4
ir_texture_fetch(const Texture &texture, const ir_sampler &sampler,
                 const ir_texture_level &level, bool linear, int x, int y,
                 int layer, bool shadow, float reference, bool gather = false)
{
   shadow = Traits::shadow(shadow);
   bool seamless = Traits::cube(texture) && sampler.seamless_cube;
   if (seamless && linear && gather)
      return ir_cube_tap<Traits>(texture, sampler, level, x, y, layer, shadow, reference);
   if (seamless && linear)
      return ir_cube_fetch<Traits>(texture, sampler, level, x, y, layer, shadow, reference);
   if (Traits::dimension(texture) == 3)
      layer = ir_texture_index(layer, level.depth, sampler.wrap_r, linear);
   x = ir_texture_index(x, level.width, seamless ? IR_WRAP_EDGE : sampler.wrap_s, linear);
   y = Traits::dimension(texture) == 1 ? 0 :
       ir_texture_index(y, level.height, seamless ? IR_WRAP_EDGE : sampler.wrap_t, linear);
   float4 value;
   if (x < 0 || y < 0 || x >= level.width || y >= level.height ||
       (Traits::dimension(texture) == 3 && (layer < 0 || (unsigned)layer >= level.depth))) {
      value = ir_texture_border(texture, sampler);
   } else {
      value = ir_texture_load(texture, level, x, y, layer);
   }
   if (shadow && sampler.compare) {
      float result = ir_shadow_compare(reference, value.x, sampler.compare_func);
      return make_float4(result, result, result, result);
   }
   return value;
}

/* The ordinary bilinear footprint wraps each axis once and shares row bases.
 * Seamless cube edges retain the original per-tap face/corner handling. */
template <class Traits = ir_texture_traits<>, class Texture = ir_texture>
static __device__ __attribute__((always_inline)) void
ir_texture_fetch_quad(const Texture &texture, const ir_sampler &sampler,
                      const ir_texture_level &level, int x, int y, int layer,
                      bool shadow, float reference, float4 (&taps)[4])
{
   shadow = Traits::shadow(shadow);
   bool one_d = Traits::dimension(texture) == 1;
   bool seamless = Traits::cube(texture) && sampler.seamless_cube;
   if (seamless && (x < 0 || y < 0 || x + 1 >= level.width ||
                   y + (one_d ? 0 : 1) >= level.width)) {
      taps[0] = ir_texture_fetch<Traits>(texture, sampler, level, true, x, y, layer, shadow, reference);
      taps[1] = ir_texture_fetch<Traits>(texture, sampler, level, true, x + 1, y, layer, shadow, reference);
      if (!one_d) {
         taps[2] = ir_texture_fetch<Traits>(texture, sampler, level, true, x, y + 1, layer, shadow, reference);
         taps[3] = ir_texture_fetch<Traits>(texture, sampler, level, true, x + 1, y + 1, layer, shadow, reference);
      }
      return;
   }

   /* Seamless interior taps bypass sampler wraps, just like ir_cube_tap. */
   int ix[2] = {x, x + 1}, iy[2] = {y, y + 1};
   if (!seamless) {
      ix[0] = ir_texture_index(x, level.width, sampler.wrap_s, true);
      ix[1] = ir_texture_index(x + 1, level.width, sampler.wrap_s, true);
      iy[0] = one_d ? 0 : ir_texture_index(y, level.height, sampler.wrap_t, true);
      if (!one_d)
         iy[1] = ir_texture_index(y + 1, level.height, sampler.wrap_t, true);
      if (Traits::dimension(texture) == 3)
         layer = ir_texture_index(layer, level.depth, sampler.wrap_r, true);
   }
   bool layer_valid = seamless || Traits::dimension(texture) != 3 ||
      (layer >= 0 && (unsigned)layer < level.depth);
   bool vx[2] = {ix[0] >= 0 && (unsigned)ix[0] < level.width,
                 ix[1] >= 0 && (unsigned)ix[1] < level.width};
   bool vy[2] = {layer_valid && iy[0] >= 0 && (unsigned)iy[0] < level.height,
                 !one_d && layer_valid && iy[1] >= 0 && (unsigned)iy[1] < level.height};
   /* Cube tap validity is face-local (width on both axes), not height. */
   if (seamless) {
      vx[0] = vx[1] = vy[0] = true;
      vy[1] = !one_d;
   }
   float4 border = {};
   if (!(vx[0] && vx[1] && vy[0] && (one_d || vy[1])))
      border = ir_texture_border(texture, sampler);

   bool compressed = ir_texture_compressed(texture);
   unsigned long long dx[2] = {
      (compressed ? (unsigned long long)(ix[0] >> 2) : (unsigned long long)ix[0] * texture.sample_count) * texture.bytes,
      (compressed ? (unsigned long long)(ix[1] >> 2) : (unsigned long long)ix[1] * texture.sample_count) * texture.bytes};
   /* Keep addresses as integers until a valid tap is selected: border rows
    * need not name allocated storage, and must never be dereferenced. */
   unsigned long long base = level.address + (unsigned long long)(unsigned)layer * level.layer_stride;
   unsigned long long rows[2] = {
      base + (unsigned long long)(compressed ? iy[0] >> 2 : iy[0]) * level.stride,
      base + (unsigned long long)(compressed ? iy[1] >> 2 : iy[1]) * level.stride};
#pragma unroll
   for (unsigned row = 0; row < 2; row++) {
      if (row == 1 && one_d)
         break;
#pragma unroll
      for (unsigned col = 0; col < 2; col++) {
         float4 value = border;
         if (vx[col] && vy[row])
            value = ir_texture_decode(texture, (const unsigned char *)(rows[row] + dx[col]), ix[col], iy[row]);
         if (shadow && sampler.compare) {
            float result = ir_shadow_compare(reference, value.x, sampler.compare_func);
            value = make_float4(result, result, result, result);
         }
         taps[2 * row + col] = value;
      }
   }
}

/* Robust fetches replace stored components with zero before format completion
 * and view swizzling. Null descriptors instead return zero in every component.
 */
static __device__ float4
ir_texture_zero(const ir_texture &texture)
{
   if (!texture.levels[0].address)
      return make_float4(0.f, 0.f, 0.f, 0.f);
#ifdef IR_ENABLE_BC
   /* A zero compressed block is not a zero texel (BC1 RGBA, for example,
    * decodes opaque black). Complete the format's channels, not its encoding.
    */
   if (texture.format & IR_FORMAT_BC) {
      unsigned type = texture.format & IR_FORMAT_BC_TYPE;
      bool alpha = type == 1 || type == 2 || type == 3 || type == 10;
      return ir_texture_swizzle(texture, make_float4(0.f, 0.f, 0.f, alpha ? 0.f : 1.f));
   }
#endif
   return ir_texture_swizzle(texture, ir_image_load(texture, nullptr));
}

/* Multisample fetches never apply sampler filtering, wrapping or comparison. */
static __device__ float4
ir_texel_fetch_ms(const ir_texture &texture, int x, int y, int layer, int sample)
{
   const ir_texture_level &level = texture.levels[0];
   if (x < 0 || y < 0 || layer < 0 || (unsigned)layer >= texture.layers || sample < 0 ||
       (unsigned)x >= level.width || (unsigned)y >= level.height ||
       (unsigned)sample >= texture.sample_count)
      return ir_texture_zero(texture);
   return ir_texture_swizzle(texture, ir_texture_load(texture, level, x, y, layer, sample));
}

template <class Traits = ir_texture_traits<>>
static __device__ float4
ir_texel_fetch_2d(const ir_texture &texture, int x, int y, int layer, int lod)
{
   if (lod < 0 || (unsigned)lod > texture.last_level || layer < 0)
      return ir_texture_zero(texture);
   const ir_texture_level &level = texture.levels[lod];
   if (x < 0 || y < 0 || (unsigned)x >= level.width || (unsigned)y >= level.height ||
       (unsigned)layer >= (Traits::dimension(texture) == 3 ? level.depth : texture.layers))
      return ir_texture_zero(texture);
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

/* UNORM8 filtering follows the common 8-bit subtexel / UNORM8-result
 * contract used by Mesa's packed sampler path. Keep floating, depth, sRGB
 * and comparison filtering in floating point. Each separable interpolation
 * rounds to nearest-even before the next axis, independent of shader use. */
template <class Traits = ir_texture_traits<>, class Texture = ir_texture>
static __device__ bool
ir_texture_unorm8_eligible(const Texture &texture,
                             const ir_sampler &sampler, bool shadow)
{
   shadow = Traits::shadow(shadow);
   /* Match Mesa's packed sampler eligibility. Border colors and seamless
    * cube corner taps can be fractional, so retain float filtering there. */
   bool simple_s = sampler.wrap_s == IR_WRAP_REPEAT || sampler.wrap_s == IR_WRAP_EDGE;
   bool simple_t = sampler.wrap_t == IR_WRAP_REPEAT || sampler.wrap_t == IR_WRAP_EDGE;
   bool simple_r = sampler.wrap_r == IR_WRAP_REPEAT || sampler.wrap_r == IR_WRAP_EDGE;
   return sampler.max_anisotropy <= 1.0f && simple_s && (Traits::dimension(texture) == 1 || simple_t) &&
      (Traits::dimension(texture) != 3 || simple_r) &&
      !(Traits::cube(texture) && sampler.seamless_cube) && !shadow && !texture.srgb &&
      (texture.format == IR_TEXTURE_RGBA8 || texture.format == IR_TEXTURE_BGRA8 ||
       texture.format == IR_TEXTURE_RGBX8 || texture.format == IR_TEXTURE_BGRX8 ||
       ((texture.format & IR_TEXTURE_BUFFER) && !(texture.format & IR_TEXTURE_BUFFER_TYPE) &&
        (texture.format & 15u) == 1 && ((texture.format >> 4) & 7u) <= 2));
}

template <class Traits = ir_texture_traits<>>
static __device__ bool
ir_texture_uses_unorm8_filter(const ir_texture &texture,
                             const ir_sampler &sampler, bool shadow)
{
   return ir_texture_unorm8_eligible<Traits>(texture, sampler, shadow);
}

template <class Traits = ir_texture_traits<>>
static __device__ bool
ir_texture_uses_unorm8_filter(const ir_sample_texture &texture,
                             const ir_sampler &sampler, bool shadow)
{
   return texture.unorm8;
}

template <class Traits = ir_texture_traits<>>
static __device__ bool
ir_texture_uses_unorm8_filter(const ir_fast_sample_texture &texture,
                             const ir_sampler &sampler, bool shadow)
{
   return texture.unorm8;
}

static __device__ float4
ir_texture_mix_unorm8(float4 a, float4 b, float w)
{
   unsigned weight = (unsigned)nearbyintf(w * 256.f);
   float v[4], av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
   for (unsigned c = 0; c < 4; c++) {
      int ai = (int)nearbyintf(av[c] * 255.f);
      int bi = (int)nearbyintf(bv[c] * 255.f);
      int product = (bi - ai) * (int)weight;
      int rounded = (product + 127 + ((product >> 8) & 1)) >> 8;
      v[c] = (float)(ai + rounded) * (1.f / 255.f);
   }
   return make_float4(v[0], v[1], v[2], v[3]);
}

template <class Traits = ir_texture_traits<>, class Texture = ir_texture>
static __device__ __attribute__((always_inline)) float4
ir_sample_plane(const Texture &texture, const ir_sampler &sampler,
                unsigned lod, bool linear, float s, float t, int layer,
                bool shadow, float reference, int offset_s = 0, int offset_t = 0)
{
   shadow = Traits::shadow(shadow);
   offset_s = Traits::offset(offset_s);
   offset_t = Traits::offset(offset_t);
   const ir_texture_level &level = texture.levels[lod];
   unsigned wrap_s = (Traits::cube(texture) && sampler.seamless_cube) ? IR_WRAP_EDGE : sampler.wrap_s;
   unsigned wrap_t = (Traits::cube(texture) && sampler.seamless_cube) ? IR_WRAP_EDGE : sampler.wrap_t;
   float u = ir_texture_texel(s, wrap_s, level.width, sampler.unnormalized, offset_s);
   float v = Traits::dimension(texture) == 1 ? 0.5f :
      ir_texture_texel(t, wrap_t, level.height, sampler.unnormalized, offset_t);

   if (!linear) {
      /* Resolve nearest ties at a fixed subtexel precision, just as for
       * linear filtering below. Interpolation can put an exact texel edge
       * on either side by a few ulps (notably for reversed blit bounds);
       * flooring those unquantized values makes the tie depend on the row.
       * Nearest uses texel edges, so do not subtract the linear half texel.
       */
      u = nearbyintf(u * 256.f) * (1.f / 256.f);
      v = nearbyintf(v * 256.f) * (1.f / 256.f);
      return ir_texture_fetch<Traits>(texture, sampler, level, false,
                              (int)floorf(u), (int)floorf(v), layer, shadow, reference);
   }

   u -= 0.5f;
   v -= 0.5f;
   bool unorm8 = ir_texture_uses_unorm8_filter<Traits>(texture, sampler, shadow);
   if (unorm8) {
      /* Quantize before choosing taps: a rounded fraction of 256 carries
       * into the next texel, including negative/border coordinates. */
      u = nearbyintf(u * 256.f) * (1.f / 256.f);
      v = nearbyintf(v * 256.f) * (1.f / 256.f);
   }
   int x = (int)floorf(u), y = (int)floorf(v);
   float wx = u - floorf(u), wy = v - floorf(v);
   float4 taps[4];
   ir_texture_fetch_quad<Traits>(texture, sampler, level, x, y, layer, shadow, reference, taps);
   float4 a0 = taps[0], a1 = taps[1];
   float4 a = unorm8 ? ir_texture_mix_unorm8(a0, a1, wx) : ir_texture_mix(a0, a1, wx);
   if (Traits::dimension(texture) == 1)
      return a;
   float4 b0 = taps[2], b1 = taps[3];
   float4 b = unorm8 ? ir_texture_mix_unorm8(b0, b1, wx) : ir_texture_mix(b0, b1, wx);
   return unorm8 ? ir_texture_mix_unorm8(a, b, wy) : ir_texture_mix(a, b, wy);
}

/* 3D filtering reuses the bilinear plane filter, including border taps. */
template <class Traits = ir_texture_traits<>, class Texture = ir_texture>
static __device__ __attribute__((always_inline)) float4
ir_sample_level(const Texture &texture, const ir_sampler &sampler,
                unsigned lod, bool linear, float s, float t, float layer_coord,
                bool shadow, float reference, int offset_s = 0, int offset_t = 0, int offset_r = 0)
{
   shadow = Traits::shadow(shadow);
   offset_s = Traits::offset(offset_s);
   offset_t = Traits::offset(offset_t);
   offset_r = Traits::offset(offset_r);
   layer_coord = Traits::layer(layer_coord);
   if (Traits::dimension(texture) != 3) {
      float rounded = floorf(layer_coord + 0.5f);
      unsigned layer = (unsigned)fminf(fmaxf(rounded, 0.f), (float)(texture.layers - 1));
      return ir_sample_plane<Traits>(texture, sampler, lod, linear, s, t, layer, shadow, reference, offset_s, offset_t);
   }

   float z = ir_texture_texel(layer_coord, sampler.wrap_r,
                              texture.levels[lod].depth, false, offset_r);
   if (!linear)
      return ir_sample_plane<Traits>(texture, sampler, lod, false, s, t,
                             (int)floorf(z), shadow, reference, offset_s, offset_t);
   z -= 0.5f;
   if (ir_texture_uses_unorm8_filter<Traits>(texture, sampler, shadow))
      z = nearbyintf(z * 256.f) * (1.f / 256.f);
   int layer = (int)floorf(z);
   float4 a = ir_sample_plane<Traits>(texture, sampler, lod, true, s, t, layer, shadow, reference, offset_s, offset_t);
   float4 b = ir_sample_plane<Traits>(texture, sampler, lod, true, s, t, layer + 1, shadow, reference, offset_s, offset_t);
   float weight = z - floorf(z);
   return ir_texture_uses_unorm8_filter<Traits>(texture, sampler, shadow) ?
      ir_texture_mix_unorm8(a, b, weight) : ir_texture_mix(a, b, weight);
}

/* Mesa's sampling LOD uses an exponent/mantissa approximation. LOD queries
 * retain the accurate logarithm required for their unclamped lambda result. */
static __device__ float
ir_texture_fast_log2(float rho)
{
   unsigned bits = __float_as_uint(rho);
   return (float)((int)(bits >> 23) - 128) +
          __uint_as_float((bits & 0x7fffffu) | 0x3f800000u);
}

template <class Traits = ir_texture_traits<>>
static __device__ float
ir_texture_lod(const ir_texture &texture, const ir_sampler &sampler,
               float dsdx, float dtdx,
                float dsdy, float dtdy, float drdx = 0.f, float drdy = 0.f,
                bool query = false)
{
#pragma clang fp contract(off)
   const ir_texture_level &base = texture.levels[0];
   float width = sampler.unnormalized ? 1.0f : (float)base.width;
   float height = Traits::dimension(texture) == 1 ? 0.0f :
                  sampler.unnormalized ? 1.0f : (float)base.height;
   float dxs = dsdx * width, dxt = dtdx * height;
   float dys = dsdy * width, dyt = dtdy * height;
   float dx2 = dxs * dxs + dxt * dxt;
   float dy2 = dys * dys + dyt * dyt;
   if (Traits::dimension(texture) == 3) {
      float dxr = drdx * base.depth, dyr = drdy * base.depth;
      dx2 += dxr * dxr;
      dy2 += dyr * dyr;
   }
   float rho = fmaxf(dx2, dy2);
   /* Nearest mip selection must retain its exact half-integer boundary. */
   return 0.5f * (query || sampler.mip_filter != IR_MIP_LINEAR ?
                    log2f(rho) : ir_texture_fast_log2(rho));
}

/* Clamp the combined texture/shader bias before adding the footprint LOD. */
static __device__ float
ir_texture_lod_bias(const ir_sampler &sampler, float shader_bias)
{
   return fminf(fmaxf(sampler.lod_bias + shader_bias, -IR_MAX_LOD_BIAS), IR_MAX_LOD_BIAS);
}

template <class Traits = ir_texture_traits<>>
static __device__ float4
ir_sample_2d_generic(const ir_texture &descriptor, const ir_sampler &sampler_descriptor,
             float s, float t, float layer_coord, float lod,
             bool shadow, bool shadow_scalar, float reference,
             int offset_s = 0, int offset_t = 0, int offset_r = 0,
             float shader_bias = 0.0f)
{
   shadow = Traits::shadow(shadow);
   shadow_scalar = Traits::shadow_scalar(shadow_scalar);
   offset_s = Traits::offset(offset_s);
   offset_t = Traits::offset(offset_t);
   offset_r = Traits::offset(offset_r);
   shader_bias = Traits::bias(shader_bias);
   layer_coord = Traits::layer(layer_coord);
   const ir_sampler sampler = sampler_descriptor;
   ir_sample_texture texture = {
      descriptor.levels, descriptor.last_level, descriptor.layers,
      Traits::dimension(descriptor), descriptor.sample_count,
      descriptor.format, descriptor.bytes, Traits::cube(descriptor), descriptor.srgb,
      {descriptor.swizzle[0], descriptor.swizzle[1], descriptor.swizzle[2], descriptor.swizzle[3]},
      false
   };
   texture.unorm8 = ir_texture_unorm8_eligible<Traits>(texture, sampler, shadow);
   if (shadow && texture.format != IR_TEXTURE_Z32F)
      reference = fminf(fmaxf(reference, 0.f), 1.f);
   bool linear = sampler.min_linear;
   unsigned level = 0;
   float weight = 0.0f;

   if (sampler.mip_filter != IR_MIP_NONE ||
       sampler.min_linear != sampler.mag_linear) {
      lod += ir_texture_lod_bias(sampler, shader_bias);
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

   if (IR_TEXTURE_IS_INTEGER(texture.format)) {
      linear = false;
      weight = 0.0f;
   }
   float4 value = ir_sample_level<Traits>(texture, sampler, level, linear, s, t, layer_coord, shadow, reference, offset_s, offset_t, offset_r);
   if (weight > 0.0f && level < texture.last_level) {
      float4 next = ir_sample_level<Traits>(texture, sampler, level + 1, linear, s, t, layer_coord, shadow, reference, offset_s, offset_t, offset_r);
      /* Mesa's packed mip path truncates the fractional LOD weight; spatial
       * coordinate weights above instead round before selecting texels. */
      float mip_weight = floorf(weight * 256.f) * (1.f / 256.f);
      value = ir_texture_uses_unorm8_filter<Traits>(texture, sampler, shadow) ?
         ir_texture_mix_unorm8(value, next, mip_weight) : ir_texture_mix(value, next, weight);
   }

   return shadow_scalar ? value : ir_texture_swizzle(texture, value);
}

/* Descriptor indices can be nonuniform in both graphics and RT. Do not use
 * readfirstlane here: a lane must admit its own descriptor and operation. For
 * ordinary uniform bindings this branch is uniform without changing semantics.
 * Leave generic sampling's inlining policy unchanged. Outlining that path can
 * change float contraction/NaN propagation and force caller ABI spills.
 * Float formats deliberately retain the generic arithmetic and decoder.
 */
template <class Traits = ir_texture_traits<>>
static __device__ __attribute__((always_inline)) float4
ir_sample_2d(const ir_texture &descriptor, const ir_sampler &sampler,
             float s, float t, float layer_coord, float lod,
             bool shadow, bool shadow_scalar, float reference,
             int offset_s = 0, int offset_t = 0, int offset_r = 0,
             float shader_bias = 0.0f)
{
   /* Keep compute/RT callers on the original sampler without even constructing
    * fast-path state: their already large shaders cannot afford its live set. */
   if constexpr (!Traits::fragment_fast)
      return ir_sample_2d_generic<Traits>(descriptor, sampler, s, t, layer_coord, lod,
         shadow, shadow_scalar, reference, offset_s, offset_t, offset_r, shader_bias);

   shadow = Traits::shadow(shadow);
   shadow_scalar = Traits::shadow_scalar(shadow_scalar);
   offset_s = Traits::offset(offset_s);
   offset_t = Traits::offset(offset_t);
   offset_r = Traits::offset(offset_r);
   shader_bias = Traits::bias(shader_bias);
   unsigned format = descriptor.format;
   bool rgba8 = format <= IR_TEXTURE_BGRX8 && descriptor.bytes == 4;
   bool rg8 = (format == (IR_TEXTURE_BUFFER | 0x11u) && descriptor.bytes == 1) ||
              (format == (IR_TEXTURE_BUFFER | 0x21u) && descriptor.bytes == 2);
   bool wrap_s = sampler.wrap_s == IR_WRAP_REPEAT || sampler.wrap_s == IR_WRAP_EDGE ||
                 sampler.wrap_s == IR_WRAP_MIRROR || sampler.wrap_s == IR_WRAP_MIRROR_EDGE || sampler.wrap_s == IR_WRAP_CLAMP;
   bool wrap_t = sampler.wrap_t == IR_WRAP_REPEAT || sampler.wrap_t == IR_WRAP_EDGE ||
                 sampler.wrap_t == IR_WRAP_MIRROR || sampler.wrap_t == IR_WRAP_MIRROR_EDGE || sampler.wrap_t == IR_WRAP_CLAMP;
   bool fast = Traits::dimension(descriptor) == 2 && !Traits::cube(descriptor) &&
      descriptor.layers == 1 && descriptor.sample_count == 1 &&
      !shadow && !offset_r && wrap_s && wrap_t &&
      (rgba8 || rg8) &&
      (sampler.mip_filter == IR_MIP_NONE || sampler.mip_filter == IR_MIP_NEAREST ||
       descriptor.last_level == 0);
   if (!fast)
      return ir_sample_2d_generic<Traits>(descriptor, sampler, s, t, layer_coord, lod,
         shadow, shadow_scalar, reference, offset_s, offset_t, offset_r, shader_bias);

   /* Preserve S/T offsets in the shared coordinate path, including offsets
    * applied before clamping. NIR-known no-offset calls still fold to zero. */
   using FastTraits = ir_texture_traits<2, 0, 0, 0, -1, -1>;
   ir_fast_sample_texture texture = {
      descriptor.levels, descriptor.last_level, format, descriptor.bytes, descriptor.srgb,
      {descriptor.swizzle[0], descriptor.swizzle[1], descriptor.swizzle[2], descriptor.swizzle[3]},
      false
   };
   texture.unorm8 = ir_texture_unorm8_eligible<FastTraits>(texture, sampler, false);
   bool linear = sampler.min_linear;
   unsigned level = 0;
   /* Same bias, clamps, min/mag choice and nearest-mip tie as the fallback.
    * A one-level image cannot have a second mip even with linear mip filtering.
    */
   if (sampler.mip_filter != IR_MIP_NONE || sampler.min_linear != sampler.mag_linear) {
      lod += ir_texture_lod_bias(sampler, shader_bias);
      lod = fmaxf(fminf(lod, sampler.max_lod), sampler.min_lod);
      bool minify = lod > 0.0f;
      linear = minify ? sampler.min_linear : sampler.mag_linear;
      if (minify && sampler.mip_filter == IR_MIP_NEAREST) {
         lod = fminf(fmaxf(lod, 0.0f), (float)texture.last_level);
         level = (unsigned)fmaxf(ceilf(lod + 0.5f) - 1.0f, 0.0f);
      }
   }
   float4 value = ir_sample_plane<FastTraits>(texture, sampler, level, linear,
                                             s, t, 0, false, reference, offset_s, offset_t);
   return shadow_scalar ? value : ir_texture_swizzle(texture, value);
}

template <class Traits = ir_texture_traits<>>
static __device__ float4
ir_sample_2d(const ir_shader_resources *resources, unsigned texture_index,
             unsigned sampler_index, float s, float t, float layer_coord, float lod,
             bool shadow, bool shadow_scalar, float reference,
             int offset_s = 0, int offset_t = 0, int offset_r = 0,
             float shader_bias = 0.0f)
{
   shadow = Traits::shadow(shadow);
   shadow_scalar = Traits::shadow_scalar(shadow_scalar);
   offset_s = Traits::offset(offset_s);
   offset_t = Traits::offset(offset_t);
   offset_r = Traits::offset(offset_r);
   shader_bias = Traits::bias(shader_bias);
   layer_coord = Traits::layer(layer_coord);
   return ir_sample_2d<Traits>(resources->textures[texture_index], resources->samplers[sampler_index],
                       s, t, layer_coord, lod, shadow, shadow_scalar, reference,
                       offset_s, offset_t, offset_r, shader_bias);
}

/* Match llvmpipe's lp_apply_ellipse_transform/lp_build_rho_aniso and
 * lp_build_sample_aniso: ellipse-adjusted LOD/rate, equal-weight line taps.
 * Not EWA texel integration. Invalid ellipses retain original squared lengths. */
template <class Traits = ir_texture_traits<>>
static __device__ float4
ir_sample_2d_grad(const ir_texture &texture, const ir_sampler &sampler,
                  float s, float t, float layer, float dsdx, float dtdx,
                  float dsdy, float dtdy, bool shadow, bool shadow_scalar,
                  float reference, int offset_s = 0, int offset_t = 0,
                  float tap_dsdx = 0, float tap_dtdx = 0,
                  float tap_dsdy = 0, float tap_dtdy = 0)
{
#pragma clang fp contract(off)
   shadow = Traits::shadow(shadow);
   shadow_scalar = Traits::shadow_scalar(shadow_scalar);
   offset_s = Traits::offset(offset_s);
   offset_t = Traits::offset(offset_t);
   layer = Traits::layer(layer);
   if (sampler.max_anisotropy <= 1.0f || Traits::dimension(texture) != 2 ||
       IR_TEXTURE_IS_INTEGER(texture.format))
      return ir_sample_2d<Traits>(texture, sampler, s, t, layer,
                           ir_texture_lod<Traits>(texture, sampler, dsdx, dtdx, dsdy, dtdy),
                           shadow, shadow_scalar, reference, offset_s, offset_t);
   float u = dsdx * texture.levels[0].width;
   float v = dtdx * texture.levels[0].height;
   float a = dsdy * texture.levels[0].width;
   float b = dtdy * texture.levels[0].height;
   float u2 = u * u, v2 = v * v, a2 = a * a, b2 = b * b;
   float rho_x2 = u2 + v2, rho_y2 = a2 + b2;
   float determinant = u * b - a * v;
   float F = determinant * determinant;
   float dot = u * a + v * b;
   if (rho_x2 >= 1e-12f && rho_y2 >= 1e-12f && F >= 1e-12f && fabsf(dot) >= 1e-6f) {
      float A = v2 + b2, C = u2 + a2;
      float B = -2.0f * (u * v + a * b);
      float p = A - C, q = A + C;
      float root = sqrtf(p * p + B * B);
      float Fp = F * (root + p), Fm = F * (root - p);
      float tp = root * (q + root), tm = root * (q - root);
      float x_u2 = Fp / tp, y_u2 = Fm / tm;
      float x_v2 = Fm / tp, y_v2 = Fp / tm;
      if (isfinite(x_u2) && isfinite(y_u2) && isfinite(x_v2) && isfinite(y_v2)) {
         rho_x2 = x_u2 + x_v2;
         rho_y2 = y_u2 + y_v2;
      }
   }
   float maximum = fmaxf(rho_x2, rho_y2), minimum = fminf(rho_x2, rho_y2);
   float eta2 = fminf(fmaxf(maximum / minimum, 1.0f), sampler.max_anisotropy * sampler.max_anisotropy);
   unsigned count = (unsigned)ceilf(sqrtf(eta2));
   float lod = 0.5f * ir_texture_fast_log2(maximum / eta2);
   bool along_x = rho_x2 > rho_y2;
   float du = along_x ? tap_dsdx : tap_dsdy, dv = along_x ? tap_dtdx : tap_dtdy;
   float reciprocal = 1.0f / (float)count;
   float reciprocal_plus_one = 1.0f / ((float)count + 1.0f);
   float base = -0.5f * (float)count + 0.5f;
   ir_sampler linear = sampler;
   linear.min_linear = linear.mag_linear = true;
   float4 sum = {};
   for (unsigned k = 0; k < count; k++) {
      float offset = ((float)k + base) * reciprocal_plus_one;
      float us = s + offset * du, vs = t + offset * dv;
      if (Traits::cube(texture)) {
         us = fminf(fmaxf(us, 0.0f), 1.0f);
         vs = fminf(fmaxf(vs, 0.0f), 1.0f);
      }
      float4 value = ir_sample_2d<Traits>(texture, linear, us, vs, layer, lod,
                                  shadow, shadow_scalar, reference, offset_s, offset_t);
      sum.x += value.x; sum.y += value.y; sum.z += value.z; sum.w += value.w;
   }
   return make_float4(sum.x * reciprocal, sum.y * reciprocal,
                      sum.z * reciprocal, sum.w * reciprocal);
}

/* Differentiate the quotient on this fragment's face, never face IDs or
 * already projected neighboring coordinates (which jump at cube edges).
 */
template <class Traits = ir_texture_traits<>>
static __device__ float
ir_cube_lod(const ir_texture &texture, const ir_sampler &sampler,
            float3 p, float3 dx, float3 dy, unsigned face, bool query = false)
{
   float3 q = ir_cube_coords(p, face);
   float3 x = ir_cube_coords(dx, face), y = ir_cube_coords(dy, face);
   float s = q.x / q.z, t = q.y / q.z;
   float scale = 0.5f / q.z;
   return ir_texture_lod<Traits>(texture, sampler,
                         (x.x - s * x.z) * scale,
                         (x.y - t * x.z) * scale,
                         (y.x - s * y.z) * scale,
                         (y.y - t * y.z) * scale, 0.f, 0.f, query);
}

/* Preserve signed gather footprints: reflection is applied per integer tap. */
static __device__ float
ir_gather_texel(float s, unsigned wrap, unsigned size, bool unnormalized, int offset)
{
   if (wrap != IR_WRAP_MIRROR_EDGE)
      return ir_texture_texel(s, wrap, size, unnormalized, offset);
   if (!isfinite(s))
      s = 0.f;
   float limit = (float)size + fabsf((float)offset) + 2.f;
   return fminf(fmaxf(unnormalized ? s : s * size, -limit), limit) + offset;
}

/* Gather reads base-level taps in (01,11,10,00) order, independent of the
 * sampler's image/mipmap filters and LOD clamps. Mesa lowers offset arrays to
 * separate single-offset gathers before either backend emits this primitive.
 */
template <class Traits = ir_texture_traits<>>
static __device__ float4
ir_texture_gather(const ir_texture &texture, const ir_sampler &sampler,
                  float s, float t, float layer_coord,
                  bool shadow, float reference, unsigned component,
                  int2 offset)
{
   shadow = Traits::shadow(shadow);
   offset = make_int2(Traits::offset(offset.x), Traits::offset(offset.y));
   layer_coord = Traits::layer(layer_coord);
   const ir_texture_level &level = texture.levels[0];
   unsigned wrap_s = Traits::cube(texture) && sampler.seamless_cube ? IR_WRAP_EDGE : sampler.wrap_s;
   unsigned wrap_t = Traits::cube(texture) && sampler.seamless_cube ? IR_WRAP_EDGE : sampler.wrap_t;
   int x = (int)floorf(ir_gather_texel(s, wrap_s, level.width, sampler.unnormalized, offset.x) - .5f);
   int y = (int)floorf(ir_gather_texel(t, wrap_t, level.height, sampler.unnormalized, offset.y) - .5f);
   int layer = (int)fminf(fmaxf(floorf(layer_coord + .5f), 0.f), (float)(texture.layers - 1));
   if (shadow && texture.format != IR_TEXTURE_Z32F)
      reference = fminf(fmaxf(reference, 0.f), 1.f);
   float result[4];
   for (unsigned i = 0; i < 4; i++) {
      int tx = x + (i == 1 || i == 2);
      int ty = y + (i < 2);
      float4 tap = ir_texture_fetch<Traits>(texture, sampler, level, true,
         tx, ty, layer, shadow, reference, true);
      if (!shadow)
         tap = ir_texture_swizzle(texture, tap);
      float channels[4] = {tap.x, tap.y, tap.z, tap.w};
      result[i] = channels[shadow ? 0 : component];
   }
   return make_float4(result[0], result[1], result[2], result[3]);
}

/* Runtime descriptor gathers share one codec body instead of cloning all
 * format/cube/border paths at every constant-component shader call site.
 * Indexed GL gathers retain their existing inlining/specialization path. */
template <class Traits = ir_texture_traits<>>
static __device__ __attribute__((noinline)) float4
ir_texture_gather_dynamic(const ir_texture &texture, const ir_sampler &sampler,
                          float s, float t, float layer, bool shadow,
                          float reference, unsigned component, int2 offset)
{
   shadow = Traits::shadow(shadow);
   offset = make_int2(Traits::offset(offset.x), Traits::offset(offset.y));
   layer = Traits::layer(layer);
   return ir_texture_gather<Traits>(texture, sampler, s, t, layer, shadow, reference,
                            component, offset);
}

template <class Traits = ir_texture_traits<>>
static __device__ float4
ir_texture_gather(const ir_shader_resources *resources, unsigned texture_index,
                  unsigned sampler_index, float s, float t, float layer_coord,
                  bool shadow, float reference, unsigned component, int2 offset)
{
   shadow = Traits::shadow(shadow);
   offset = make_int2(Traits::offset(offset.x), Traits::offset(offset.y));
   layer_coord = Traits::layer(layer_coord);
   return ir_texture_gather<Traits>(resources->textures[texture_index], resources->samplers[sampler_index],
                            s, t, layer_coord, shadow, reference, component, offset);
}

static __device__ float2
ir_texture_query_lod(const ir_texture &texture, const ir_sampler &sampler, float lod)
{
   /* y is lambda before min/max LOD clamping; x is the selected relative
    * mip level (fractional for trilinear, rounded for nearest-mipmap).
    */
   lod += ir_texture_lod_bias(sampler, 0.0f);
   float selected = fminf(fmaxf(lod, sampler.min_lod), sampler.max_lod);
   if (sampler.mip_filter == IR_MIP_NONE)
      selected = 0.f;
   else {
      if (sampler.mip_filter == IR_MIP_NEAREST)
         selected = fmaxf(ceilf(selected + .5f) - 1.f, 0.f);
      selected = fminf(fmaxf(selected, 0.f), (float)texture.last_level);
   }
   return make_float2(selected, lod);
}
