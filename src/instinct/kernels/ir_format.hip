/* Shared color/texture/vertex format conversion. */
static __device__ float
ir_half_to_float(unsigned value)
{
   unsigned sign = (value & 0x8000u) << 16;
   unsigned exponent = (value >> 10) & 31;
   unsigned mantissa = value & 1023;
   if (!exponent) {
      float f = (float)mantissa * 0x1p-24f;
      return __uint_as_float(__float_as_uint(f) | sign);
   }
   return __uint_as_float(sign | ((exponent == 31 ? 255 : exponent + 112) << 23) |
                          (mantissa << 13));
}

/* IEEE binary16 conversion, round to nearest even, preserving signed zero. */
static __device__ unsigned
ir_float_to_half(float value)
{
   unsigned bits = __float_as_uint(value);
   unsigned sign = (bits >> 16) & 0x8000u;
   unsigned exponent = (bits >> 23) & 255u;
   unsigned mantissa = bits & 0x7fffffu;
   if (exponent == 255)
      return sign | (mantissa ? 0x7e00u : 0x7c00u);
   if (exponent >= 143)
      return sign | 0x7c00u;
   if (exponent < 102)
      return sign;
   if (exponent < 113) {
      mantissa |= 0x800000u;
      unsigned shift = 126 - exponent;
      return sign | ((mantissa + ((1u << (shift - 1)) - 1) +
                      ((mantissa >> shift) & 1)) >> shift);
   }
   unsigned magnitude = ((exponent - 112) << 23) | mantissa;
   return sign | ((magnitude + 0xfffu + ((magnitude >> 13) & 1)) >> 13);
}

/* Round binary64 directly: passing through binary32 can round a half-way
 * value twice. Only FP64-to-FP16 shader conversions use this helper. */
static __device__ unsigned
ir_double_to_half(double value)
{
   unsigned long long bits = (unsigned long long)__double_as_longlong(value);
   unsigned sign = (bits >> 48) & 0x8000u;
   unsigned exponent = (bits >> 52) & 2047u;
   unsigned long long mantissa = bits & 0xfffffffffffffull;
   if (exponent == 2047)
      return sign | (mantissa ? 0x7e00u : 0x7c00u);
   if (exponent >= 1039)
      return sign | 0x7c00u;
   if (exponent < 998)
      return sign;
   if (exponent < 1009) {
      mantissa |= 1ull << 52;
      unsigned shift = 1051 - exponent;
      return sign | ((mantissa + ((1ull << (shift - 1)) - 1) +
                      ((mantissa >> shift) & 1)) >> shift);
   }
   unsigned long long magnitude = ((unsigned long long)(exponent - 1008) << 52) | mantissa;
   return sign | ((magnitude + ((1ull << 41) - 1) + ((magnitude >> 42) & 1)) >> 42);
}

/* Unsigned 10/11-bit floats share binary16's exponent, but round directly
 * from binary32 to avoid double rounding through half precision. */
static __device__ unsigned
ir_float_to_ufloat(float value, unsigned mantissa_bits)
{
   unsigned raw = __float_as_uint(value);
   unsigned exponent = (raw >> 23) & 255u;
   unsigned mantissa = raw & 0x7fffffu;
   unsigned infinity = 31u << mantissa_bits;
   if (exponent == 255)
      return mantissa ? infinity | 1u : (raw >> 31 ? 0u : infinity);
   if (raw >> 31)
      return 0;
   if (exponent >= 143)
      return infinity - 1u; /* finite overflow saturates, unlike binary16 */
   unsigned shift = 23 - mantissa_bits;
   if (exponent < 113) {
      shift += 113 - exponent;
      if (shift > 24)
         return 0;
      mantissa |= 0x800000u;
   } else {
      mantissa |= (exponent - 112) << 23;
   }
   unsigned rounded = (mantissa + ((1u << (shift - 1)) - 1u) +
                       ((mantissa >> shift) & 1u)) >> shift;
   return min(rounded, infinity - 1u);
}

static __device__ float
ir_snorm_decode(unsigned raw, unsigned bits)
{
   int value = (int)(raw << (32 - bits)) >> (32 - bits);
   return fmaxf((float)value / (float)((1u << (bits - 1)) - 1u), -1.f);
}

static __device__ unsigned
ir_snorm_encode(float value, unsigned bits)
{
   return (unsigned)__float2int_rn(fminf(fmaxf(value, -1.f), 1.f) *
                                  ((1u << (bits - 1)) - 1u));
}

static __device__ __forceinline__ unsigned
ir_unorm8(float x)
{
   return __float2uint_rn(fminf(fmaxf(x, 0.f), 1.f) * 255.f);
}

static __device__ __forceinline__ unsigned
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

static __device__ __attribute__((always_inline)) float4 ir_unpack_color(unsigned packed, unsigned format);

static __device__ float4
ir_packed_decode(unsigned value, unsigned format)
{
   if (format == IR_FORMAT_ALPHA8)
      return make_float4(0.f, 0.f, 0.f, (value & 255u) * (1.f / 255.f));
   if (IR_FORMAT_IS_PACKED16(format)) {
      bool reverse = format == IR_FORMAT_BGR565 || format == IR_FORMAT_BGRA4444 || format == IR_FORMAT_BGRA5551 || format == IR_FORMAT_ABGR1555 || format == IR_FORMAT_ABGR4444;
      unsigned shift = format == IR_FORMAT_BGR565 || format == IR_FORMAT_ABGR1555 || format == IR_FORMAT_ABGR4444 ? 0 : format <= IR_FORMAT_BGRA4444 ? 4 : 1;
      unsigned raw = ((value >> shift) | (value << (16 - shift))) & 0xffffu;
      float4 c = ir_unpack_color(raw, format == IR_FORMAT_BGR565 ? IR_TEXTURE_B5G6R5 :
                                  format <= IR_FORMAT_BGRA4444 || format == IR_FORMAT_ABGR4444 ? IR_TEXTURE_B4G4R4A4 : IR_TEXTURE_B5G5R5A1);
      return reverse ? make_float4(c.z, c.y, c.x, c.w) : c;
   }
   if (format == IR_FORMAT_R11G11B10F)
      return make_float4(ir_half_to_float((value & 0x7ffu) << 4),
                         ir_half_to_float(((value >> 11) & 0x7ffu) << 4),
                         ir_half_to_float((value >> 22) << 5), 1.f);
   if (format == IR_FORMAT_RGB9E5) {
      float scale = __uint_as_float(((value >> 27) + 103u) << 23);
      return make_float4((value & 511u) * scale, ((value >> 9) & 511u) * scale,
                         ((value >> 18) & 511u) * scale, 1.f);
   }
   unsigned r = value & 1023u, g = (value >> 10) & 1023u;
   unsigned b = (value >> 20) & 1023u, a = value >> 30;
   if (format == IR_FORMAT_BGR10A2 || format == IR_FORMAT_BGR10A2UI) {
      unsigned tmp = r; r = b; b = tmp;
   }
   return format == IR_FORMAT_RGB10A2UI || format == IR_FORMAT_BGR10A2UI ?
      make_float4(__uint_as_float(r), __uint_as_float(g),
                  __uint_as_float(b), __uint_as_float(a)) :
      make_float4(r / 1023.f, g / 1023.f, b / 1023.f, a / 3.f);
}

static __device__ unsigned ir_integer_clamp(unsigned value, unsigned bits, bool sign);

static __device__ unsigned
ir_packed_encode(float4 value, unsigned format)
{
   if (format == IR_FORMAT_ALPHA8)
      return ir_unorm8(value.w);
   if (IR_FORMAT_IS_PACKED16(format)) {
      bool reverse = format == IR_FORMAT_BGR565 || format == IR_FORMAT_BGRA4444 || format == IR_FORMAT_BGRA5551 || format == IR_FORMAT_ABGR1555 || format == IR_FORMAT_ABGR4444;
      if (reverse) value = make_float4(value.z, value.y, value.x, value.w);
      unsigned shift = format == IR_FORMAT_BGR565 || format == IR_FORMAT_ABGR1555 || format == IR_FORMAT_ABGR4444 ? 0 : format <= IR_FORMAT_BGRA4444 ? 4 : 1;
      unsigned raw = ir_pack_color(value, format == IR_FORMAT_BGR565 ? IR_TEXTURE_B5G6R5 :
                                         format <= IR_FORMAT_BGRA4444 || format == IR_FORMAT_ABGR4444 ? IR_TEXTURE_B4G4R4A4 : IR_TEXTURE_B5G5R5A1);
      return ((raw << shift) | (raw >> (16 - shift))) & 0xffffu;
   }
   if (format == IR_FORMAT_R11G11B10F)
      return ir_float_to_ufloat(value.x, 6) | (ir_float_to_ufloat(value.y, 6) << 11) |
             (ir_float_to_ufloat(value.z, 5) << 22);
   if (format == IR_FORMAT_BGR10A2 || format == IR_FORMAT_BGR10A2UI)
      value = make_float4(value.z, value.y, value.x, value.w);
   if (format == IR_FORMAT_RGB10A2UI || format == IR_FORMAT_BGR10A2UI)
      return ir_integer_clamp(__float_as_uint(value.x), 10, false) |
             (ir_integer_clamp(__float_as_uint(value.y), 10, false) << 10) |
             (ir_integer_clamp(__float_as_uint(value.z), 10, false) << 20) |
             (ir_integer_clamp(__float_as_uint(value.w), 2, false) << 30);
   return __float2uint_rn(fminf(fmaxf(value.x, 0.f), 1.f) * 1023.f) |
          (__float2uint_rn(fminf(fmaxf(value.y, 0.f), 1.f) * 1023.f) << 10) |
          (__float2uint_rn(fminf(fmaxf(value.z, 0.f), 1.f) * 1023.f) << 20) |
          (__float2uint_rn(fminf(fmaxf(value.w, 0.f), 1.f) * 3.f) << 30);
}

static __device__ unsigned
ir_packed_mask(unsigned mask, unsigned format)
{
   if (format == IR_FORMAT_ALPHA8)
      return (mask & 8) ? 255u : 0u;
   if (IR_FORMAT_IS_PACKED16(format))
      return ir_packed_encode(make_float4((mask & 1) ? 1.f : 0.f, (mask & 2) ? 1.f : 0.f,
                                         (mask & 4) ? 1.f : 0.f, (mask & 8) ? 1.f : 0.f), format);
   if (format == IR_FORMAT_BGR10A2 || format == IR_FORMAT_BGR10A2UI)
      mask = (mask & 10u) | ((mask & 1u) << 2) | ((mask & 4u) >> 2);
   unsigned r = format == IR_FORMAT_R11G11B10F ? 11 : 10;
   unsigned g = r, b = 10;
   return ((mask & 1) ? (1u << r) - 1u : 0u) |
          ((mask & 2) ? ((1u << g) - 1u) << r : 0u) |
          ((mask & 4) ? ((1u << b) - 1u) << (r + g) : 0u) |
          ((mask & 8) && r == 10 ? 3u << 30 : 0u);
}

/* IEC 61966-2-1 transfer functions; alpha is always linear. */
static __device__ float
ir_srgb_to_linear(float value)
{
   value = fminf(fmaxf(value, 0.f), 1.f);
   return value <= 0.04045f ? value / 12.92f :
          powf((value + 0.055f) / 1.055f, 2.4f);
}

static __device__ float
ir_linear_to_srgb(float value)
{
   value = fminf(fmaxf(value, 0.f), 1.f);
   return value < 0.0031308f ? value * 12.92f :
          1.055f * powf(value, 1.f / 2.4f) - 0.055f;
}

static __device__ __attribute__((always_inline)) float4
ir_srgb_decode(float4 value)
{
   return make_float4(ir_srgb_to_linear(value.x), ir_srgb_to_linear(value.y),
                     ir_srgb_to_linear(value.z), value.w);
}

static __device__ float4
ir_srgb_encode(float4 value)
{
   return make_float4(ir_linear_to_srgb(value.x), ir_linear_to_srgb(value.y),
                     ir_linear_to_srgb(value.z), value.w);
}

/* Plain formats share Mesa-derived channel width/count/type descriptors across
 * texture, image and color storage. Integer shader values remain bit patterns.
 * Host admission permits normalized channels only at 8/16 bits; 32-bit channels
 * are integer or float, so normalized masks below never shift by 32.
 */
static __device__ float
ir_plain_channel_decode(unsigned raw, unsigned format)
{
   unsigned bytes = format & 7u, bits = bytes * 8;
   switch (format & IR_TEXTURE_BUFFER_TYPE) {
   case IR_TEXTURE_BUFFER_SINT:
      return __int_as_float((int)(raw << (32 - bits)) >> (32 - bits));
   case IR_TEXTURE_BUFFER_UINT:
      return __uint_as_float(raw);
   case IR_TEXTURE_BUFFER_FLOAT:
      return bytes == 2 ? ir_half_to_float(raw) : __uint_as_float(raw);
   case IR_TEXTURE_BUFFER_SNORM:
      return ir_snorm_decode(raw, bits);
   default:
      /* Keep the established reciprocal multiply for R/RG UNORM fetches. */
      return (float)raw * (1.f / (float)((1u << bits) - 1u));
   }
}

static __device__ unsigned
ir_plain_channel_encode(float value, unsigned format)
{
   unsigned bytes = format & 7u, bits = bytes * 8;
   switch (format & IR_TEXTURE_BUFFER_TYPE) {
   case IR_TEXTURE_BUFFER_SINT:
   case IR_TEXTURE_BUFFER_UINT:
      return ir_integer_clamp(__float_as_uint(value), bits,
                             (format & IR_TEXTURE_BUFFER_TYPE) == IR_TEXTURE_BUFFER_SINT);
   case IR_TEXTURE_BUFFER_FLOAT:
      return bytes == 2 ? ir_float_to_half(value) : __float_as_uint(value);
   case IR_TEXTURE_BUFFER_SNORM:
      return ir_snorm_encode(value, bits);
   default:
      return __float2uint_rn(fminf(fmaxf(value, 0.f), 1.f) * ((1u << bits) - 1u));
   }
}

/* The permutation is its own inverse: decode returns logical RGBA, encode
 * takes logical RGBA to memory order, and write masks follow the same order. */
static __device__ float4
ir_plain_order(float4 value, unsigned format)
{
   return (format & IR_TEXTURE_BUFFER_BGR) ?
      make_float4(value.z, value.y, value.x, value.w) : value;
}

static __device__ unsigned
ir_plain_mask(unsigned mask, unsigned format)
{
   return (format & IR_TEXTURE_BUFFER_BGR) ?
      (mask & 10u) | ((mask & 1u) << 2) | ((mask & 4u) >> 2) : mask;
}

static __device__ __attribute__((always_inline)) float4
ir_plain_decode(const unsigned char *p, unsigned format)
{
   unsigned bytes = format & 7u, components = (format >> 4) & 7u;
   float value[4] = {0.f, 0.f, 0.f, IR_TEXTURE_IS_INTEGER(format) ? __uint_as_float(1u) : 1.f};
   for (unsigned c = 0; c < components; c++) {
      unsigned raw = 0;
      for (unsigned b = 0; b < bytes; b++)
         raw |= (unsigned)p[c * bytes + b] << (8 * b);
      value[c] = ir_plain_channel_decode(raw, format);
   }
   return ir_plain_order(make_float4(value[0], value[1], value[2], value[3]), format);
}

/* Integer color writes and border colors clamp before narrowing storage. */
static __device__ unsigned
ir_integer_clamp(unsigned value, unsigned bits, bool sign)
{
   if (bits == 32)
      return value;
   if (sign)
      return (unsigned)min(max((int)value, -(1 << (bits - 1))), (1 << (bits - 1)) - 1);
   return min(value, (1u << bits) - 1u);
}

static __device__ __attribute__((always_inline)) float4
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
   if (format & 1) {
      unsigned tmp = r;
      r = b;
      b = tmp;
   }
   float alpha = format == IR_COLOR_RGBX8 || format == IR_COLOR_BGRX8 ?
      1.f : (packed >> 24) * (1.f / 255.f);
   return make_float4(r * (1.f / 255.f), ((packed >> 8) & 255) * (1.f / 255.f),
                      b * (1.f / 255.f), alpha);
}
