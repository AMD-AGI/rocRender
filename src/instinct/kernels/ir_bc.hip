/* SPDX-License-Identifier: MIT
 * BC1-5 formulas follow Mesa's texcompress_s3tc_tmp.h and rgtc template.
 * BPTC mode tables/fetch routines are retained in ir_bptc.hip.
 */
static __device__ int
ir_bc_sign_extend(unsigned value, unsigned bits)
{
   return (int)(value << (32 - bits)) >> (32 - bits);
}

static __device__ unsigned
ir_bc_word(const unsigned char *p, unsigned bytes)
{
   unsigned value = 0;
   for (unsigned i = 0; i < bytes; i++) value |= (unsigned)p[i] << (i * 8);
   return value;
}

static __device__ float
ir_bc_rgtc(const unsigned char *p, unsigned texel, bool sign)
{
   int a = sign ? (signed char)p[0] : p[0];
   int b = sign ? (signed char)p[1] : p[1];
   /* Vulkan Compressed Image Formats: BC4/5 SNORM -128 endpoints mean -127. */
   if (sign) { a = max(a, -127); b = max(b, -127); }
   unsigned bit = texel * 3;
   unsigned codes = p[2 + bit / 8] | (bit / 8 < 5 ? (unsigned)p[3 + bit / 8] << 8 : 0);
   unsigned code = (codes >> (bit & 7)) & 7;
   int value = code == 0 ? a : code == 1 ? b :
      a > b ? (a * (8 - (int)code) + b * ((int)code - 1)) / 7 :
      code < 6 ? (a * (6 - (int)code) + b * ((int)code - 1)) / 5 :
      code == 6 ? (sign ? -127 : 0) : (sign ? 127 : 255);
   return (float)value / (sign ? 127.f : 255.f);
}

static __device__ float4
ir_bc_s3tc(const unsigned char *p, unsigned texel, unsigned type)
{
   const unsigned char *color = p + (type >= 2 ? 8 : 0);
   unsigned a = ir_bc_word(color, 2), b = ir_bc_word(color + 2, 2);
   unsigned code = (ir_bc_word(color + 4, 4) >> (texel * 2)) & 3;
   unsigned endpoint[2][3] = {
      {((a >> 8) & 248) | (a >> 13), ((a >> 3) & 252) | ((a >> 9) & 3), ((a << 3) & 248) | ((a >> 2) & 7)},
      {((b >> 8) & 248) | (b >> 13), ((b >> 3) & 252) | ((b >> 9) & 3), ((b << 3) & 248) | ((b >> 2) & 7)}
   };
   unsigned value[3];
   for (unsigned c = 0; c < 3; c++)
      value[c] = code < 2 ? endpoint[code][c] : a > b || type >= 2 ?
         (endpoint[0][c] * (code == 2 ? 2 : 1) + endpoint[1][c] * (code == 2 ? 1 : 2)) / 3 :
         code == 2 ? (endpoint[0][c] + endpoint[1][c]) / 2 : 0;
   float alpha = type == 1 && a <= b && code == 3 ? 0.f : 1.f;
   if (type == 2) alpha = ((p[texel / 2] >> ((texel & 1) * 4)) & 15) / 15.f;
   if (type == 3) alpha = ir_bc_rgtc(p, texel, false);
   return make_float4(value[0] / 255.f, value[1] / 255.f, value[2] / 255.f, alpha);
}

/* Kept out of line so mode/endpoint temporaries don't inflate ordinary
 * sampling kernels' registers. The caller retains one format dispatch. */
static __device__ __attribute__((noinline)) float4
ir_bc_decode(const unsigned char *block, unsigned x, unsigned y, unsigned format)
{
   unsigned texel = y * 4 + x;
   unsigned type = format & IR_FORMAT_BC_TYPE;
   if (type <= 3)
      return ir_bc_s3tc(block, texel, type);
   if (type <= 7) {
      bool sign = type & 1;
      return make_float4(ir_bc_rgtc(block, texel, sign),
                         type >= 6 ? ir_bc_rgtc(block + 8, texel, sign) : 0.f, 0.f, 1.f);
   }
   if (type <= 9) {
      float value[4];
      fetch_rgb_float_from_block(block, value, texel, type == 9);
      return make_float4(value[0], value[1], value[2], value[3]);
   }
   unsigned char value[4];
   fetch_rgba_unorm_from_block(block, value, texel);
   return make_float4(value[0] / 255.f, value[1] / 255.f, value[2] / 255.f, value[3] / 255.f);
}
