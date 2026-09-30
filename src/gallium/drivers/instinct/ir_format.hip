/* Shared half conversion for vertex fetching and texture sampling. */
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
