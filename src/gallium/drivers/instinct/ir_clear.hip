struct Bytes { unsigned char b[16]; };
extern "C" __global__ void
ir_clear(unsigned char *dst, unsigned long long row,
         unsigned long long layer, unsigned x, unsigned y, unsigned z,
         unsigned w, unsigned h, unsigned long long count,
         unsigned bytes, Bytes value, Bytes mask)
{
   unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
   unsigned long long first =
      (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
   for (unsigned long long i = first; i < count; i += step) {
      unsigned long long q = i / w;
      unsigned char *p = dst + (q / h + z) * layer +
                         (q % h + y) * row + (i % w + x) * bytes;
      for (unsigned b = 0; b < bytes; ++b) {
         if (mask.b[b] == 255)
            p[b] = value.b[b];
         else if (mask.b[b])
            p[b] = (p[b] & ~mask.b[b]) | (value.b[b] & mask.b[b]);
      }
   }
}
