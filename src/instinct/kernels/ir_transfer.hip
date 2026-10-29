/* SPDX-License-Identifier: MIT */

extern "C" __global__ void
ir_copy_buffer(unsigned char *dst, const unsigned char *src, unsigned long long bytes)
{
   unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
   unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
   if (!(((unsigned long long)dst | (unsigned long long)src) & 15)) {
      for (unsigned long long i = index; i < bytes / 16; i += stride)
         ((uint4 *)dst)[i] = ((const uint4 *)src)[i];
      for (unsigned long long i = bytes / 16 * 16 + index; i < bytes; i += stride)
         dst[i] = src[i];
   } else {
      for (unsigned long long i = index; i < bytes; i += stride)
         dst[i] = src[i];
   }
}

extern "C" __global__ void
ir_fill_buffer(unsigned *dst, unsigned value, unsigned long long words)
{
   unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
   unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
   if (!((unsigned long long)dst & 15)) {
      uint4 v = make_uint4(value, value, value, value);
      for (unsigned long long i = index; i < words / 4; i += stride)
         ((uint4 *)dst)[i] = v;
      for (unsigned long long i = words / 4 * 4 + index; i < words; i += stride)
         dst[i] = value;
   } else {
      for (unsigned long long i = index; i < words; i += stride)
         dst[i] = value;
   }
}

extern "C" __global__ void
ir_wait_value(unsigned long long address, unsigned long long value, unsigned bits)
{
   if (bits == 32) {
      while (*(volatile unsigned *)address != (unsigned)value)
         __builtin_amdgcn_s_sleep(1);
   } else {
      while (*(volatile unsigned long long *)address != value)
         __builtin_amdgcn_s_sleep(1);
   }
   __threadfence();
}
