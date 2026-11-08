/* SPDX-License-Identifier: MIT */

extern "C" __global__ void
ir_query_timestamp(unsigned long long address)
{
   unsigned long long *query = (unsigned long long *)address;
   query[0] = wall_clock64();
   __threadfence_system();
   *(volatile unsigned long long *)(query + 1) = 1;
}

extern "C" __global__ void
ir_query_copy(unsigned long long src, unsigned long long dst, unsigned count,
               unsigned stride, unsigned flags, unsigned source_stride,
               unsigned value_offset, unsigned second_offset, unsigned availability_offset,
               unsigned value_count)
{
   unsigned values = value_count ? value_count : second_offset ? 2 : 1;
   for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
      const volatile unsigned long long *query = (const volatile unsigned long long *)(src + i * (unsigned long long)source_stride);
      if (flags & 8u)
         while (!query[availability_offset / 8]) __builtin_amdgcn_s_sleep(1);
      unsigned long long available = query[availability_offset / 8];
      if (flags & 1u) {
         unsigned long long *output = (unsigned long long *)(dst + i * (unsigned long long)stride);
         if (available || (flags & 2u)) {
            for (unsigned v = 0; v < values; v++)
               output[v] = query[value_count ? value_offset / 8 + v :
                                  v ? second_offset / 8 : value_offset / 8];
         }
         if (flags & 4u) output[values] = available;
      } else {
         unsigned *output = (unsigned *)(dst + i * (unsigned long long)stride);
         if (available || (flags & 2u)) {
            for (unsigned v = 0; v < values; v++)
               output[v] = query[value_count ? value_offset / 8 + v :
                                  v ? second_offset / 8 : value_offset / 8];
         }
         if (flags & 4u) output[values] = available;
      }
   }
}

/* A statistics-only command. Normal dispatches launch no counting work and
 * their shader entry points and register allocation remain unchanged. */
extern "C" __global__ void
ir_query_add_dispatch(unsigned long long counter, unsigned long long indirect,
                      unsigned invocations, unsigned x, unsigned y, unsigned z)
{
   if (indirect) {
      const unsigned *grid = (const unsigned *)indirect;
      x = grid[0]; y = grid[1]; z = grid[2];
   }
   atomicAdd((unsigned long long *)counter,
             (unsigned long long)x * y * z * invocations);
}

extern "C" __global__ void
ir_copy_elements(unsigned char *dst, const unsigned char *src, unsigned long long count,
                 unsigned bytes, unsigned src_stride, unsigned dst_stride, unsigned mask)
{
   unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
   unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
   for (unsigned long long i = index; i < count; i += stride)
      for (unsigned c = 0; c < bytes; c++)
         if (mask & (1u << c))
            dst[i * dst_stride + c] = src[i * src_stride + c];
}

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

/* y enumerates block rows across array layers or 3D slices. Never flatten
 * across row padding: vector stores are restricted to aligned complete rows.
 */
extern "C" __global__ void
ir_copy_rows(unsigned char *dst, const unsigned char *src, unsigned long long bytes,
             unsigned rows, unsigned long long row_count,
             unsigned long long src_row_stride, unsigned long long dst_row_stride,
             unsigned long long src_layer_stride, unsigned long long dst_layer_stride)
{
   unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
   unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
   for (unsigned long long row = blockIdx.y; row < row_count; row += gridDim.y) {
      const unsigned char *s = src + (row / rows) * src_layer_stride +
                                   (row % rows) * src_row_stride;
      unsigned char *d = dst + (row / rows) * dst_layer_stride +
                              (row % rows) * dst_row_stride;
      unsigned long long alignment = (unsigned long long)s | (unsigned long long)d | bytes;
      if (!(alignment & 15)) {
         for (unsigned long long i = index; i < bytes / 16; i += stride)
            ((uint4 *)d)[i] = ((const uint4 *)s)[i];
      } else if (!(alignment & 3)) {
         for (unsigned long long i = index; i < bytes / 4; i += stride)
            ((unsigned *)d)[i] = ((const unsigned *)s)[i];
      } else {
         for (unsigned long long i = index; i < bytes; i += stride)
            d[i] = s[i];
      }
   }
}

extern "C" __global__ void
ir_copy_elements_rows(unsigned char *dst, const unsigned char *src, unsigned long long count,
                      unsigned rows, unsigned long long row_count,
                      unsigned long long src_row_stride, unsigned long long dst_row_stride,
                      unsigned long long src_layer_stride, unsigned long long dst_layer_stride,
                      unsigned bytes, unsigned src_stride, unsigned dst_stride, unsigned mask)
{
   unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
   unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
   for (unsigned long long row = blockIdx.y; row < row_count; row += gridDim.y) {
      const unsigned char *s = src + (row / rows) * src_layer_stride +
                                   (row % rows) * src_row_stride;
      unsigned char *d = dst + (row / rows) * dst_layer_stride +
                              (row % rows) * dst_row_stride;
      for (unsigned long long i = index; i < count; i += stride)
         for (unsigned c = 0; c < bytes; c++)
            if (mask & (1u << c))
               d[i * dst_stride + c] = s[i * src_stride + c];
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

/* Disjoint records only: one z plane per independent contiguous copy. */
struct ir_copy_record { unsigned long long dst, src, bytes; };
static_assert(sizeof(ir_copy_record) == 24, "copy record ABI");
extern "C" __global__ void
ir_copy_buffer_batch(const ir_copy_record *records)
{
   const ir_copy_record &r = records[blockIdx.z];
   unsigned char *dst = (unsigned char *)r.dst;
   const unsigned char *src = (const unsigned char *)r.src;
   unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
   unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
   if (!((r.dst | r.src) & 15)) {
      for (unsigned long long i = index; i < r.bytes / 16; i += stride)
         ((uint4 *)dst)[i] = ((const uint4 *)src)[i];
      for (unsigned long long i = r.bytes / 16 * 16 + index; i < r.bytes; i += stride)
         dst[i] = src[i];
   } else {
      for (unsigned long long i = index; i < r.bytes; i += stride)
         dst[i] = src[i];
   }
}
