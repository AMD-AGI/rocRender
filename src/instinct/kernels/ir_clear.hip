/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

/* The device constant-rate counter, not the variable-frequency core clock. */
extern "C" __global__ void
ir_timestamp(unsigned long long *ticks)
{
   *ticks = wall_clock64();
}

struct ir_clear_record {
   unsigned long long dst, row, layer, first, pixels;
   unsigned x, y, z, width, height, depth, bytes, resource, sample_count;
   unsigned char value[16], mask[16];
};

static_assert(sizeof(ir_clear_record) == 112, "clear record ABI");

struct ir_stencil_blit {
   unsigned long long src, dst, src_row, dst_row, src_layer, dst_layer;
   int src_x, src_y, src_width, src_height;
   int dst_x, dst_y, dst_width, dst_height;
   int x, y, width, height;
   unsigned depth, src_bytes, dst_bytes, src_samples, dst_samples;
   unsigned src_bound_width, src_bound_height;
};

static_assert(sizeof(ir_stencil_blit) == 128, "stencil blit ABI");

/* Integer pixel-center mapping avoids rounding a flipped edge out of bounds. */
static __device__ long long
ir_stencil_coord(int pos, int dst, int dst_size, int src, int src_size)
{
   long long n = (2ll * ((long long)pos - dst) + 1) * src_size;
   long long d = 2ll * dst_size;
   if (d < 0) {
      n = -n;
      d = -d;
   }
   long long q = n / d;
   if (n % d < 0)
      q--;
   return src + q;
}

extern "C" __global__ void
ir_blit_stencil(ir_stencil_blit cmd)
{
   unsigned long long pixels = (unsigned long long)cmd.width * cmd.height *
                               cmd.depth * cmd.dst_samples;
   unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
   for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x +
                               threadIdx.x; i < pixels; i += step) {
      unsigned sample = i % cmd.dst_samples;
      unsigned long long local = i / cmd.dst_samples;
      int x = cmd.x + local % cmd.width;
      int y = cmd.y + local / cmd.width % cmd.height;
      unsigned z = local / cmd.width / cmd.height;
      long long sx = ir_stencil_coord(x, cmd.dst_x, cmd.dst_width, cmd.src_x, cmd.src_width);
      long long sy = ir_stencil_coord(y, cmd.dst_y, cmd.dst_height, cmd.src_y, cmd.src_height);
      /* Discard out-of-bounds source pixels without changing the mapping. */
      if (sx < 0 || sy < 0 || sx >= cmd.src_bound_width || sy >= cmd.src_bound_height)
         continue;
      /* Resolves select sample zero; upsampling replicates the sole sample. */
      unsigned ss = cmd.src_samples == cmd.dst_samples ? sample : 0;
      const unsigned char *src = (const unsigned char *)cmd.src + z * cmd.src_layer +
         sy * cmd.src_row + ((unsigned long long)sx * cmd.src_samples + ss) * cmd.src_bytes;
      unsigned char *dst = (unsigned char *)cmd.dst + z * cmd.dst_layer +
         y * cmd.dst_row + ((unsigned long long)x * cmd.dst_samples + sample) * cmd.dst_bytes;
      *dst = *src;
   }
}

static __device__ void
ir_clear_records(const ir_clear_record *records, unsigned resources,
               unsigned commands, unsigned long long pixels, unsigned vectorized)
{
   if (vectorized) {
      const ir_clear_record &res = records[blockIdx.y];
      unsigned v[4], m[4];
      #pragma unroll
      for (unsigned w = 0; w < 4; w++) {
         v[w] = m[w] = 0;
         #pragma unroll
         for (unsigned b = 0; b < 4; b++) {
            v[w] |= (unsigned)res.value[4 * w + b] << (8 * b);
            m[w] |= (unsigned)res.mask[4 * w + b] << (8 * b);
         }
      }
      uint4 value = make_uint4(v[0], v[1], v[2], v[3]);
      uint4 mask = make_uint4(m[0], m[1], m[2], m[3]);
      uint4 *dst = (uint4 *)res.dst;
      unsigned long long count = res.first; /* Host-computed vector count. */
      unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
      bool full = (m[0] & m[1] & m[2] & m[3]) == ~0u;
      if (!(m[0] | m[1] | m[2] | m[3]))
         return;
      for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x +
                                  threadIdx.x; i < count; i += step) {
         uint4 out = value;
         if (!full) {
            uint4 old = dst[i];
            out.x |= old.x & ~mask.x;
            out.y |= old.y & ~mask.y;
            out.z |= old.z & ~mask.z;
            out.w |= old.w & ~mask.w;
         }
         dst[i] = out;
      }
      return;
   }
   unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
   unsigned long long start =
      (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;

   for (unsigned long long i = start; i < pixels; i += step) {
      unsigned r = 0;
      while (i - records[r].first >= records[r].pixels)
         r++;

      const ir_clear_record &res = records[r];
      unsigned sample = (i - res.first) % res.sample_count;
      unsigned long long local = (i - res.first) / res.sample_count;
      unsigned x = local % res.width;
      unsigned y = local / res.width % res.height;
      unsigned z = local / res.width / res.height;
      unsigned char value[16] = {}, mask[16] = {};

      for (unsigned j = 0; j < commands; j++) {
         const ir_clear_record &cmd = records[resources + j];
         if (cmd.resource != r || x < cmd.x || x - cmd.x >= cmd.width ||
             y < cmd.y || y - cmd.y >= cmd.height ||
             z < cmd.z || z - cmd.z >= cmd.depth)
            continue;

         for (unsigned b = 0; b < res.bytes; b++) {
            value[b] = (value[b] & ~cmd.mask[b]) |
                       (cmd.value[b] & cmd.mask[b]);
            mask[b] |= cmd.mask[b];
         }
      }

      unsigned char *dst = (unsigned char *)res.dst +
         z * res.layer + y * res.row +
         ((unsigned long long)x * res.sample_count + sample) * res.bytes;
      for (unsigned b = 0; b < res.bytes; b++) {
         if (mask[b] == 255)
            dst[b] = value[b];
         else if (mask[b])
            dst[b] = (dst[b] & ~mask[b]) | value[b];
      }
   }
}

extern "C" __global__ void
ir_clear_batch(const ir_clear_record *records, unsigned resources,
               unsigned commands, unsigned long long pixels, unsigned vectorized)
{
   ir_clear_records(records, resources, commands, pixels, vectorized);
}
struct ir_clear_camera {
   unsigned long long records, pixels;
   unsigned resources, commands, vectorized;
};
struct ir_clear_camera_table { ir_clear_camera camera[16]; };
static_assert(sizeof(ir_clear_camera_table) == 512, "clear camera table ABI");
extern "C" __global__ void
ir_clear_cameras(ir_clear_camera_table batch)
{
   const ir_clear_camera &c = batch.camera[blockIdx.z];
   if (!c.pixels || blockIdx.y >= (c.vectorized ? c.resources : 1))
      return;
   ir_clear_records((const ir_clear_record *)c.records, c.resources, c.commands, c.pixels, c.vectorized);
}
struct ir_status_addresses { unsigned long long address[16]; };
extern "C" __global__ void
ir_status_batch(ir_status_addresses batch, unsigned count)
{
   unsigned status = 0;
   for (unsigned i = 0; i < count; i++)
      status |= *(const unsigned *)batch.address[i];
   *(unsigned *)batch.address[0] = status;
}
