struct ir_clear_record {
   unsigned long long dst, row, layer, first, pixels;
   unsigned x, y, z, width, height, depth, bytes, resource, sample_count;
   unsigned char value[16], mask[16];
};

static_assert(sizeof(ir_clear_record) == 112, "clear record ABI");

extern "C" __global__ void
ir_clear_batch(const ir_clear_record *records, unsigned resources,
               unsigned commands, unsigned long long pixels)
{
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
