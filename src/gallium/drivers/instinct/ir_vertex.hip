/* Byte loads also handle legal unaligned vertex and index data. */
static __device__ unsigned
ir_vertex_load(const unsigned char *p, unsigned bytes)
{
   unsigned value = 0;
   for (unsigned i = 0; i < bytes; i++)
      value |= (unsigned)p[i] << (i * 8);
   return value;
}

static __device__ unsigned
ir_vertex_channel_value(const unsigned char *p, const ir_vertex_channel &c)
{
   if (c.type == IR_VERTEX_VOID)
      return 0;
   unsigned shift = c.shift % 8;
   unsigned value = ir_vertex_load(p + c.shift / 8, (shift + c.size + 7) / 8);
   value >>= shift;
   if (c.size < 32)
      value &= (1u << c.size) - 1;

   if (c.type == IR_VERTEX_FLOAT) {
      if (c.size == 32)
         return value;
      /* Exact half expansion, including subnormals, signed zero and NaNs. */
      unsigned sign = (value & 0x8000u) << 16;
      unsigned exponent = (value >> 10) & 31;
      unsigned mantissa = value & 1023;
      if (!exponent) {
         float f = (float)mantissa * 0x1p-24f;
         return __float_as_uint(f) | sign;
      }
      return sign | ((exponent == 31 ? 255 : exponent + 112) << 23) |
             (mantissa << 13);
   }
   if (c.type == IR_VERTEX_SINT) {
      int signed_value = c.size == 32 ? (int)value :
         (int)(value << (32 - c.size)) >> (32 - c.size);
      if (c.pure_integer)
         return (unsigned)signed_value;
      float f = (float)signed_value;
      if (c.normalized)
         f = fmaxf(f / (float)((1u << (c.size - 1)) - 1), -1.f);
      return __float_as_uint(f);
   }
   if (c.pure_integer)
      return value;
   float f = (float)value;
   if (c.normalized)
      f /= c.size == 32 ? 4294967295.f : (float)((1u << c.size) - 1);
   return __float_as_uint(f);
}

extern "C" __global__ void
ir_vertex_kernel(const unsigned char *arena, unsigned char *scratch,
                 const ir_epoch_command *commands, const ir_epoch_work *work,
                 unsigned *error)
{
   const ir_epoch_work &job = work[blockIdx.x];
   const ir_epoch_command &cmd = commands[job.command];
   const ir_vertex_state *state = (const ir_vertex_state *)(arena + cmd.vertex_state);
   float4 *outputs = (float4 *)(scratch + cmd.output);
   const unsigned char *const *ubos = (const unsigned char *const *)(arena + cmd.ubos[0]);
   const ir_shader_resources *resources = cmd.resources[0] ?
      (const ir_shader_resources *)(arena + cmd.resources[0]) : nullptr;
   unsigned instance = cmd.instance;
   unsigned v = job.first + threadIdx.x;
   if (v >= state->count)
      return;

   unsigned raw = state->start + v;
   unsigned zero_base = v;
   if (state->index_size) {
      unsigned long long offset = (unsigned long long)raw * state->index_size;
      if (offset > state->index_bytes ||
          state->index_size > state->index_bytes - offset) {
         atomicOr(error, IR_RASTER_ERROR_INDEX);
         return;
      }
      raw = ir_vertex_load((const unsigned char *)state->indices + offset,
                           state->index_size);
      zero_base = raw;
   }
   unsigned vertex = raw + (state->index_size ? state->base_vertex : 0);
   ir_draw_id ids = {vertex, zero_base, instance,
                     state->index_size ? (unsigned)state->base_vertex : 0,
                     state->base_instance};
   float4 input[IR_RASTER_SLOTS] = {}, output[IR_RASTER_SLOTS] = {};
   for (unsigned a = 0; a < state->num_elements; a++) {
      const ir_vertex_element &elem = state->elements[a];
      unsigned long long index = elem.divisor ?
         (unsigned long long)state->base_instance + instance / elem.divisor : vertex;
      if (elem.stride && index > elem.size / elem.stride) {
         atomicOr(error, IR_RASTER_ERROR_INDEX);
         return;
      }
      unsigned long long offset = index * elem.stride;
      if (offset > elem.size || elem.bytes > elem.size - offset) {
         atomicOr(error, IR_RASTER_ERROR_INDEX);
         return;
      }
      const unsigned char *p = (const unsigned char *)elem.address + offset;
      unsigned channels[6] = {0, 0, 0, 0, 0,
         elem.pure_integer ? 1u : __float_as_uint(1.f)};
      for (unsigned c = 0; c < 4; c++)
         channels[c] = ir_vertex_channel_value(p, elem.channel[c]);
      input[elem.slot] = make_float4(
         __uint_as_float(channels[elem.swizzle[0]]),
         __uint_as_float(channels[elem.swizzle[1]]),
         __uint_as_float(channels[elem.swizzle[2]]),
         __uint_as_float(channels[elem.swizzle[3]]));
   }
   if (!ir_run_vs(cmd.vs, input, output, ubos, resources, ids, false))
      atomicOr(error, IR_RASTER_ERROR_STATE);
   for (unsigned slot = 0; slot < IR_RASTER_SLOTS; slot++)
      outputs[(unsigned long long)v * IR_RASTER_SLOTS + slot] = output[slot];
}
