/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

/* Byte loads also handle legal unaligned vertex and index data. */
static __device__ unsigned
ir_vertex_load(const unsigned char *p, unsigned bytes)
{
   /* memcpy preserves legal unaligned accesses while exposing the common
    * native-width index and attribute loads to the device compiler. */
   if (bytes == 4) {
      unsigned value;
      __builtin_memcpy(&value, p, sizeof(value));
      return value;
   }
   if (bytes == 2) {
      unsigned short value;
      __builtin_memcpy(&value, p, sizeof(value));
      return value;
   }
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
   unsigned value = c.size <= 32 ?
      ir_vertex_load(p + c.shift / 8, (shift + c.size + 7) / 8) : 0;
   value >>= shift;
   if (c.size < 32)
      value &= (1u << c.size) - 1;

   if (c.type == IR_VERTEX_FLOAT) {
      if (c.size == 64) {
         unsigned long long bits;
         __builtin_memcpy(&bits, p + c.shift / 8, sizeof(bits));
         return __float_as_uint((float)__longlong_as_double((long long)bits));
      }
      if (c.size == 32)
         return value;
      /* Packed unsigned 11/11/10 floats share binary16's five-bit exponent.
       * Left-align the mantissa in binary16 without changing the exponent.
       */
      if (c.size == 11 || c.size == 10)
         value <<= 15 - c.size;
      return __float_as_uint(ir_half_to_float(value));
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

/* All per-vertex work of ir_vertex_kernel for output vertex v of cmd, except
 * the stores: fetch, shade into output[] (zeroed by the caller). False if v
 * yields no output (past the command's count, or a restart index). Shared by
 * the vertex kernel and the direct depth kernel, so both compute the same
 * values from the same code. */
static __device__ __forceinline__ bool
ir_vertex_shade(const unsigned char *arena, const unsigned char *scratch,
                const ir_epoch_command &cmd, unsigned v, float4 *output,
                unsigned *error, unsigned &output_vertex)
{
   unsigned long long pull = ir_uniform_load_aligned<unsigned long long>((unsigned long long)&cmd.device_vertex_state);
   const ir_vertex_state *state = (const ir_vertex_state *)(pull ? pull :
      (unsigned long long)arena + ir_uniform_load_aligned<unsigned>((unsigned long long)&cmd.vertex_state));
#define IR_PULL(field) ir_uniform_load_aligned<decltype(state->field)>((unsigned long long)&state->field)
/* A field of a wave-uniform command (vertex and triangle kernels). */
#define IR_CMD(field) ir_uniform_load_aligned<__typeof__(cmd.field)>((unsigned long long)&cmd.field)
   const unsigned char *const *ubos = IR_CMD(device_ubos) ?
      (const unsigned char *const *)IR_CMD(device_ubos) : (const unsigned char *const *)(arena + IR_CMD(ubos[0]));
   const ir_shader_resources *resources = IR_CMD(resources[0]) ?
      (const ir_shader_resources *)(arena + IR_CMD(resources[0])) : nullptr;
   unsigned instance = IR_CMD(instance);
   if (v >=
       (IR_CMD(indirect)
            ? (IR_CMD(tess_patches)
                   ? ((const unsigned *)(scratch + IR_CMD(tess_patch_map)))[0] *
                         IR_CMD(tess_input)
               : IR_CMD(gs_vertices) ? IR_CMD(gs_primitives) * IR_CMD(gs_inputs)
                                 : IR_CMD(state.vertex_count))
            : IR_CMD(device_draw) ? IR_CMD(input_vertex_count) : IR_PULL(count)))
      return false;

   output_vertex = v;
   if (IR_CMD(device_draw)) {
      instance = v / IR_CMD(instance_vertices);
      v %= IR_CMD(instance_vertices);
   }
   unsigned source = IR_CMD(indirect) ?
      ((const unsigned *)(scratch + IR_CMD(fetch)))[v] : v;
   unsigned long long source_vertex = (unsigned long long)IR_PULL(start) + source;
   unsigned raw = (unsigned)source_vertex;
   unsigned zero_base = source;
   bool invalid_index = source_vertex > 0xffffffffull;
   if (IR_PULL(index_size)) {
      unsigned long long offset = source_vertex * IR_PULL(index_size);
      invalid_index |= !IR_PULL(indices) || offset > IR_PULL(index_bytes) ||
                       IR_PULL(index_size) > IR_PULL(index_bytes) - min(offset, IR_PULL(index_bytes));
      if (invalid_index) {
         /* Robust index replacement is zero, not a failed vertex fetch. */
         raw = 0;
         invalid_index = false;
      } else {
         raw = ir_vertex_load((const unsigned char *)IR_PULL(indices) + offset,
                              IR_PULL(index_size));
      }
      if (IR_PULL(restart) && raw == IR_PULL(restart_index))
         return false;
      zero_base = raw;
   }
   unsigned vertex = raw + (IR_PULL(index_size) ? IR_PULL(base_vertex) : 0);
   ir_draw_id ids = {vertex, zero_base, instance,
                     IR_PULL(index_size) ? (unsigned)IR_PULL(base_vertex) : 0,
                     IR_PULL(base_instance), IR_PULL(view_index)};
   float4 input[IR_VERTEX_INPUT_SLOTS];
#pragma unroll
   for (unsigned i = 0; i < IR_VERTEX_INPUT_SLOTS; i++) input[i] = make_float4(0.f, 0.f, 0.f, 0.f);
   for (unsigned a = 0; a < IR_PULL(num_elements); a++) {
      const ir_vertex_element elem =
         ir_uniform_load_aligned<ir_vertex_element>((unsigned long long)&state->elements[a]);
      unsigned long long index = elem.zero_divisor ? IR_PULL(base_instance) : elem.divisor ?
         (unsigned long long)IR_PULL(base_instance) + instance / elem.divisor : vertex;
      bool valid = !invalid_index && elem.address &&
                   (!elem.stride || index <= elem.size / elem.stride);
      unsigned long long offset = valid ? index * elem.stride : 0;
      valid &= offset <= elem.size && elem.bytes <= elem.size - min(offset, elem.size);
      /* Invalid fetches cannot form a pointer. Preserve format-defined missing
       * channels and supply zero for all channels backed by inaccessible bytes.
       */
      const unsigned char *p = valid ? (const unsigned char *)elem.address + offset : nullptr;
      unsigned channels[4] = {0, 0, 0, 0};
      /* Byte-aligned 32-bit float or pure-integer channels are their raw
       * dword: issue every channel's load before decoding any of them. */
      bool raw = true;
#pragma unroll
      for (unsigned c = 0; c < 4; c++)
         raw &= elem.channel[c].type == IR_VERTEX_VOID ||
                (elem.channel[c].size == 32 && !(elem.channel[c].shift % 8) &&
                 (elem.channel[c].type == IR_VERTEX_FLOAT || elem.channel[c].pure_integer));
      if (raw) {
         if (valid) {
#pragma unroll
            for (unsigned c = 0; c < 4; c++)
               if (elem.channel[c].type != IR_VERTEX_VOID)
                  channels[c] = ir_vertex_load(p + elem.channel[c].shift / 8, 4);
         }
      } else {
#pragma unroll
         for (unsigned c = 0; c < 4; c++)
            channels[c] = valid ? ir_vertex_channel_value(p, elem.channel[c]) : 0;
      }
      /* Swizzle by selects, not a dynamically indexed array: the latter is
       * promoted to LDS sized for 1024-thread groups, which caps occupancy. */
      unsigned one = elem.pure_integer ? 1u : __float_as_uint(1.f);
      unsigned swizzled[4];
#pragma unroll
      for (unsigned c = 0; c < 4; c++) {
         unsigned w = elem.swizzle[c];
         swizzled[c] = w == 0 ? channels[0] : w == 1 ? channels[1] : w == 2 ? channels[2] :
                       w == 3 ? channels[3] : w == 4 ? 0u : one;
      }
      float4 value = make_float4(
         __uint_as_float(swizzled[0]), __uint_as_float(swizzled[1]),
         __uint_as_float(swizzled[2]), __uint_as_float(swizzled[3]));
      /* Constant indices keep the shader inputs in registers. */
#pragma unroll
      for (unsigned slot = 0; slot < IR_VERTEX_INPUT_SLOTS; slot++)
         if (elem.slot == slot)
            input[slot] = value;
   }
   if (!ir_run_vs(IR_CMD(vs), input, output, ubos, resources, ids, false))
      atomicOr(error, IR_RASTER_ERROR_STATE);
   return true;
}

template<bool Statistics, bool Triangles>
static __device__ __forceinline__ void
ir_vertex_execute(const unsigned char *arena, unsigned char *scratch,
                 const ir_epoch_command *commands, const ir_epoch_work *work,
                 unsigned *error)
{
   /* A work group covers one command, so the job, command and pull state
    * are wave-uniform: read them through the scalar cache (ir_uniform_load)
    * instead of one vector load per lane. Values are unchanged. */
   const ir_epoch_work job = ir_uniform_load_aligned<ir_epoch_work>((unsigned long long)&work[blockIdx.x]);
   if (job.command == ~0u)
      return;
   const ir_epoch_command &cmd = *(const ir_epoch_command *)ir_uniform_u64((unsigned long long)&commands[job.command]);
   if (Triangles && ir_uniform_load_aligned<unsigned>((unsigned long long)&cmd.vertex_triangles))
      return;
   float4 *outputs = (float4 *)(scratch + ((IR_CMD(gs_vertices) || IR_CMD(tess_patches))
                                               ? IR_CMD(vs_output)
                                               : IR_CMD(output)));
   float4 output[IR_RASTER_SLOTS] = {};
   unsigned output_vertex;
   if (!ir_vertex_shade(arena, scratch, cmd, job.first + threadIdx.x, output, error, output_vertex))
      return;
   if (Statistics) {
      ir_statistics_add(IR_CMD(statistics), 2);
      /* Direct pulls execute once per submitted non-restart index. The
       * indirect continuation expands shared vertices, so IA is counted
       * by its argument cursor instead. */
      if (!IR_CMD(indirect)) ir_statistics_add(IR_CMD(statistics), 0);
   }
   unsigned long long mask = (IR_CMD(gs_vertices) || IR_CMD(tess_patches)) ? ~0ull : IR_CMD(state.output_mask);
   unsigned stride = (IR_CMD(gs_vertices) || IR_CMD(tess_patches)) ? IR_RASTER_SLOTS : IR_CMD(state.output_stride);
   unsigned compact = 0;
#pragma unroll
   for (unsigned slot = 0; slot < IR_RASTER_SLOTS; slot++)
      if (mask & (1ull << slot))
         outputs[(size_t)output_vertex * stride + compact++] = output[slot];
}

#undef IR_PULL
#undef IR_CMD
/* Triangles: skip vertex_triangles commands (single-frame launches, where
 * ir_vertex_triangles_kernel shades them); batches shade everything here. */
template<bool Triangles>
static __device__ __forceinline__ void
ir_vertex_body(const unsigned char *arena, unsigned char *scratch,
               const ir_epoch_command *commands, const ir_epoch_work *work,
               unsigned *error)
{
   const ir_epoch_work &job = work[blockIdx.x];
   if (job.command == ~0u) return;
#if IR_PIPELINE_STATISTICS
   if (commands[job.command].statistics)
      ir_vertex_execute<true, Triangles>(arena, scratch, commands, work, error);
   else
#endif
      ir_vertex_execute<false, Triangles>(arena, scratch, commands, work, error);
}

extern "C" __global__ void
ir_vertex_kernel(const unsigned char *arena, unsigned char *scratch,
                 const ir_epoch_command *commands, const ir_epoch_work *work,
                 unsigned *error)
{
   ir_vertex_body<true>(arena, scratch, commands, work, error);
}

/* Cross-camera batches: z selects a camera; x covers the largest camera. */
extern "C" __global__ void
ir_vertex_batch_kernel(const ir_vertex_camera *cameras)
{
   const ir_vertex_camera &c = cameras[blockIdx.z];
   if (blockIdx.x >= c.groups) return;
   ir_vertex_body<false>(c.arena, c.scratch, c.commands, c.work, c.error);
}

/* Segment the device index stream; topology templates remain Mesa-generated. */
static __device__ bool
ir_restart_token(const ir_vertex_state &state, unsigned v)
{
   unsigned long long offset = ((unsigned long long)state.start + v) * state.index_size;
   if (!state.indices || offset > state.index_bytes || state.index_size > state.index_bytes - min(offset, state.index_bytes)) {
      return state.restart_index == 0;
   }
   return ir_vertex_load((const unsigned char *)state.indices + offset,
                         state.index_size) == state.restart_index;
}

extern "C" __global__ void
ir_restart_kernel(const unsigned char *arena, unsigned char *scratch,
                  const ir_epoch_command *commands, unsigned *error)
{
   const ir_epoch_command &cmd = commands[blockIdx.x];
   if (!cmd.restart || cmd.gs_vertices)
      return;
   const ir_vertex_state &state = *(const ir_vertex_state *)(arena + cmd.vertex_state);
   unsigned *map = (unsigned *)(scratch + cmd.restart);
   __shared__ unsigned scan[256];
   unsigned lane = threadIdx.x, start = 0, total = 0, primitive_total = 0;
   for (unsigned base = 0; base < state.count;) {
      unsigned v = base + lane;
      bool live = lane < state.count - base;
      bool token = live && ir_restart_token(state, v);
      scan[lane] = token ? v + 1 : start;
      __syncthreads();
      for (unsigned step = 1; step < 256; step *= 2) {
         unsigned prev = lane >= step ? scan[lane - step] : 0;
         __syncthreads();
         scan[lane] = max(scan[lane], prev);
         __syncthreads();
      }
      unsigned segment = scan[lane];
      start = scan[255];
      unsigned q = v - segment, n = 0, t = 0;
      bool close = false;
      if (live && !token) {
         switch (state.mode) {
         case 0: n = 1; t = q; break; /* points */
         case 1: n = q % 2; t = q / 2; break; /* lines */
         case 2: /* line loop */
            close = q && (v + 1 == state.count || ir_restart_token(state, v + 1));
            n = (q != 0) + close; t = q - 1; break;
         case 3: n = q != 0; t = q - 1; break; /* line strip */
         case 4: n = q % 3 == 2; t = q / 3; break; /* triangles */
         case 5: case 6: case 9: /* triangle strip, fan, polygon */
            n = q >= 2; t = q - 2; break;
         case 7: n = q % 4 == 3 ? 2 : 0; t = q / 4 * 2; break; /* quads */
         case 8: n = q >= 3 && q % 2 ? 2 : 0; t = q - 3; break; /* quad strip */
         case 10: n = q % 4 == 3; t = q / 4; break; /* lines adjacency */
         case 11: n = q >= 3; t = q - 3; break; /* line strip adjacency */
         case 12: n = q % 6 == 5; t = q / 6; break; /* triangles adjacency */
         case 13: n = q >= 5 && (q & 1); t = q / 2 - 2; break; /* triangle strip adjacency */
         }
      }
      __syncthreads();
      scan[lane] = n;
      __syncthreads();
      for (unsigned step = 1; step < 256; step *= 2) {
         unsigned prev = lane >= step ? scan[lane - step] : 0;
         __syncthreads();
         scan[lane] += prev;
         __syncthreads();
      }
      unsigned out = total + scan[lane] - n;
      unsigned next_total = total + scan[255];
      unsigned primitives = state.mode == 7 || state.mode == 8 ? n / 2 :
                            state.mode == 9 ? (n && q == 2) : n;
      __syncthreads();
      scan[lane] = primitives;
      __syncthreads();
      for (unsigned step = 1; step < 256; step *= 2) {
         unsigned prev = lane >= step ? scan[lane - step] : 0;
         __syncthreads();
         scan[lane] += prev;
         __syncthreads();
      }
      unsigned primitive_id = primitive_total + scan[lane] - primitives;
      if (state.mode == 9 && !primitives && n)
         primitive_id--;
      for (unsigned i = 0; i < n; i++) {
         if (out + i >= cmd.count) {
            atomicOr(error, IR_RASTER_ERROR_INDEX);
            break;
         }
         map[1 + (out + i) * 3] = segment;
         map[2 + (out + i) * 3] = close && i == 1 ? q | 0x80000000u : t + i;
         map[3 + (out + i) * 3] = primitive_id + (state.mode == 7 || state.mode == 8 || state.mode == 9 ? 0 : i);
      }
      total = next_total;
      primitive_total += scan[255];
      __syncthreads();
      base += min(state.count - base, 256u);
   }
   if (!lane)
      map[0] = min(total, cmd.count);
}

/* CPU sees only done; command arguments and indices stay on the device. */
static __device__ unsigned
ir_indirect_primitives(unsigned mode, unsigned n)
{
   switch (mode) {
   case 0: return n;
   case 1: return n / 2;
   case 2: return n >= 2 ? n : 0;
   case 3: return n >= 2 ? n - 1 : 0;
   case 4: return n / 3;
   case 5: case 6: case 9: return n >= 3 ? n - 2 : 0;
   case 7: return n / 4 * 2;
   case 8: return n >= 4 ? (n / 2 - 1) * 2 : 0;
   case 10: return n / 4;
   case 11: return n >= 4 ? n - 3 : 0;
   case 12: return n / 6;
   case 13: return n >= 6 ? n / 2 - 2 : 0;
   default: return 0;
   }
}

/* Poly assembles ordinary primitives. Only legacy quads/polygons, absent from
 * Poly, retain u_index_generator's FIRST->FIRST and LAST->LAST decomposition.
 */
static __device__ void
ir_indirect_triangle(unsigned mode, unsigned n, unsigned t, bool first,
                     unsigned *ids)
{
   unsigned a = 0, b = 0, c = 0;
   switch (mode) {
   case MESA_PRIM_POLYGON:
      if (first) { a = 0; b = t + 1; c = t + 2; }
      else { a = t + 1; b = t + 2; c = 0; }
      break;
   case 7: case 8: {
      unsigned q = t / 2 * (mode == 7 ? 4 : 2);
      unsigned v[4] = {q, q + 1, q + 2, q + 3};
      if (mode == 8) {
         v[0] = first ? q : q + 2;
         v[1] = first ? q + 1 : q;
         v[2] = first ? q + 3 : q + 1;
         v[3] = first ? q + 2 : q + 3;
      }
      if (first) { a = v[0]; b = v[t % 2 ? 2 : 1]; c = v[t % 2 ? 3 : 2]; }
      else { a = v[t % 2 ? 1 : 0]; b = v[t % 2 ? 2 : 1]; c = v[3]; }
      break;
   }
   default: {
      bool point = mode == MESA_PRIM_POINTS;
      bool line = mode == MESA_PRIM_LINES || mode == MESA_PRIM_LINE_LOOP ||
                  mode == MESA_PRIM_LINE_STRIP || mode == MESA_PRIM_LINES_ADJACENCY ||
                  mode == MESA_PRIM_LINE_STRIP_ADJACENCY;
      bool adjacency = mode >= MESA_PRIM_LINES_ADJACENCY;
      unsigned count = ir_indirect_primitives(mode, n);
      for (unsigned v = 0; v < 3; v++) {
         /* Match direct draws: discard adjacency-only inputs, and pad points
          * and lines to the three-index raster ABI without changing dense IDs.
          */
         unsigned core = point ? 0 : line ? (v ? 1 : 0) : v;
         if (adjacency)
            core = line ? core + 1 : core * 2;
         ids[v] = poly_vertex_id_for_topology((mesa_prim)mode, first, t, core, count);
      }
      return;
   }
   }
   ids[0] = a; ids[1] = b; ids[2] = c;
}

static __device__ unsigned
ir_gs_input_primitives(unsigned mode, unsigned n)
{
   return mode == MESA_PRIM_QUADS || mode == MESA_PRIM_QUAD_STRIP ||
          mode == MESA_PRIM_POLYGON ? 0 :
          ir_indirect_primitives(mode, n);
}

extern "C" __global__ void
ir_device_draw_decode(const unsigned char *arena, unsigned long long address,
                       unsigned long long bytes, unsigned long long count_address,
                       unsigned stride, unsigned maximum, unsigned vertex_state,
                       unsigned gs_vertices, unsigned gs_invocations, unsigned prototype,
                       ir_device_draw *draws, unsigned *error,
                       unsigned byte_stride, unsigned byte_offset,
                       unsigned instances, unsigned first_instance)
{
   unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
   if (i >= maximum)
      return;
   unsigned count = count_address ? min(maximum, ir_vertex_load((const unsigned char *)count_address, 4)) : maximum;
   ir_device_draw draw = {.prototype = prototype, .draw_id = i};
   if (i < count) {
      const ir_vertex_state &state = *(const ir_vertex_state *)(arena + vertex_state);
      unsigned words = state.index_size ? 5 : 4;
      unsigned long long offset = (unsigned long long)i * stride;
      if (!byte_stride && (offset > bytes || words * 4 > bytes - offset)) {
         atomicOr(error, IR_RASTER_ERROR_INDEX);
      } else {
         unsigned params[5] = {};
         if (byte_stride) {
            unsigned counter = ir_vertex_load((const unsigned char *)address, 4);
            params[0] = (counter > byte_offset ? counter - byte_offset : 0) / byte_stride;
            params[1] = instances;
            params[3] = first_instance;
         } else {
            for (unsigned w = 0; w < words; w++)
               params[w] = ir_vertex_load((const unsigned char *)address + offset + w * 4, 4);
         }
         draw.count = params[0]; draw.instances = params[1]; draw.first = params[2];
         draw.base_vertex = state.index_size ? (int)params[3] : 0;
         draw.first_instance = params[words - 1];
         draw.primitives = ir_indirect_primitives(state.mode, draw.count);
         draw.vertices = (unsigned long long)draw.count * draw.instances;
         draw.input_primitives = (unsigned long long)draw.primitives * draw.instances;
         unsigned long long amplification = (unsigned long long)max(gs_vertices, 1u) * max(gs_invocations, 1u);
         draw.primitive_total = draw.input_primitives > ~0ull / amplification ? ~0ull :
                                draw.input_primitives * amplification;
         draw.geometry_groups = (draw.input_primitives * gs_invocations + 255) / 256;
         draw.vertex_groups = (draw.vertices + 255) / 256;
         draw.setup_groups = draw.primitive_total / 256 + !!(draw.primitive_total % 256);
      }
   }
   draws[i] = draw;
}

/* Independent bounded scans, followed by a small scan of block totals. */
extern "C" __global__ void
ir_device_draw_scan(ir_device_draw *draws, unsigned count, ir_device_draw_status *blocks)
{
   if (threadIdx.x)
      return;
   ir_device_draw_status sum = {};
   unsigned end = min(count, (blockIdx.x + 1) * 256);
   for (unsigned i = blockIdx.x * 256; i < end; i++) {
      ir_device_draw &d = draws[i];
      d.vertex_prefix = sum.vertices; d.primitive_prefix = sum.primitives;
      d.vertex_group_prefix = sum.vertex_groups; d.setup_group_prefix = sum.setup_groups;
      d.geometry_group_prefix = sum.geometry_groups;
      if (d.vertices > ~0ull - sum.vertices || d.primitive_total > ~0ull - sum.primitives) {
         sum.invalid = 2;
         break;
      }
      sum.vertices += d.vertices; sum.primitives += d.primitive_total;
      sum.vertex_groups += d.vertex_groups; sum.setup_groups += d.setup_groups;
      sum.geometry_groups += d.geometry_groups;
   }
   blocks[blockIdx.x] = sum;
}

extern "C" __global__ void
ir_device_draw_prefix(ir_device_draw_status *blocks, unsigned count,
                       unsigned long long vertex_capacity, unsigned long long primitive_capacity,
                       ir_device_draw_status *status)
{
   if (threadIdx.x || blockIdx.x)
      return;
   ir_device_draw_status sum = {};
   for (unsigned i = 0; i < count; i++) {
      ir_device_draw_status local = blocks[i];
      blocks[i] = sum;
      if (local.invalid || local.vertices > ~0ull - sum.vertices || local.primitives > ~0ull - sum.primitives) {
         sum.invalid = 2;
         break;
      }
      sum.vertices += local.vertices; sum.primitives += local.primitives;
      sum.vertex_groups += local.vertex_groups; sum.setup_groups += local.setup_groups;
      sum.geometry_groups += local.geometry_groups;
   }
   sum.overflow = sum.invalid ? 2 : (sum.vertices > vertex_capacity ? 1u : 0u) |
                                    (sum.primitives > primitive_capacity ? 4u : 0u);
   *status = sum;
}

extern "C" __global__ void
ir_device_draw_add_prefix(ir_device_draw *draws, unsigned count, const ir_device_draw_status *blocks)
{
   unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
   if (i >= count)
      return;
   const ir_device_draw_status &sum = blocks[i / 256];
   draws[i].vertex_prefix += sum.vertices; draws[i].primitive_prefix += sum.primitives;
   draws[i].vertex_group_prefix += sum.vertex_groups; draws[i].setup_group_prefix += sum.setup_groups;
   draws[i].geometry_group_prefix += sum.geometry_groups;
}

extern "C" __global__ void
ir_device_draw_initialize(ir_epoch_work *vertex_work, unsigned vertices,
                           ir_epoch_work *setup_work, unsigned setup,
                           ir_epoch_work *geometry_work, unsigned geometry,
                           ir_primitive *primitives, unsigned count)
{
   unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
   if (i < vertices) vertex_work[i] = {~0u, 0};
   if (i < setup) setup_work[i] = {~0u, 0};
   if (i < geometry) geometry_work[i] = {~0u, 0};
   if (i < count) primitives[i] = {};
}

extern "C" __global__ void
ir_device_draw_expand(unsigned char *arena, const ir_device_draw *draws, unsigned count,
                       const ir_epoch_command *prototype, ir_epoch_command *commands,
                       ir_vertex_state *pulls, unsigned char *roots, unsigned root_bytes,
                       unsigned draw_id_offset, ir_ubo_table *uniforms, unsigned long long output_offset,
                       unsigned long long triangle_offset, unsigned long long vs_output_offset,
                       unsigned long long gs_indices_offset, unsigned long long gs_streams_offset,
                       ir_epoch_work *vertex_work, ir_epoch_work *setup_work, ir_epoch_work *geometry_work,
                       unsigned vertex_groups, unsigned setup_groups)
{
   unsigned i = blockIdx.x;
   if (i >= count)
      return;
   const ir_device_draw &draw = draws[i];
   prototype += draw.prototype;
   __shared__ ir_epoch_command cmd;
   ir_vertex_state *pull = pulls + i;
   for (unsigned b = threadIdx.x; b < sizeof(cmd); b += blockDim.x)
      ((unsigned char *)&cmd)[b] = ((const unsigned char *)prototype)[b];
   for (unsigned b = threadIdx.x; b < sizeof(*pull); b += blockDim.x)
      ((unsigned char *)pull)[b] = arena[prototype->vertex_state + b];
   __syncthreads();
   if (!threadIdx.x) {
      cmd.device_draw = 1;
      cmd.device_vertex_state = (unsigned long long)pull;
      pull->count = draw.count; pull->start = draw.first;
      pull->base_vertex = draw.base_vertex; pull->base_instance = draw.first_instance;
      cmd.instance_vertices = draw.count; cmd.instance_primitives = draw.primitives;
      cmd.input_vertex_count = (unsigned)draw.vertices;
      cmd.state.vertex_count = (unsigned)(cmd.gs_vertices ? draw.primitive_total : draw.vertices);
      cmd.gs_primitives = (unsigned)draw.input_primitives;
      cmd.state.triangle_count = cmd.count = (unsigned)draw.primitive_total;
      cmd.first = (unsigned)draw.primitive_prefix;
      cmd.output = output_offset + (cmd.gs_vertices ? draw.primitive_prefix : draw.vertex_prefix) * cmd.state.output_stride * 16;
      cmd.vs_output = vs_output_offset + draw.vertex_prefix * IR_RASTER_SLOTS * 16;
      cmd.gs_indices = gs_indices_offset + draw.primitive_prefix * 3 * 4;
      cmd.gs_streams = gs_streams_offset + draw.primitive_prefix * 4;
      cmd.triangle_offset = triangle_offset + draw.primitive_prefix * cmd.triangle_capacity * sizeof(ir_setup_triangle);
   }
   const ir_ubo_table *original = (const ir_ubo_table *)(arena + prototype->ubos[0]);
   unsigned char *dst = roots + (size_t)i * root_bytes;
   for (unsigned b = threadIdx.x; b < root_bytes; b += blockDim.x)
      dst[b] = original->buffers[0][b];
   __syncthreads();
   if (!threadIdx.x && draw_id_offset && draw_id_offset + 8 <= root_bytes) {
      *(unsigned *)(dst + draw_id_offset) = draw.draw_id;
      *(unsigned *)(dst + draw_id_offset + 4) = pull->index_size ? draw.base_vertex : draw.first;
   }
   ir_ubo_table *ubos = uniforms + i;
   for (unsigned b = threadIdx.x; b < sizeof(*ubos); b += blockDim.x)
      ((unsigned char *)ubos)[b] = ((const unsigned char *)original)[b];
   __syncthreads();
   if (!threadIdx.x) {
      ubos->buffers[0] = dst;
      cmd.device_ubos = (unsigned long long)ubos;
   }
   __syncthreads();
   for (unsigned b = threadIdx.x; b < sizeof(cmd); b += blockDim.x)
      ((unsigned char *)(commands + i))[b] = ((const unsigned char *)&cmd)[b];
   for (unsigned long long g = threadIdx.x; g < draw.vertex_groups; g += blockDim.x)
      vertex_work[draw.vertex_group_prefix + g] = {(unsigned)i, (unsigned)(g * 256)};
   for (unsigned long long g = threadIdx.x; g < draw.setup_groups; g += blockDim.x)
      setup_work[draw.setup_group_prefix + g] = {(unsigned)i, (unsigned)(g * 256)};
   for (unsigned long long g = threadIdx.x; g < draw.geometry_groups; g += blockDim.x)
      geometry_work[draw.geometry_group_prefix + g] = {(unsigned)i, (unsigned)(g * 256)};
}

static __device__ void ir_indirect_patch_batch(unsigned char *scratch,
                                               ir_epoch_command &cmd,
                                               ir_indirect &args,
                                               unsigned patches)
{
   unsigned *map = (unsigned *)(scratch + cmd.tess_patch_map);
   map[0] = patches;
   for (unsigned patch = 0; patch < patches; patch++)
      map[patch + 1] = patch * cmd.tess_input;
   unsigned width = cmd.tess_points ? 1 : cmd.tess_domain == 2 ? 2 : 3;
   cmd.gs_primitives = cmd.tess_patches * (24576 / width);
   cmd.state.triangle_count = cmd.count;
   cmd.state.vertex_count = cmd.gs_vertices ? cmd.count : 8192;
   args.primitive_id += patches;
}

extern "C" __global__ void
ir_indirect_kernel(unsigned char *arena, unsigned char *scratch,
                   ir_epoch_command *commands, unsigned *error)
{
   ir_epoch_command &cmd = commands[0];
   ir_vertex_state &state = *(ir_vertex_state *)(arena + cmd.vertex_state);
   ir_indirect &args = *(ir_indirect *)(arena + cmd.indirect);
   unsigned *fetch = (unsigned *)(scratch + cmd.fetch);
   unsigned *generated = (unsigned *)(scratch + cmd.generated);
   unsigned vertex_width = cmd.state.primitive_kind == IR_PRIMITIVE_POINT ? 1 :
                           cmd.state.primitive_kind == IR_PRIMITIVE_LINE ? 2 : 3;
   unsigned draws = args.draw_count;
   if (args.count_address)
      draws = min(draws, ir_vertex_load((const unsigned char *)args.count_address, 4));
   cmd.state.vertex_count = cmd.state.triangle_count = 0;
   if (cmd.gs_vertices)
      cmd.gs_primitives = 0;
   if (cmd.tess_patch_map)
      ((unsigned *)(scratch + cmd.tess_patch_map))[0] = 0;
   unsigned examined = 0, budget = 65536;
   if (*error) {
      args.done = 1;
      return;
   }
   while (args.draw < draws && examined++ < IR_INDIRECT_BATCH) {
      unsigned words = state.index_size ? 5 : 4;
      unsigned stride = args.stride ? args.stride : words * 4;
      unsigned long long offset = args.offset + (unsigned long long)args.draw * stride;
      if (!args.byte_count_stride && (offset > args.bytes || words * 4 > args.bytes - offset)) {
         atomicOr(error, IR_RASTER_ERROR_INDEX);
         args.done = 1;
         return;
      }
      unsigned params[5] = {};
      if (args.byte_count_stride) {
         unsigned counter = ir_vertex_load((const unsigned char *)args.address, 4);
         params[0] = (counter > args.byte_count_offset ? counter - args.byte_count_offset : 0) / args.byte_count_stride;
         params[1] = args.byte_count_instances;
         params[3] = args.byte_count_first_instance;
      } else {
         for (unsigned i = 0; i < words; i++)
            params[i] = ir_vertex_load((const unsigned char *)args.address + offset + i * 4, 4);
      }
      if (params[0] > 0xffffffffu - params[2]) {
         atomicOr(error, IR_RASTER_ERROR_INDEX);
         args.done = 1;
         return;
      }
      state.start = params[2];
      state.count = params[0];
      state.base_vertex = state.index_size ? (int)params[3] : 0;
      state.base_instance = params[words - 1];
      if (!params[0] || args.instance >= params[1]) {
         args.draw++; args.instance = args.scan = args.ready = args.primitive = args.primitive_id = 0;
         continue;
      }
#if IR_PIPELINE_STATISTICS
      if (cmd.statistics && !args.scan && !args.ready && !args.scanning) {
         unsigned long long vertices = params[0];
         if (state.restart) {
            vertices = 0;
            for (unsigned i = 0; i < params[0]; i++)
               vertices += !ir_restart_token(state, i);
         }
         atomicAdd((unsigned long long *)cmd.statistics, vertices);
      }
#endif
      cmd.instance = args.instance;
      if (args.draw_id_offset) {
         const ir_ubo_table *ubos = (const ir_ubo_table *)(arena + cmd.ubos[0]);
         if (args.draw_id_offset <= ubos->sizes[0] &&
             ubos->sizes[0] - args.draw_id_offset >= 8) {
            unsigned *root = (unsigned *)(ubos->buffers[0] + args.draw_id_offset);
            root[0] = args.draw;
            root[1] = state.index_size ? (unsigned)state.base_vertex : state.start;
         }
      }
      if (cmd.tess_patches && !args.scan && !args.ready)
         args.tess_generated_base = 0;
      cmd.gs_primitive_base = cmd.tess_patches ? args.tess_generated_base : args.primitive_id;
      cmd.tess_patch_base = args.primitive_id;
      unsigned out = 0;
      while (out < IR_INDIRECT_BATCH) {
         if (!args.ready) {
            if (args.scan >= params[0] && !args.scanning)
               break;
            if (state.restart) {
               if (!args.scanning) {
                  while (args.scan < params[0] && budget &&
                         ir_restart_token(state, args.scan)) {
                     args.scan++; budget--;
                  }
                  if (!budget) {
                     if (cmd.tess_patches) {
                        ir_indirect_patch_batch(scratch, cmd, args, out);
                     } else if (cmd.gs_vertices) {
                        cmd.gs_primitives = out;
                        cmd.state.triangle_count = cmd.state.vertex_count = out * cmd.gs_vertices * cmd.gs_invocations;
                        args.primitive_id += out;
                     } else {
                        cmd.state.triangle_count = out;
                        cmd.state.vertex_count = out * vertex_width;
                     }
                     return;
                  }
                  args.start = args.scan;
                  args.scanning = 1;
               }
               while (args.scan < params[0] && budget &&
                      !ir_restart_token(state, args.scan)) {
                  args.scan++; budget--;
               }
               if (!budget) {
                  if (cmd.tess_patches) {
                     ir_indirect_patch_batch(scratch, cmd, args, out);
                  } else if (cmd.gs_vertices) {
                     cmd.gs_primitives = out;
                     cmd.state.triangle_count = cmd.state.vertex_count = out * cmd.gs_vertices * cmd.gs_invocations;
                     args.primitive_id += out;
                  } else {
                     cmd.state.triangle_count = out;
                     cmd.state.vertex_count = out * vertex_width;
                  }
                  return;
               }
               args.scanning = 0;
            } else {
               args.start = args.scan;
               args.scan = params[0];
            }
            args.end = args.scan;
            if (args.scan < params[0])
               args.scan++;
            args.primitive = 0;
            args.ready = 1;
         }
         unsigned n = args.end - args.start;
         unsigned count = cmd.tess_patches ? n / cmd.tess_input
                          : cmd.gs_vertices
                              ? ir_gs_input_primitives(state.mode, n)
                              : ir_indirect_primitives(state.mode, n);
         while (args.primitive < count && out < IR_INDIRECT_BATCH) {
            if (cmd.tess_patches) {
               for (unsigned j = 0; j < cmd.tess_input; j++)
                  fetch[out * cmd.tess_input + j] =
                      args.start + args.primitive * cmd.tess_input + j;
               args.primitive++;
            } else if (cmd.gs_vertices) {
               for (unsigned j = 0; j < cmd.gs_inputs; j++)
                  fetch[out * cmd.gs_inputs + j] = args.start + poly_vertex_id_for_topology(
                     (mesa_prim)state.mode, cmd.state.flatshade_first,
                     args.primitive, j, count);
               args.primitive++;
            } else {
               unsigned ids[3];
               bool first = state.mode == 7 || state.mode == 8 ? !(args.primitive & 1) :
                            state.mode == 9 ? args.primitive == 0 : true;
               generated[out * 2] = first | (args.primitive == 0 ? 2u : 0u);
               if (first)
                  args.primitive_id++;
               generated[out * 2 + 1] = args.primitive_id - 1;
               ir_indirect_triangle(state.mode, n, args.primitive++,
                                     cmd.state.flatshade_first, ids);
               unsigned boundary_mask = 7;
               if (state.mode >= 7 && state.mode <= 9) {
                  boundary_mask = 0;
                  for (unsigned j = 0; j < 3; j++) {
                     unsigned a = ids[j], b = ids[(j+1)%3];
                     bool boundary;
                     if (state.mode == 9)
                        boundary = a + 1 == b || b + 1 == a || (min(a,b) == 0 && max(a,b) == n-1);
                     else {
                        unsigned q = (args.primitive-1)/2 * (state.mode == 7 ? 4 : 2);
                        unsigned cycle[4] = {q,q+1,q+2,q+3};
                        if (state.mode == 8) { cycle[0]=q+2;cycle[1]=q;cycle[2]=q+1;cycle[3]=q+3; }
                        boundary = false;
                        for (unsigned e=0;e<4;e++)
                           boundary |= (a==cycle[e] && b==cycle[(e+1)%4]) ||
                                       (b==cycle[e] && a==cycle[(e+1)%4]);
                     }
                     if (boundary) boundary_mask |= 1u << j;
                  }
               }
               generated[out * 2] |= boundary_mask << 2;
               for (unsigned j = 0; j < vertex_width; j++)
                  fetch[out * vertex_width + j] = args.start + ids[j];
            }
            out++;
         }
         if (args.primitive == count)
            args.ready = 0;
      }
      if (cmd.tess_patches) {
         ir_indirect_patch_batch(scratch, cmd, args, out);
      } else if (cmd.gs_vertices) {
         cmd.gs_primitives = out;
         cmd.state.triangle_count = cmd.state.vertex_count = out * cmd.gs_vertices * cmd.gs_invocations;
         args.primitive_id += out;
      } else {
         cmd.state.triangle_count = out;
         cmd.state.vertex_count = out * vertex_width;
      }
      if (!args.ready && args.scan >= params[0]) {
         args.instance++; args.scan = args.primitive_id = 0;
         if (args.instance == params[1]) {
            args.draw++; args.instance = 0;
         }
      }
      if (out)
         break;
   }
   args.done = args.draw >= draws;
}

#if IR_TESSELLATION
/* Restart closes the current patch segment. Complete patches are numbered
 * continuously across tokens; incomplete segment tails do not form patches.
 */
extern "C" __global__ void
ir_tess_patch_assemble(const unsigned char *arena, unsigned char *scratch,
                       const ir_epoch_command *commands, unsigned *error)
{
   const ir_epoch_command &cmd = commands[blockIdx.x];
   if (!cmd.tess_patch_map || cmd.indirect || threadIdx.x)
      return;
   const ir_vertex_state &state =
       *(const ir_vertex_state *)(arena + cmd.vertex_state);
   unsigned *map = (unsigned *)(scratch + cmd.tess_patch_map);
   unsigned first = 0, patches = 0;
   for (unsigned vertex = 0; vertex <= state.count; vertex++) {
      if (vertex != state.count && !ir_restart_token(state, vertex))
         continue;
      unsigned count = (vertex - first) / cmd.tess_input;
      for (unsigned patch = 0; patch < count; patch++)
         map[++patches] = first + patch * cmd.tess_input;
      first = vertex + 1;
   }
   map[0] = patches;
}

extern "C" __global__ void
ir_tess_indirect_generated_base(unsigned char *arena, unsigned char *scratch,
                                const ir_epoch_command *commands)
{
   const ir_epoch_command &cmd = commands[blockIdx.x];
   if (!cmd.indirect || !cmd.tess_patches || threadIdx.x)
      return;
   ir_indirect &args = *(ir_indirect *)(arena + cmd.indirect);
   unsigned patches = ((const unsigned *)(scratch + cmd.tess_patch_map))[0];
   const unsigned *counts = (const unsigned *)(scratch + cmd.tess_counts);
   unsigned width = cmd.tess_points ? 1 : cmd.tess_domain == 2 ? 2 : 3;
   for (unsigned patch = 0; patch < patches; patch++)
      args.tess_generated_base += counts[patch] / width;
}

#endif
