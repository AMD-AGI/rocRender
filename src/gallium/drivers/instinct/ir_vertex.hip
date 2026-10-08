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

extern "C" __global__ void
ir_vertex_kernel(const unsigned char *arena, unsigned char *scratch,
                 const ir_epoch_command *commands, const ir_epoch_work *work,
                 unsigned *error)
{
   const ir_epoch_work &job = work[blockIdx.x];
   const ir_epoch_command &cmd = commands[job.command];
   const ir_vertex_state *state = (const ir_vertex_state *)(arena + cmd.vertex_state);
   float4 *outputs = (float4 *)(scratch + ((cmd.gs_vertices || cmd.tess_patches)
                                               ? cmd.vs_output
                                               : cmd.output));
   const unsigned char *const *ubos = (const unsigned char *const *)(arena + cmd.ubos[0]);
   const ir_shader_resources *resources = cmd.resources[0] ?
      (const ir_shader_resources *)(arena + cmd.resources[0]) : nullptr;
   unsigned instance = cmd.instance;
   unsigned v = job.first + threadIdx.x;
   if (v >=
       (cmd.indirect
            ? (cmd.tess_patches
                   ? ((const unsigned *)(scratch + cmd.tess_patch_map))[0] *
                         cmd.tess_input
               : cmd.gs_vertices ? cmd.gs_primitives * cmd.gs_inputs
                                 : cmd.state.vertex_count)
            : state->count))
      return;

   unsigned source = cmd.indirect ?
      ((const unsigned *)(scratch + cmd.fetch))[v] : v;
   unsigned long long source_vertex = (unsigned long long)state->start + source;
   unsigned raw = (unsigned)source_vertex;
   unsigned zero_base = source;
   bool invalid_index = source_vertex > 0xffffffffull;
   if (state->index_size) {
      unsigned long long offset = source_vertex * state->index_size;
      invalid_index |= !state->indices || offset > state->index_bytes ||
                       state->index_size > state->index_bytes - min(offset, state->index_bytes);
      if (invalid_index) {
         /* Use the same bounded fetch fallback even without robust access. */
         raw = 0;
      } else {
         raw = ir_vertex_load((const unsigned char *)state->indices + offset,
                              state->index_size);
         if (state->restart && raw == state->restart_index)
            return;
      }
      zero_base = raw;
   }
   unsigned vertex = raw + (state->index_size ? state->base_vertex : 0);
   ir_draw_id ids = {vertex, zero_base, instance,
                     state->index_size ? (unsigned)state->base_vertex : 0,
                     state->base_instance, state->view_index};
   float4 input[IR_VERTEX_INPUT_SLOTS], output[IR_RASTER_SLOTS] = {};
#pragma unroll
   for (unsigned i = 0; i < IR_VERTEX_INPUT_SLOTS; i++) input[i] = make_float4(0.f, 0.f, 0.f, 0.f);
   for (unsigned a = 0; a < state->num_elements; a++) {
      const ir_vertex_element &elem = state->elements[a];
      unsigned long long index = elem.divisor ?
         (unsigned long long)state->base_instance + instance / elem.divisor : vertex;
      bool valid = !invalid_index && elem.address &&
                   (!elem.stride || index <= elem.size / elem.stride);
      unsigned long long offset = valid ? index * elem.stride : 0;
      valid &= offset <= elem.size && elem.bytes <= elem.size - min(offset, elem.size);
      /* Invalid fetches cannot form a pointer. Preserve format-defined missing
       * channels and supply zero for all channels backed by inaccessible bytes.
       */
      const unsigned char *p = valid ? (const unsigned char *)elem.address + offset : nullptr;
      unsigned channels[6] = {0, 0, 0, 0, 0,
         elem.pure_integer ? 1u : __float_as_uint(1.f)};
      for (unsigned c = 0; c < 4; c++)
         channels[c] = valid ? ir_vertex_channel_value(p, elem.channel[c]) : 0;
      float4 value = make_float4(
         __uint_as_float(channels[elem.swizzle[0]]),
         __uint_as_float(channels[elem.swizzle[1]]),
         __uint_as_float(channels[elem.swizzle[2]]),
         __uint_as_float(channels[elem.swizzle[3]]));
      /* Constant indices keep the shader inputs in registers. */
#pragma unroll
      for (unsigned slot = 0; slot < IR_VERTEX_INPUT_SLOTS; slot++)
         if (elem.slot == slot)
            input[slot] = value;
   }
   if (!ir_run_vs(cmd.vs, input, output, ubos, resources, ids, false))
      atomicOr(error, IR_RASTER_ERROR_STATE);
   unsigned long long mask = (cmd.gs_vertices || cmd.tess_patches) ? ~0ull : cmd.state.output_mask;
   unsigned stride = (cmd.gs_vertices || cmd.tess_patches) ? IR_RASTER_SLOTS : cmd.state.output_stride;
   unsigned compact = 0;
#pragma unroll
   for (unsigned slot = 0; slot < IR_RASTER_SLOTS; slot++)
      if (mask & (1ull << slot))
         outputs[(size_t)v * stride + compact++] = output[slot];
}

/* Segment the device index stream; topology templates remain Mesa-generated. */
static __device__ bool
ir_restart_token(const ir_vertex_state &state, unsigned v)
{
   unsigned long long offset = ((unsigned long long)state.start + v) * state.index_size;
   if (!state.indices || offset > state.index_bytes || state.index_size > state.index_bytes - min(offset, state.index_bytes)) {
      return true;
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
      if (offset > args.bytes || words * 4 > args.bytes - offset) {
         atomicOr(error, IR_RASTER_ERROR_INDEX);
         args.done = 1;
         return;
      }
      unsigned params[5] = {};
      for (unsigned i = 0; i < words; i++)
         params[i] = ir_vertex_load((const unsigned char *)args.address + offset + i * 4, 4);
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
      cmd.instance = args.instance;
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
