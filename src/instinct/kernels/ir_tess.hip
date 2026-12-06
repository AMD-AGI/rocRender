/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

/* Each patch is owned by one wave64. Mesa's maximum level-64 quad needs
 * 24576 indices; raw domain IDs use the shared 8192-point patch stride.
 */
extern "C" __global__ void ir_tess_kernel(const unsigned char *arena,
                                          unsigned char *scratch,
                                          const ir_epoch_command *commands,
                                          const ir_epoch_work *work,
                                          unsigned *error, unsigned phase)
{
   ir_epoch_work job = phase >= 2 ? ir_epoch_work{0, 0} : work[blockIdx.x];
   const ir_epoch_command *source = commands + job.command;
   const ir_epoch_command *storage = source;
   ir_tess_element *element = nullptr;
   unsigned point_base = 0, index_base = 0;
   if (phase >= 2) {
      /* Batched launches have one wave per window element, not tess_work. */
      const ir_tess_batch &batch =
          *(const ir_tess_batch *)(scratch + commands[0].tess_batch);
      if (blockIdx.x >= batch.element_count)
         return;
      element = (ir_tess_element *)(scratch + batch.elements) + blockIdx.x;
      if (phase != 2) {
         const ir_tess_chunk &chunk =
             ((const ir_tess_chunk *)(scratch + batch.chunks))[batch.current];
         if (blockIdx.x < chunk.first || blockIdx.x >= chunk.end)
            return;
         /* Oversized GS elements generate/evaluate once, then reuse topology. */
         if (chunk.primitive_base)
            return;
      }
      job.command = element->command;
      job.first = element->patch;
      source = commands + job.command;
      storage = commands + batch.command_first;
      point_base = element->point_base;
      index_base = element->index_base;
   }
   const ir_epoch_command &cmd = *source;
   const ir_epoch_command &output_cmd = *storage;
   unsigned patch = job.first;
   unsigned slot = patch;
   if (phase < 2 && cmd.tess_patch_group) {
      const ir_epoch_continuation *next =
          (const ir_epoch_continuation *)(scratch + cmd.continuation);
      if (!next->active)
         return;
      if (cmd.gs_vertices && next->patch_chunk)
         return;
      patch += next->patch;
      slot = job.first;
   }
   if (patch >= cmd.tess_patches)
      return;
   const unsigned *patch_map =
       cmd.tess_patch_map ? (const unsigned *)(scratch + cmd.tess_patch_map)
                          : nullptr;
   if (patch_map && patch >= patch_map[0])
      return;
   unsigned first_vertex =
       patch_map ? patch_map[patch + 1] : patch * cmd.tess_input;

   const float4 *vs = (const float4 *)(scratch + cmd.vs_output);
   float *tcs = (float *)(scratch + cmd.tess_control);
   poly_vertex_params vp = {};
   vp.output_buffer = (unsigned long long)(scratch + cmd.tess_vs);
   vp.outputs = cmd.vs_outputs;
   vp.verts_per_instance = cmd.tess_input;

   poly_tess_params params = {};
   params.tcs_buffer = tcs;
   params.tcs_per_vertex_outputs = cmd.tess_outputs;
   params.input_patch_size = cmd.tess_input;
   params.output_patch_size = cmd.tess_output;
   params.tcs_patch_constants = cmd.tess_constants;
   params.tcs_stride_el = cmd.tess_stride;
   params.patches_per_instance = cmd.tess_patches;
   params.nr_patches = cmd.tess_patches;
   for (unsigned i = 0; i < 4; i++)
      params.tess_level_outer_default[i] = cmd.tess_outer[i];
   for (unsigned i = 0; i < 2; i++)
      params.tess_level_inner_default[i] = cmd.tess_inner[i];

   const ir_vertex_state &vertex_state =
       *(const ir_vertex_state *)(arena + cmd.vertex_state);
   ir_draw_id ids = {};
   if (element) {
      ids.instance = cmd.instance;
      ids.base_instance = vertex_state.base_instance;
      ids.view_index = vertex_state.view_index;
   }
   if (phase == 0 || phase == 2 || phase == 3) {
      if (phase != 3) {
         unsigned slots = __popcll(cmd.vs_outputs);
         float4 *compact_vs = (float4 *)vp.output_buffer;
         for (unsigned v = threadIdx.x; v < cmd.tess_input; v += 64) {
            unsigned compact = 0;
            for (unsigned s = 0; s < 64; s++) {
               if ((cmd.vs_outputs >> s) & 1) {
                  size_t vertex = (size_t)first_vertex + v;
                  size_t compact_vertex = (size_t)patch * cmd.tess_input + v;
                  compact_vs[compact_vertex * slots + compact++] =
                      vs[vertex * IR_RASTER_SLOTS + s];
               }
            }
         }
         __syncthreads();

#if IR_PIPELINE_STATISTICS
         if (cmd.statistics && threadIdx.x == 0) {
            atomicAdd((unsigned long long *)cmd.statistics + 1, 1ull);
            if (cmd.tcs_present)
               atomicAdd((unsigned long long *)cmd.statistics + 8, 1ull);
         }
#endif
         float4 unused[IR_RASTER_SLOTS] = {};
         if (cmd.tcs_present) {
            if (threadIdx.x < cmd.tess_output &&
                !ir_run_tcs(
                    cmd.tcs, nullptr, unused,
                    (const unsigned char *const *)(arena + cmd.ubos[4]),
                    (const ir_shader_resources *)(arena + cmd.resources[4]),
                    ids, false, &params,
                    &vp, patch, cmd.tess_patch_base))
               atomicOr(error, IR_RASTER_ERROR_STATE);
         } else if (threadIdx.x == 0) {
            float *dst = tcs + (size_t)patch * cmd.tess_stride;
            for (unsigned i = 0; i < 4; i++)
               dst[i] = cmd.tess_outer[i];
            for (unsigned i = 0; i < 2; i++)
               dst[4 + i] = cmd.tess_inner[i];
            unsigned outslots = __popcll(cmd.tess_outputs);
            float4 *outputs = (float4 *)(dst + 6 + cmd.tess_constants * 4);
            for (unsigned v = 0; v < cmd.tess_output; v++) {
               unsigned compact = 0;
               for (unsigned s = 0; s < 64; s++) {
                  if ((cmd.tess_outputs >> s) & 1) {
                     size_t vertex = (size_t)first_vertex + v;
                     outputs[v * outslots + compact++] =
                         vs[vertex * IR_RASTER_SLOTS + s];
                  }
               }
            }
         }
         __syncthreads();

      }
      unsigned *counts = (unsigned *)(scratch + cmd.tess_counts) + patch;
      unsigned *coords = (unsigned *)(scratch + cmd.tess_allocs) + patch;
      poly_heap heap = {
          (unsigned char *)(scratch + output_cmd.tess_coords) +
              (size_t)(element ? point_base : slot * 8192) * 8,
          0,
          (element ? 8192 - point_base : 8192) * 8,
      };
      /* Each topology call operates on one patch, retaining its original TCS
       * storage offset. TES receives the original full-draw parameter
       * structure.
       */
      poly_tess_params tp = params;
      tp.tcs_buffer = tcs + (size_t)patch * cmd.tess_stride;
      tp.nr_patches = 1;
      tp.counts = counts;
      tp.coord_allocs = coords;
      tp.heap = &heap;
      tp.patch_coord_buffer = (poly_tess_point *)heap.base;
      tp.index_buffer =
          (unsigned *)(scratch + output_cmd.tess_indices) +
          (element ? index_base : (size_t)slot * 24576);
      tp.partitioning = (poly_tess_partitioning)cmd.tess_partition;
      tp.points_mode = cmd.tess_points;

      __shared__ unsigned domain_count;
      if (threadIdx.x == 0)
         domain_count = 0;
      __syncthreads();
      /* Mesa records the exact number of domain points on allocation. */
      tp.statistic = &domain_count;
      if (threadIdx.x == 0) {
         if (phase != 3) {
            if (!element) tp.statistic = nullptr;
            if (cmd.tess_domain == 0)
               poly_tess_tri_process(&tp, 0, POLY_TESS_MODE_COUNT);
            else if (cmd.tess_domain == 1)
               poly_tess_quad_process(&tp, 0, POLY_TESS_MODE_COUNT);
            else
               poly_tess_isoline_process(&tp, 0, POLY_TESS_MODE_COUNT);
            if (*counts > 24576) {
               atomicOr(error, IR_RASTER_ERROR_RANGE);
               *counts = 0;
            }
         }
         if (phase == 2) {
            element->indices = *counts;
            element->points = domain_count;
            if (domain_count > 8192) {
               atomicOr(error, IR_RASTER_ERROR_RANGE);
               element->indices = element->points = 0;
            }
         }
         /* COUNT exposes points too. Only the materialization statistic
          * is retained on the old path, avoiding double accounting. */
         domain_count = 0;
         tp.statistic = &domain_count;
         if (phase != 2) {
            if (*counts && cmd.tess_domain == 0)
               poly_tess_tri_process(&tp, 0, POLY_TESS_MODE_WITH_COUNTS);
            else if (*counts && cmd.tess_domain == 1)
               poly_tess_quad_process(&tp, 0, POLY_TESS_MODE_WITH_COUNTS);
            else if (*counts)
               poly_tess_isoline_process(&tp, 0, POLY_TESS_MODE_WITH_COUNTS);
            *coords += element ? point_base : slot * 8192;
            for (unsigned i = 0; i < *counts; i++)
               tp.index_buffer[i] += element ? point_base : patch * 8192;
         }
      }
      __syncthreads();

      if (threadIdx.x == 0 && !element)
         ((unsigned *)(scratch + cmd.tess_vertex_offsets))[patch + 1] =
             domain_count;
      return;
   }

   const unsigned *offsets =
       (const unsigned *)(scratch + cmd.tess_vertex_offsets);
   unsigned domain_count = element ? element->points : offsets[patch + 1] - offsets[patch];
   unsigned vertex_base = element ? point_base : cmd.tess_patch_group ? 0 : offsets[patch];
   params.counts = (unsigned *)(scratch + cmd.tess_counts) + patch;
   params.coord_allocs = (unsigned *)(scratch + cmd.tess_allocs);
   params.patch_coord_buffer = (poly_tess_point *)(scratch + output_cmd.tess_coords);
   params.index_buffer =
       (unsigned *)(scratch + output_cmd.tess_indices) +
       (element ? index_base : (size_t)slot * 24576);
   params.ccw = cmd.tess_ccw && !cmd.tess_points && cmd.tess_domain != 2;
#if IR_PIPELINE_STATISTICS
   if (cmd.statistics && threadIdx.x == 0)
      atomicAdd((unsigned long long *)cmd.statistics + 9, (unsigned long long)domain_count);
#endif
   for (unsigned i = threadIdx.x; i < domain_count; i += 64) {
      float4 output[IR_RASTER_SLOTS] = {};
      if (!ir_run_tes(cmd.tes, nullptr, output,
                      (const unsigned char *const *)(arena + cmd.ubos[5]),
                      (const ir_shader_resources *)(arena + cmd.resources[5]),
                      ids, false,
                      &params, &vp, patch * 8192 + i, cmd.tess_patch_base))
         atomicOr(error, IR_RASTER_ERROR_STATE);
      float4 *dst = (float4 *)(scratch + output_cmd.tess_evaluation) +
                    ((size_t)vertex_base + i) * IR_RASTER_SLOTS;
      for (unsigned s = 0; s < IR_RASTER_SLOTS; s++)
         dst[s] = output[s];
   }
}

/* Stream-ordered exclusive prefix: topology records exact unique domain counts.
 * No host wait or readback is needed before launching the TES phase.
 */
extern "C" __global__ void
ir_tess_vertex_prefix(unsigned char *scratch, const ir_epoch_command *commands)
{
   const ir_epoch_command &cmd = commands[blockIdx.x];
   if (!cmd.tess_patches || threadIdx.x)
      return;
   unsigned *offsets = (unsigned *)(scratch + cmd.tess_vertex_offsets);
   if (cmd.tess_patch_group) {
      const ir_epoch_continuation *next =
          (const ir_epoch_continuation *)(scratch + cmd.continuation);
      if (!next->active)
         return;
      if (cmd.gs_vertices && next->patch_chunk)
         return;
      unsigned patch = next->patch;
      if (cmd.tess_patch_map &&
          patch >= ((const unsigned *)(scratch + cmd.tess_patch_map))[0])
         return;
      if (!patch)
         offsets[0] = 0;
      offsets[patch + 1] += offsets[patch];
      return;
   }
   offsets[0] = 0;
   for (unsigned patch = 0; patch < cmd.tess_patches; patch++)
      offsets[patch + 1] += offsets[patch];
}

/* Advance a reusable GS/setup arena in stream order. Global primitive IDs
 * remain independent of the local output slots reused by each chunk.
 */
extern "C" __global__ void
ir_tess_continue(unsigned char *scratch, const ir_epoch_command *commands,
                 unsigned chunk)
{
   const ir_epoch_command &cmd = commands[blockIdx.x];
   if (!cmd.continuation || threadIdx.x)
      return;
   ir_epoch_continuation *next =
       (ir_epoch_continuation *)(scratch + cmd.continuation);
   next->active = chunk >= cmd.continuation_first &&
                  chunk - cmd.continuation_first < cmd.continuation_chunks;
   next->chunk = next->active ? chunk - cmd.continuation_first : 0;
   if (cmd.tess_patch_group && cmd.gs_vertices) {
      unsigned width = cmd.tess_points ? 1 : cmd.tess_domain == 2 ? 2 : 3;
      unsigned per_patch = 24576 / width;
      unsigned capacity = cmd.count / (cmd.gs_vertices * cmd.gs_invocations);
      unsigned chunks = (per_patch + capacity - 1) / capacity;
      next->patch = next->chunk / chunks;
      next->patch_chunk = next->chunk % chunks;
      next->primitive_base =
          next->patch * per_patch + next->patch_chunk * capacity;
   } else {
      next->patch = cmd.tess_patch_group ? next->chunk : 0;
      next->patch_chunk = 0;
      next->primitive_base =
          cmd.tess_patch_group
              ? 0
              : next->chunk *
                    (cmd.count / (cmd.gs_vertices * cmd.gs_invocations));
   }
}

/* Initialize a consecutive window across the instance commands of ONE draw. */
extern "C" __global__ void
ir_tess_window(unsigned char *scratch, const ir_epoch_command *commands,
               unsigned long long first, unsigned count)
{
   ir_tess_batch &batch = *(ir_tess_batch *)(scratch + commands[0].tess_batch);
   unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
   if (!i) {
      batch.window_first = first;
      batch.element_count = count;
      batch.chunk_count = 0;
   }
   /* Initialize private continuation records once per epoch. Later chunks
    * write only the leader; non-leaders remain inactive for SO/legacy guards. */
   if (!first) {
      unsigned stride = gridDim.x * blockDim.x;
      for (unsigned c = i; c < batch.command_count; c += stride) {
         const ir_epoch_command &cmd = commands[batch.command_first + c];
         *(ir_epoch_continuation *)(scratch + cmd.continuation) = {};
      }
   }
   if (i >= count)
      return;
   unsigned long long ordinal = first + i;
   ir_tess_element &e = ((ir_tess_element *)(scratch + batch.elements))[i];
   e = {batch.command_first + (unsigned)(ordinal / batch.patches),
        (unsigned)(ordinal % batch.patches), 0, 0, 0, 0};
}

/* Ordered greedy pack, one wave (lane zero owns the scan). Capacities are
 * exactly those of the existing reusable point/index/GS/setup allocations.
 * No atomics or completion order can reorder instances, patches or SO. */
extern "C" __global__ void
ir_tess_pack(unsigned char *scratch, const ir_epoch_command *commands)
{
   if (threadIdx.x)
      return;
   ir_tess_batch &batch = *(ir_tess_batch *)(scratch + commands[0].tess_batch);
   const ir_epoch_command &cmd = commands[batch.command_first];
   ir_tess_element *elements = (ir_tess_element *)(scratch + batch.elements);
   ir_tess_chunk *chunks = (ir_tess_chunk *)(scratch + batch.chunks);
   unsigned width = cmd.tess_points ? 1 : cmd.tess_domain == 2 ? 2 : 3;
   unsigned capacity = cmd.gs_vertices ?
       cmd.count / (cmd.gs_vertices * cmd.gs_invocations) : cmd.count;
   /* Same upper bound as the host allocation. Trap before any out-of-bounds
    * write if a future topology/capacity change violates this invariant. */
   unsigned chunk_capacity = IR_TESS_WINDOW *
       ((24576 / width + capacity - 1) / capacity);
   unsigned n = 0, first = 0, points = 0, indices = 0;
   for (unsigned i = 0; i < batch.element_count; i++) {
      ir_tess_element &e = elements[i];
      unsigned primitives = e.indices / width;
      if (i > first && (points + e.points > 8192 ||
                        indices + e.indices > 24576 ||
                        indices / width + primitives > capacity)) {
         if (n >= chunk_capacity) __builtin_trap();
         chunks[n++] = {first, i, points, indices, 0, indices / width};
         first = i;
         points = indices = 0;
      }
      e.point_base = points;
      e.index_base = indices;
      if (primitives > capacity) {
         /* One element alone: keep the existing GS sub-chunk capacity. */
         for (unsigned base = 0; base < primitives; base += capacity) {
            if (n >= chunk_capacity) __builtin_trap();
            chunks[n++] = {i, i + 1, e.points, e.indices, base,
                           min(primitives - base, capacity)};
         }
         first = i + 1;
         points = indices = 0;
      } else {
         points += e.points;
         indices += e.indices;
      }
   }
   if (first < batch.element_count) {
      if (n >= chunk_capacity) __builtin_trap();
      chunks[n++] = {first, batch.element_count, points, indices, 0, indices / width};
   }
   batch.chunk_count = n;
}

extern "C" __global__ void
ir_tess_batch_continue(unsigned char *scratch, const ir_epoch_command *commands,
                       unsigned chunk_index)
{
   if (blockIdx.x || threadIdx.x)
      return;
   ir_tess_batch &batch = *(ir_tess_batch *)(scratch + commands[0].tess_batch);
   batch.current = chunk_index;
   const ir_epoch_command &cmd = commands[batch.command_first];
   ir_epoch_continuation &next =
       *(ir_epoch_continuation *)(scratch + cmd.continuation);
   const ir_tess_chunk &chunk =
       ((const ir_tess_chunk *)(scratch + batch.chunks))[chunk_index];
   /* Only the draw leader consumes the shared output/setup arena. */
   next.active = 1;
   next.chunk = chunk_index;
   next.primitive_base = chunk.primitive_base;
   next.primitives = chunk.primitives;
   next.patch = next.patch_chunk = 0;
}
