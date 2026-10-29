/* Each patch is owned by one wave64. Mesa's maximum level-64 quad needs
 * 24576 indices; raw domain IDs use the shared 8192-point patch stride.
 */
extern "C" __global__ void ir_tess_kernel(const unsigned char *arena,
                                          unsigned char *scratch,
                                          const ir_epoch_command *commands,
                                          const ir_epoch_work *work,
                                          unsigned *error, unsigned phase)
{
   const ir_epoch_work &job = work[blockIdx.x];
   const ir_epoch_command &cmd = commands[job.command];
   unsigned patch = job.first;
   unsigned slot = patch;
   if (cmd.tess_patch_group) {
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

   if (phase == 0) {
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

      float4 unused[IR_RASTER_SLOTS] = {};
      if (cmd.tcs_present) {
         if (threadIdx.x < cmd.tess_output &&
             !ir_run_tcs(
                 cmd.tcs, nullptr, unused,
                 (const unsigned char *const *)(arena + cmd.ubos[4]),
                 (const ir_shader_resources *)(arena + cmd.resources[4]),
                 ir_draw_id{}, false, &params,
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

      unsigned *counts = (unsigned *)(scratch + cmd.tess_counts) + patch;
      unsigned *coords = (unsigned *)(scratch + cmd.tess_allocs) + patch;
      poly_heap heap = {
          (unsigned char *)(scratch + cmd.tess_coords) +
              (size_t)slot * 8192 * 8,
          0,
          8192 * 8,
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
          (unsigned *)(scratch + cmd.tess_indices) + (size_t)slot * 24576;
      tp.partitioning = (poly_tess_partitioning)cmd.tess_partition;
      tp.points_mode = cmd.tess_points;

      __shared__ unsigned domain_count;
      if (threadIdx.x == 0)
         domain_count = 0;
      __syncthreads();
      /* Mesa records the exact number of domain points on allocation. */
      tp.statistic = &domain_count;
      if (threadIdx.x == 0) {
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
         if (*counts && cmd.tess_domain == 0)
            poly_tess_tri_process(&tp, 0, POLY_TESS_MODE_WITH_COUNTS);
         else if (*counts && cmd.tess_domain == 1)
            poly_tess_quad_process(&tp, 0, POLY_TESS_MODE_WITH_COUNTS);
         else if (*counts)
            poly_tess_isoline_process(&tp, 0, POLY_TESS_MODE_WITH_COUNTS);
         *coords += slot * 8192;
         for (unsigned i = 0; i < *counts; i++)
            tp.index_buffer[i] += patch * 8192;
      }
      __syncthreads();

      if (threadIdx.x == 0)
         ((unsigned *)(scratch + cmd.tess_vertex_offsets))[patch + 1] =
             domain_count;
      return;
   }

   const unsigned *offsets =
       (const unsigned *)(scratch + cmd.tess_vertex_offsets);
   unsigned domain_count = offsets[patch + 1] - offsets[patch];
   unsigned vertex_base = cmd.tess_patch_group ? 0 : offsets[patch];
   params.counts = (unsigned *)(scratch + cmd.tess_counts) + patch;
   params.coord_allocs = (unsigned *)(scratch + cmd.tess_allocs);
   params.patch_coord_buffer = (poly_tess_point *)(scratch + cmd.tess_coords);
   params.index_buffer =
       (unsigned *)(scratch + cmd.tess_indices) + (size_t)slot * 24576;
   params.ccw = cmd.tess_ccw && !cmd.tess_points && cmd.tess_domain != 2;
   for (unsigned i = threadIdx.x; i < domain_count; i += 64) {
      float4 output[IR_RASTER_SLOTS] = {};
      if (!ir_run_tes(cmd.tes, nullptr, output,
                      (const unsigned char *const *)(arena + cmd.ubos[5]),
                      (const ir_shader_resources *)(arena + cmd.resources[5]),
                      ir_draw_id{}, false,
                      &params, &vp, patch * 8192 + i, cmd.tess_patch_base))
         atomicOr(error, IR_RASTER_ERROR_STATE);
      float4 *dst = (float4 *)(scratch + cmd.tess_evaluation) +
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
