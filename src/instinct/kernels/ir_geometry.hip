/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

/* GS input assembly is not raster triangulation: adjacency keeps all 4/6
 * vertices, and PrimitiveID counts assembled primitives across restart cuts.
 * Store segment-local IDs and counts for Mesa's shared Poly assembly helper.
 */
extern "C" __global__ void
ir_geometry_restart(const unsigned char *arena, unsigned char *scratch,
                    const ir_epoch_command *commands, unsigned *error)
{
   const ir_epoch_command &cmd = commands[blockIdx.x];
   if (!cmd.restart || !cmd.gs_vertices)
      return;
   const ir_vertex_state &state = *(const ir_vertex_state *)(arena + cmd.vertex_state);
   unsigned *map = (unsigned *)(scratch + cmd.restart);
   __shared__ unsigned scan[256];
   unsigned lane = threadIdx.x, start = 0, total = 0;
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
      bool end = live && !token &&
         (v + 1 == state.count || ir_restart_token(state, v + 1));
      unsigned n = end ? ir_gs_input_primitives(state.mode, v + 1 - segment) : 0;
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
      for (unsigned i = 0; i < n; i++) {
         if (out + i >= cmd.gs_primitives) {
            atomicOr(error, IR_RASTER_ERROR_INDEX);
            break;
         }
         map[1 + (out + i) * 3] = segment;
         map[2 + (out + i) * 3] = i;
         map[3 + (out + i) * 3] = n;
      }
      total += scan[255];
      __syncthreads();
      base += min(state.count - base, 256u);
   }
   if (!lane)
      map[0] = min(total, cmd.gs_primitives);
}

/* One invocation per assembled input primitive; VS results are shared by
 * neighboring primitives instead of reexecuting the vertex shader.
 */
extern "C" __global__ void
ir_geometry_kernel(const unsigned char *arena, unsigned char *scratch,
                   const ir_epoch_command *commands, const ir_epoch_work *work,
                   unsigned *error)
{
   const ir_epoch_work &job = work[blockIdx.x];
   if (job.command == ~0u)
      return;
   const ir_epoch_command &cmd = commands[job.command];
   unsigned invocation = job.first + threadIdx.x;
   unsigned primitive_base = 0;
   if (cmd.continuation) {
      const ir_epoch_continuation *next =
          (const ir_epoch_continuation *)(scratch + cmd.continuation);
      primitive_base = next->primitive_base;
   }

   unsigned invocation_capacity = cmd.continuation
                                      ? cmd.count / cmd.gs_vertices
                                      : cmd.gs_primitives * cmd.gs_invocations;
   if (invocation >= invocation_capacity)
      return;
   unsigned primitive = primitive_base + invocation / cmd.gs_invocations;
   unsigned invocation_id = invocation % cmd.gs_invocations;

   /* Ordered fixed slots group all invocations of an input primitive together;
    * they own disjoint output storage while sharing the same VS results.
    */
   unsigned *indices = (unsigned *)(scratch + cmd.gs_indices) +
                        (size_t)invocation * cmd.gs_vertices * 3;
   for (unsigned i = 0; i < cmd.gs_vertices * 3; i++)
      indices[i] = ~0u;
   if (cmd.continuation &&
       !((const ir_epoch_continuation *)(scratch + cmd.continuation))->active)
      return;
   if (primitive >= cmd.gs_primitives)
      return;

   unsigned segment = 0, local = primitive, count = cmd.gs_primitives;
   if (cmd.device_draw) {
      unsigned instance = primitive / cmd.instance_primitives;
      local %= cmd.instance_primitives;
      count = cmd.instance_primitives;
      segment = instance * cmd.instance_vertices;
   }
   if (cmd.restart && !cmd.indirect) {
      const unsigned *map = (const unsigned *)(scratch + cmd.restart);
      if (primitive >= map[0])
         return;
      segment = map[1 + primitive * 3];
      local = map[2 + primitive * 3];
      count = map[3 + primitive * 3];
   }
   unsigned input_indices[6];
   const float4 *input;
   unsigned primitive_id = cmd.device_draw ? local : primitive;
   const ir_epoch_command *element_cmd = &cmd;
   if (cmd.tess_patches) {
      unsigned width = cmd.tess_points ? 1 : cmd.tess_domain == 2 ? 2 : 3;
      unsigned per_patch = 24576 / width;
      unsigned patch = primitive / per_patch;
      unsigned local = primitive % per_patch;
      if (cmd.tess_batch) {
         const ir_epoch_continuation &next =
             *(const ir_epoch_continuation *)(scratch + cmd.continuation);
         unsigned p = invocation / cmd.gs_invocations;
         if (p >= next.primitives)
            return;
         const ir_tess_element *element =
             ir_tess_primitive_element(scratch, cmd, p, &local);
         if (!element)
            return;
         patch = element->patch;
         element_cmd = commands + element->command;
      }
      if (!cmd.tess_batch && cmd.tess_patch_group && patch !=
          ((const ir_epoch_continuation *)(scratch + cmd.continuation))->patch)
         return;
      if (element_cmd->tess_patch_map &&
          patch >= ((const unsigned *)(scratch + element_cmd->tess_patch_map))[0])
         return;
      const unsigned *counts = (const unsigned *)(scratch + element_cmd->tess_counts);
      if (patch >= element_cmd->tess_patches || local >= counts[patch] / width)
         return;
      primitive_id = patch + element_cmd->tess_patch_base;
      const unsigned *topology = (const unsigned *)(scratch + cmd.tess_indices);
      for (unsigned i = 0; i < cmd.gs_inputs; i++) {
         unsigned index =
             (cmd.tess_batch ? primitive : cmd.tess_patch_group ? local : primitive) * width + i;
         if (!cmd.tess_ccw && width == 3 && i)
            index = i == 1 ? index + 1 : index - 1;
         unsigned raw = topology[index];
         const unsigned *offsets =
             (const unsigned *)(scratch + cmd.tess_vertex_offsets);
         input_indices[i] = cmd.tess_batch ? raw : cmd.tess_patch_group
                                ? raw % 8192
                                : offsets[raw / 8192] + raw % 8192;
      }
      input = (const float4 *)(scratch + cmd.tess_evaluation);
   } else {
      const ir_vertex_state *state = cmd.device_vertex_state ?
          (const ir_vertex_state *)cmd.device_vertex_state : (const ir_vertex_state *)(arena + cmd.vertex_state);
      for (unsigned i = 0; i < cmd.gs_inputs; i++) {
         input_indices[i] = cmd.indirect ? primitive * cmd.gs_inputs + i :
            segment + poly_vertex_id_for_topology((mesa_prim)state->mode,
               cmd.state.flatshade_first, local, i, count);
         if (input_indices[i] >= (cmd.indirect ? cmd.gs_primitives * cmd.gs_inputs :
                                  cmd.device_draw ? cmd.input_vertex_count : state->count)) {
            atomicOr(error, IR_RASTER_ERROR_INDEX);
            return;
         }
      }
      input = (const float4 *)(scratch + cmd.vs_output);
   }
   unsigned *streams = (unsigned *)(scratch + cmd.gs_streams) + (size_t)invocation * cmd.gs_vertices;
   float4 *emitted = (float4 *)(scratch + cmd.output) +
                     (size_t)invocation * cmd.gs_vertices * IR_RASTER_SLOTS;
   const unsigned char *const *ubos = cmd.device_ubos ?
      (const unsigned char *const *)cmd.device_ubos : (const unsigned char *const *)(arena + cmd.ubos[3]);
   const ir_shader_resources *resources = cmd.resources[3] ?
      (const ir_shader_resources *)(arena + cmd.resources[3]) : nullptr;
   float4 output[IR_RASTER_SLOTS] = {};
   ir_draw_id ids = {};
   if (cmd.tess_batch) {
      const ir_vertex_state &state =
          *(const ir_vertex_state *)(arena + element_cmd->vertex_state);
      ids.instance = element_cmd->instance;
      ids.base_instance = state.base_instance;
      ids.view_index = state.view_index;
   }
#if IR_PIPELINE_STATISTICS
   if (cmd.statistics) {
      ir_statistics_add(cmd.statistics, 3);
      if (!cmd.tess_patches)
         ir_statistics_add(cmd.statistics, 1, invocation_id == 0);
   }
#endif
   if (!ir_run_gs(cmd.gs, input, output, ubos, resources, ids, false, emitted,
                  indices, streams, primitive_id + (cmd.tess_patches ? 0 : cmd.gs_primitive_base), invocation_id,
                  cmd.state.flatshade_first, input_indices))
      atomicOr(error, IR_RASTER_ERROR_STATE);
}
