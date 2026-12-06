/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

#ifndef IR_EPOCH_H
#define IR_EPOCH_H

#define IR_GS_MAX_VERTICES 256
#define IR_GS_MAX_INVOCATIONS 32
#define IR_GS_MAX_STREAMS 4
#define IR_STREAM_OUTPUT_MAX_DECLS 128
#define IR_QUERY_COUNTERS 14
#define IR_QUERY_GENERATED 1
#define IR_QUERY_WRITTEN 5
#define IR_QUERY_OVERFLOW 9
#define IR_QUERY_OVERFLOW_ANY 13

struct ir_epoch_clear {
   unsigned x, y, width, height, bytes, depth, target;
   unsigned char value[16], mask[16];
};

struct ir_stream_output_decl {
   unsigned slot, component, components, buffer, offset, stream;
};

struct ir_stream_output {
   unsigned long long buffer[4], offset[4], written, overflow, overflow_any;
   unsigned long long query_written[4], query_needed[4];
   unsigned size[4], stride[4], buffer_stream[4], num_outputs;
   struct ir_stream_output_decl output[IR_STREAM_OUTPUT_MAX_DECLS];
};

struct ir_stream_output_reservation {
   unsigned long long offset[4];
   unsigned primitives[IR_GS_MAX_STREAMS];
};

/* Device-visible immutable command; offsets address the frame upload arena. */
struct ir_epoch_command {
   struct ir_raster_state state;
   unsigned vertex_state, indices, edge_masks, ubos[6], resources[6],
       stream_output, viewports;
   unsigned long long stream_output_result;
   unsigned vs, fs, gs, gs_vertices, gs_inputs, gs_primitives, gs_invocations, gs_primitive_base, instance, first, count;
   unsigned long long output, vs_output, gs_indices, gs_streams, restart, fetch, generated;
   unsigned tess_patch_base;
   unsigned tess_patches, tess_input, tess_output, tess_constants, tess_stride;
   unsigned tcs, tes, tcs_present, tess_domain, tess_partition, tess_points,
       tess_ccw;
   unsigned long long vs_outputs, tess_outputs;
   unsigned long long tess_control, tess_vs, tess_counts, tess_allocs,
       tess_coords, tess_indices, tess_evaluation, tess_vertex_offsets,
       tess_patch_map;
   float tess_outer[4], tess_inner[2];
   unsigned long long continuation;
   unsigned continuation_chunks, continuation_first, tess_patch_group;
   /* Nonzero only on CPU-driven, multi-chunk draws. All instance commands
    * share this reusable window/output arena; inputs and TCS remain private. */
   unsigned long long tess_batch;
   unsigned indirect;
   /* Derived GPU-driven draws retain all instances in one command. */
   unsigned device_draw, instance_vertices, instance_primitives, input_vertex_count;
   unsigned long long device_vertex_state, device_ubos;
   unsigned long long triangle_offset;
   unsigned triangle_capacity;
   unsigned sample_locations;
   unsigned clear;
   struct ir_epoch_clear c;
   /* Separate from clear payload: draw epochs may contain leading clears.
    * Removing the pointer from raster_state keeps total descriptor size fixed. */
   unsigned long long statistics;
   /* Zero disables the proven single-primitive, two-phase fragment path. */
   unsigned long long fs_split_queue, fs_split_primitives;
   unsigned fs_split_capacity;
   /* Plain triangle list: ir_vertex_triangles_kernel shades its vertices per
    * setup group (and rejects whole groups); ir_vertex_kernel skips it. */
   unsigned vertex_triangles;
};

/* One packed quad record: x/2 (14 bits), y/2 (14 bits), covered lanes (4 bits).
 * The coverage mask preserves raster clipping/scissor/depth rejection exactly. */
struct ir_fs_split_queue {
   unsigned count;
};

struct ir_epoch_continuation {
   unsigned chunk, primitive_base, primitives, active, patch, patch_chunk;
};

#define IR_TESS_WINDOW 4096
/* Small draws keep the per-patch path to avoid a host sync. Above this all-instance threshold, launches dominate. */
#define IR_TESS_BATCH_MIN_PATCHES 64

/* Elements are consecutive (instance command, per-instance patch) pairs.
 * Bases address the bounded chunk arena, not the original patch-stride heap. */
struct ir_tess_element {
   unsigned command, patch, points, indices, point_base, index_base;
};

struct ir_tess_chunk {
   unsigned first, end, points, indices, primitive_base, primitives;
};

struct ir_tess_batch {
   unsigned command_first, command_count, patches;
   unsigned element_count, chunk_count, current;
   unsigned long long window_first;
   unsigned long long elements, chunks;
};

/* Chunks split only at element boundaries, except a single oversized GS
 * element, whose primitive_base/primitives retain the existing sub-chunks. */
#ifdef __cplusplus
/* Statistics count actual stage executions. Reduce only participating active
 * lanes (early returns are legal); one global device atomic per wave. */
static __device__ __attribute__((always_inline)) void
ir_statistics_add(unsigned long long counter, unsigned bit,
                  unsigned long long value = 1)
{
   if (!counter) return;
   unsigned long long active = __ballot(true);
   unsigned leader = __ffsll(active) - 1;
   unsigned long long total = value;
   if (active == ~0ull) {
      for (unsigned delta = 32; delta; delta >>= 1)
         total += __shfl_down(total, delta, IR_WAVE_SIZE);
   } else {
      total = 0;
      while (active) {
         unsigned source = __ffsll(active) - 1;
         total += __shfl(value, source, IR_WAVE_SIZE);
         active &= active - 1;
      }
   }
   if ((threadIdx.x & (IR_WAVE_SIZE - 1u)) == leader && total)
      atomicAdd((unsigned long long *)counter + bit, total);
}

static __device__ const ir_tess_element *
ir_tess_primitive_element(const unsigned char *scratch,
                          const ir_epoch_command &cmd, unsigned primitive,
                          unsigned *local)
{
   const ir_tess_batch &batch = *(const ir_tess_batch *)(scratch + cmd.tess_batch);
   const ir_tess_chunk &chunk =
       ((const ir_tess_chunk *)(scratch + batch.chunks))[batch.current];
   const ir_tess_element *elements =
       (const ir_tess_element *)(scratch + batch.elements);
   unsigned width = cmd.tess_points ? 1 : cmd.tess_domain == 2 ? 2 : 3;
   if (primitive >= chunk.primitives)
      return nullptr;
   unsigned index = (primitive + chunk.primitive_base) * width;
   /* Upper bound over monotone index ends also skips culled (zero-size)
    * elements. Avoid a linear scan per setup primitive/GS invocation. */
   unsigned first = chunk.first, end = chunk.end;
   while (first < end) {
      unsigned mid = first + (end - first) / 2;
      if (elements[mid].index_base + elements[mid].indices <= index)
         first = mid + 1;
      else
         end = mid;
   }
   if (first == chunk.end)
      return nullptr;
   *local = (index - elements[first].index_base) / width;
   return elements + first;
}
#endif

struct ir_epoch_work {
   unsigned command, first;
};

/* One camera of a cross-camera vertex launch: the unbatched kernel's arguments. */
struct ir_vertex_camera {
   const unsigned char *arena;
   unsigned char *scratch;
   const struct ir_epoch_command *commands;
   const struct ir_epoch_work *work;
   unsigned *error;
   unsigned groups;
};

#endif
