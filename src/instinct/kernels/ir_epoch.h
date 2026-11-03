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
   unsigned indirect;
   /* Derived GPU-driven draws retain all instances in one command. */
   unsigned device_draw, instance_vertices, instance_primitives, input_vertex_count;
   unsigned long long device_vertex_state, device_ubos;
   unsigned long long triangle_offset;
   unsigned triangle_capacity;
   unsigned sample_locations;
   unsigned clear;
   struct ir_epoch_clear c;
};

struct ir_epoch_continuation {
   unsigned chunk, primitive_base, primitives, active, patch, patch_chunk;
};

struct ir_epoch_work {
   unsigned command, first;
};

#endif
