/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

#ifndef IR_RASTER_H
#define IR_RASTER_H

#define IR_MAX_RENDER_TARGETS 8
#define IR_MAX_VIEWPORTS 16

/* Packed color layouts; other plain formats use IR_TEXTURE_BUFFER metadata. */
#define IR_COLOR_RGBA8 0
#define IR_COLOR_BGRA8 1
#define IR_COLOR_RGBX8 2
#define IR_COLOR_BGRX8 3
#define IR_COLOR_B5G6R5 4
#define IR_COLOR_B4G4R4A4 5
#define IR_COLOR_B5G5R5A1 6

#define IR_PRIMITIVE_TRIANGLE 0
#define IR_PRIMITIVE_LINE 1
#define IR_PRIMITIVE_POINT 2
#define IR_SETUP_FRONT 16u

#define IR_RASTER_SLOTS 64
#define IR_RASTER_INTERP_SMOOTH 0
#define IR_RASTER_INTERP_FLAT 1
#define IR_RASTER_INTERP_LINEAR 2
#define IR_RASTER_DEPTH_NONE 0
#define IR_RASTER_DEPTH_Z24S8 1
#define IR_RASTER_DEPTH_Z32F 2
#define IR_RASTER_DEPTH_Z16 3
#define IR_RASTER_DEPTH_Z32FS8 4
#define IR_RASTER_ERROR_CLIP 1u
#define IR_RASTER_ERROR_RANGE 2u
#define IR_RASTER_ERROR_INDEX 4u
#define IR_RASTER_ERROR_STATE 8u

/* IR_FUNC_* and IR_STENCIL_OP_* values; ref and masks are eight bits. */
struct ir_stencil_state {
   unsigned func, fail_op, zfail_op, zpass_op;
   unsigned value_mask, write_mask, ref;
};

/* Vulkan policy bit in logicop_enable; GL retains boolean 0/1 semantics. */
#define IR_LOGICOP_DISABLE_SRGB 2u

/* Stored-depth bounds test enable in clip_plane_enable; GL leaves it clear. */
#define IR_DEPTH_BOUNDS_ENABLE (1u << 8)

/* Color target state; shared verbatim with runtime-compiled HIP. */
struct ir_color_state {
   unsigned long long address;
   unsigned stride, layers, format, bytes, mask, srgb;
   unsigned long long layer_stride;
   unsigned blend_enable, blend_func[2], blend_src[2], blend_dst[2];
   unsigned advanced_blend, advanced_blend_clamp;
};

/* Viewport and depth-range transforms are already lowered by the frontend. */
struct ir_viewport_state {
   float scale[3], translate[3];
   unsigned minx, miny, maxx, maxy;
};

/* Immutable frameplane/command state. Strides are bytes. Color uses an
 * IR_COLOR_* packed format. Comparisons use IR_FUNC_* numeric values.
 * front_ccw describes post-viewport XY coordinates; cull bits are front=1/back=2.
 * active_inputs is a semantic-slot mask. POSITION is filled
 * as gl_FragCoord. Canonical clip planes are handled before rasterization;
 * unsupported numeric ranges signal an error rather than rendering silently.
 * depth_output is zero without a depth export, otherwise its semantic slot + 1.
 */
struct ir_raster_state {
   unsigned view_index, multiview;
   unsigned rasterizer_discard;
   unsigned long long occlusion, generated_primitives;
   unsigned width, height, depth_stride, nr_cbufs;
   unsigned layers, layered, layer_slot, depth_layers;
   unsigned long long depth_layer_stride;
   unsigned viewport_slot, primitive_id_slot;
   unsigned vertex_count, triangle_count, position_slot, color_outputs;
   float viewport_scale[3], viewport_translate[3];
   unsigned long long output_mask;
   unsigned output_stride;
   unsigned depth_format, depth_func;
   struct ir_color_state cbufs[IR_MAX_RENDER_TARGETS];
   unsigned depth_test, depth_write, cull_face, front_ccw;
   /* Every command in a depth raster launch must carry this proof. */
   unsigned depth_only;
   float offset_units, offset_scale, offset_clamp;
   unsigned offset_float;
   unsigned flatshade_first, clip_halfz, scissor_enable, depth_output;
   unsigned depth_clip_near, depth_clip_far, depth_clamp;
   /* Bits 0-7 are user clip planes; bit 8 enables depth bounds. */
   unsigned clip_plane_enable, clip_distance_slot;
   unsigned cull_distance_start, cull_distance_count;
   /* IR_BLEND_* equations and IR_BLENDFACTOR_* factors, RGB then alpha. */
   /* Bit 0 enables logic ops; bit 1 bypasses them for sRGB (Vulkan only). */
   unsigned logicop_enable, logicop_func; /* IR_LOGICOP_* */
   float blend_color[4];
   unsigned stencil_bytes, stencil_enable;
   struct ir_stencil_state stencil[2];
   unsigned alpha_enable, alpha_func, alpha_unorm8;
   float alpha_ref;
   unsigned primitive_kind;
   unsigned fill_front, fill_back, edgeflag_slot, polygon_offset_mask;
   float polygon_line_width, polygon_point_size;
   unsigned polygon_stipple_enable, polygon_stipple[32];
   unsigned point_line_tri_clip;
   unsigned point_quad, point_size_slot, point_smooth;
   unsigned sprite_upper_left, point_bottom_edge;
   unsigned precise_interpolation;
   unsigned sprite_inputs[2];
   float primitive_size;
   /* Zero preserves the GL point-size limit; frontends may provide a bound. */
   float point_size_max;
   unsigned line_smooth, line_rectangular, line_bottom_edge;
   unsigned line_stipple_pattern, line_stipple_factor, line_stipple_reset;
   unsigned face_slot;
   unsigned sample_count, sample_mask, multisample, per_sample;
   unsigned single_sample_coverage;
   /* Interned sample state: zero selects the core GL preset; nonzero names a
    * device float[15][2] table indexed by sample_count - 1 + sample.
    * Custom tables are immutable and frontend-owned through completion.
    */
   unsigned long long sample_locations;
   unsigned alpha_to_coverage, alpha_to_coverage_dither, alpha_to_one;
   unsigned centroid_inputs[2];
   unsigned needs_quads, writes_memory, early_fragment_tests;
   unsigned active_inputs[2];
   unsigned interpolation[IR_RASTER_SLOTS];
   float depth_bounds_min, depth_bounds_max;
};

/* Fixed slots preserve primitive/fan order without atomics or compaction. */
#define IR_SETUP_MAX_TRIANGLES 15

struct ir_setup_edge {
   long long constant;
   int x, y;
};

struct ir_setup_triangle {
   float sx[3], sy[3], sz[3], iw[3];
   float weight[3][3], denom, depth_bias;
   unsigned stipple_length, stipple_phase;
   float point_size;
   struct ir_setup_edge edges[4];
   unsigned top_left; /* Edge inclusion bits 0..3; front face in bit 4. */
};

struct ir_primitive {
   unsigned command, raster_kind, polygon_stipple_reset;
   unsigned ids[3], provoking, layer, viewport, primitive_id, stream;
   float original_w[3];
   float point_size;
   unsigned count;
   unsigned stipple_length, stipple_phase;
   struct ir_setup_triangle *triangles;
};

#ifdef __HIP_DEVICE_COMPILE__
static __device__ __forceinline__ float4
ir_output_slot(const float4 *vertices, unsigned vertex, unsigned slot,
               const ir_raster_state &state)
{
   unsigned long long bit = 1ull << slot;
   if (!(state.output_mask & bit))
      return make_float4(0.f, 0.f, 0.f, 0.f);
   unsigned compact = __popcll(state.output_mask & (bit - 1));
   return vertices[(size_t)vertex * state.output_stride + compact];
}
#endif

/* Shared verbatim with HIP source; float4/builtins come from hipRTC.
 *
 * ir_vertex_kernel(vertex_state, outputs, ubos, resources, instance, error)
 * outputs: float4[vertex_count][IR_RASTER_SLOTS].
 *
 * ir_raster_kernel(planes)
 * planes: immutable ir_frame_plane descriptors, selected by blockIdx.z.
 * primitives are ordered setup records; attachment addresses refer to the first
 * slice in each view, with descriptor.layer selecting the relative slice.
 * error is a zeroed device uint32 checked after completion. Grid XY covers
 * 16 by bins.tile_height pixel tiles, block size 16 * bins.tile_height.
 */

#endif
