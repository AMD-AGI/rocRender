#ifndef IR_RASTER_H
#define IR_RASTER_H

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

/* PIPE_FUNC_* and PIPE_STENCIL_OP_* values; ref and masks are eight bits. */
struct ir_stencil_state {
   unsigned func, fail_op, zfail_op, zpass_op;
   unsigned value_mask, write_mask, ref;
};

/* Passed by value to ir_raster_kernel. Strides are bytes. Color uses an
 * IR_COLOR_* packed format. Comparisons use PIPE_FUNC_* numeric values.
 * front_ccw describes post-viewport XY coordinates; cull bits are front=1/back=2.
 * active_inputs is a semantic-slot mask. POSITION is filled
 * as gl_FragCoord. Canonical clip planes are handled before rasterization;
 * unsupported numeric ranges signal an error rather than rendering silently.
 * depth_output is zero without a depth export, otherwise its semantic slot + 1.
 */
struct ir_raster_state {
   unsigned width, height, color_stride, depth_stride;
   unsigned vertex_count, triangle_count, position_slot, color_slot;
   float viewport_scale[3], viewport_translate[3];
   unsigned color_format, color_mask, depth_format, depth_func;
   unsigned depth_test, depth_write, cull_face, front_ccw;
   float offset_units, offset_scale, offset_clamp;
   unsigned offset_float;
   unsigned flatshade_first, clip_halfz, scissor_enable, depth_output;
   unsigned scissor_minx, scissor_miny, scissor_maxx, scissor_maxy;
   /* PIPE_BLEND_* equations and PIPE_BLENDFACTOR_* factors, RGB then alpha. */
   unsigned blend_enable, blend_func[2], blend_src[2], blend_dst[2];
   unsigned logicop_enable, logicop_func; /* PIPE_LOGICOP_* */
   float blend_color[4];
   unsigned stencil_bytes, stencil_enable;
   struct ir_stencil_state stencil[2];
   unsigned alpha_enable, alpha_func, alpha_unorm8;
   float alpha_ref;
   unsigned primitive_kind;
   unsigned point_line_tri_clip;
   unsigned point_quad, point_size_slot;
   unsigned sprite_upper_left, point_bottom_edge;
   unsigned sprite_inputs[2];
   float primitive_size;
   unsigned face_slot;
   unsigned sample_count, sample_mask, multisample;
   unsigned alpha_to_coverage, alpha_to_one;
   unsigned centroid_inputs[2];
   unsigned needs_quads;
   unsigned active_inputs[2];
   unsigned interpolation[IR_RASTER_SLOTS];
};

/* Fixed slots preserve primitive/fan order without atomics or compaction. */
#define IR_SETUP_MAX_TRIANGLES 7

struct ir_setup_edge {
   long long constant;
   int x, y;
};

struct ir_setup_triangle {
   float sx[3], sy[3], sz[3], iw[3];
   float weight[3][3], denom, depth_bias;
   struct ir_setup_edge edges[4];
   unsigned top_left; /* Edge inclusion bits 0..3; front face in bit 4. */
};

struct ir_primitive {
   unsigned command;
   unsigned ids[3], provoking;
   float original_w[3];
   float point_size;
   unsigned count;
   struct ir_setup_triangle triangles[IR_SETUP_MAX_TRIANGLES];
};

/* Shared verbatim with HIP source; float4/builtins come from hipRTC.
 *
 * ir_vertex_kernel(vertex_state, outputs, ubos, resources, instance, error)
 * outputs: float4[vertex_count][IR_RASTER_SLOTS].
 *
 * ir_raster_kernel(outputs, primitives, ubos, resources, color, depth,
 *                  state, error)
 * primitives: triangle_count ordered setup records. color/depth may be
 * NULL when their attachment is absent. error: zeroed device uint32, checked
 * after completion. Launch raster with grid ceil(width/16),ceil(height/16),
 * block256.
 */

#endif
