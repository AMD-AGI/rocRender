/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

#ifndef IR_NIR_H
#define IR_NIR_H

#include <stdint.h>
#include <stdbool.h>
#include <stdatomic.h>
#include "util/u_queue.h"
#include "util/mesa-blake3.h"
#include "ir_raster.h"
#include "ir_epoch.h"

#define IR_MAX_SLOTS IR_RASTER_SLOTS
enum ir_stage {
   IR_STAGE_VERTEX, IR_STAGE_FRAGMENT, IR_STAGE_COMPUTE, IR_STAGE_GEOMETRY,
   IR_STAGE_TESS_CTRL, IR_STAGE_TESS_EVAL, IR_NUM_STAGES,
};


struct nir_shader;
struct ir_target;
struct ir_generic_shader;

struct ir_nir_resources {
   uint64_t output_slots;
   uint32_t buffers;
   uint32_t writes_memory;
   uint32_t images;
   uint32_t shared_size;
   uint32_t textures;
   /* Buffer views may be NULL for legal incomplete buffer textures. */
   uint32_t buffer_textures;
   uint32_t samplers;
   /* Gather ignores image/mipmap filtering; other sampler ops need it. */
   uint32_t filtered_samplers;
   uint32_t implicit_samplers;
   uint32_t cube_samplers;
   uint32_t volume_samplers;
   uint32_t needs_quads;
   uint32_t per_sample;
   /* Proven all-cheap guard predicate, with full original-FS quad replay. */
   bool fs_quad_split;
   /* Fragment execution has no effect when all color writes are disabled. */
   bool depth_elidable;
   /* Lane-local fragment execution, safe for visibility replay helpers. */
   bool vb_safe;
   /* Vertex position output is affine in one vertex input's xyz (w=1), with
    * coefficients from uniform-like loads only. Input location + 1, or 0. */
   uint32_t position_affine_input;
};

struct ir_stream_output_info {
   unsigned num_outputs;
   unsigned stride[4];
   struct ir_stream_output_decl output[IR_STREAM_OUTPUT_MAX_DECLS];
};
struct ir_shader {
   atomic_uint refs;
   struct util_queue_fence emit_fence;
   atomic_bool emitted;
   bool emit_queued;
   bool null_descriptors;
   bool rt_megakernel, rt_occupancy, rt_lean;
   char *emit_error;
   struct ir_exec_device *emit_screen;
   struct nir_shader *nir;
   char *source;
   /* Draw-cull variant of a vertex shader with a proven affine position
    * (resources.position_affine_input), or NULL. Compiled only into the
    * separate draw-cull module, never into the frame module. */
   char *cull_source;
   struct ir_generic_shader *generic;
   /* Prepared exact compute entrypoint; protected by device compile_mutex. */
   struct ir_hip_kernel *compute_kernel, *compute_indirect_kernel;
   char name[BLAKE3_HEX_LEN + 8];
   unsigned input_slot[IR_MAX_SLOTS];
   uint64_t inputs;
   struct ir_nir_resources resources;
   struct ir_stream_output_info stream_output;
   unsigned output_slot[IR_MAX_SLOTS];
};
struct ir_program {
   atomic_uint refs;
   struct ir_shader *vs;
   struct ir_shader *fs;
   struct ir_shader *gs, *tcs, *tes;
   struct ir_program *next;
};

/** Frontend NIR must have API-specific image/descriptor/I/O lowering applied.
 * Creation takes NIR ownership and schedules CPU emission off the critical path.
 * Metadata is immutable once emission completes. Frontends may prewarm shader
 * groups at pipeline creation; demand compilation uses the identical cache key.
 * No frontend state objects are accepted by these entry points.
 */
struct ir_exec_device;
struct ir_shader_options {
   bool null_descriptors;
   bool rt_megakernel;
   bool rt_occupancy;
   bool rt_lean;        /* apply IR_KERNEL_RT_LEAN waves_per_eu */
};
struct ir_shader *ir_shader_create(struct ir_exec_device *device, struct nir_shader *nir,
                                   const struct ir_shader_options *opts);
bool ir_shader_compile(struct ir_shader *shader, char **error);
void ir_shader_release(struct ir_shader *shader);
/** Build a graphics shader group from emitted core shaders. Array order is
 * IR_STAGE_*. Vertex and fragment are required; compute is not a member.
 * The group retains each shader and can be reused by recorded draws.
 */
struct ir_program *ir_program_create(struct ir_shader *const shaders[IR_NUM_STAGES]);
void ir_program_release(struct ir_program *program);
void ir_shader_prewarm(struct ir_exec_device *device, struct ir_shader *const shaders[3]);
/** Compile the exact compute module before publishing a frontend pipeline.
 * Reuses the shared module/disk cache and isolated compile helper. Emission
 * must have completed. Does not queue GPU work or require submission_mutex.
 */
bool ir_shader_prepare_compute(struct ir_exec_device *device, struct ir_shader *shader);

struct ir_nir_emit_options {
   const struct ir_target *target;      /* NULL = conservative */
   /* Optional generic bytecode is derived from the same lowered/validated NIR.
    * NULL bytecode means non-admission, not failure of specialized compilation. */
   struct ir_generic_shader **generic;
   bool null_descriptors;
   bool rt_megakernel;  /* software RT megakernel: stage-entry root laundering */
   bool rt_occupancy;   /* apply IR_KERNEL_RT waves_per_eu */
   bool rt_lean;        /* apply IR_KERNEL_RT_LEAN waves_per_eu instead */
   /* Emit the draw-cull variant instead: same function, plus the outward
    * interval enclosure of an affine position (position_affine_input). The
    * rendering variant is emitted without this and is unchanged by it. */
   bool draw_cull;
};

/* Returns malloc-owned HIP source, or NULL and a malloc-owned diagnostic.
 * Does not modify the input shader. Generated ABI:
 *   __device__ bool NAME(const float4 *inputs, float4 *outputs,
 *                        const unsigned char *const *ubos,
 *                        const struct ir_shader_resources *resources,
 *                        struct ir_draw_id draw_id, bool helper);
 * 64 input/output vec4 slots use Mesa semantic locations (data.location),
 * including VERT_ATTRIB_*, VARYING_SLOT_* and FRAG_RESULT_* as appropriate.
 * UBO offsets are bytes. true = completed, false = discarded fragment.
 */
char *ir_nir_emit(const struct nir_shader *shader, const char *name,
                  struct ir_nir_resources *resources,
                  const struct ir_nir_emit_options *options, char **error);
char *ir_nir_generic_source(char **error);

/* Mesa's shared advanced-blend equations emitted for the existing tile executor. */
char *ir_nir_blend_source(char **error);

#endif
