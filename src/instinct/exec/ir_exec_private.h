/* SPDX-License-Identifier: MIT */
#ifndef IR_EXEC_PRIVATE_H
#define IR_EXEC_PRIVATE_H
#include "ir_exec.h"
#include "ir_state.h"

#define IR_MAX_SLOTS IR_RASTER_SLOTS
enum ir_stage {
   IR_STAGE_VERTEX, IR_STAGE_FRAGMENT, IR_STAGE_COMPUTE, IR_STAGE_GEOMETRY,
   IR_STAGE_TESS_CTRL, IR_STAGE_TESS_EVAL, IR_NUM_STAGES,
};
#include "ir_hip.h"
#include "ir_nir.h"
#include "ir_raster.h"
#include "ir_epoch.h"
#include "ir_generic.h"
#include "util/u_dynarray.h"
#include "util/u_queue.h"
#include "util/mesa-blake3.h"
#include <stdatomic.h>
/* Admission counts include executing jobs, so util_queue_add_job never waits
 * for a queue slot. Refuse speculative work rather than resize the queue. */
#define IR_COMPILE_JOBS 16
#define IR_EPOCH_SCRATCH_BUDGET ((size_t)4 << 30)
#define IR_MODULE_CACHE_ENTRIES 32
#define IR_COMPILE_SOURCE_LIMIT (32 * 1024 * 1024)

struct ir_module_job {
   struct util_queue_fence fence;
   atomic_bool done;
   struct ir_hip *hip;
   char *source, *error;
   size_t bytes;
   struct ir_hip_module *module;
   unsigned char key[BLAKE3_OUT_LEN];
   uint64_t age;
};

struct ir_exec_device {
   struct ir_hip *hip;
   simple_mtx_t *submit_mutex;
   struct util_queue shader_queue, compile_queue;
   atomic_uint shader_jobs;
   mtx_t compile_mutex;
   struct ir_module_job *modules[IR_MODULE_CACHE_ENTRIES];
   uint64_t compile_age;
   size_t compile_bytes;
   struct ir_hip_module *generic_module;
   char *blend_source;
};
/* Allocation identity describes imported aliases without frontend objects. */
struct ir_resource_use {
   uint64_t address, size, offset, identity[2];
};
struct ir_stream_output_info {
   unsigned num_outputs;
   unsigned stride[4];
   struct ir_stream_output_decl output[64];
};
struct ir_profile {
   bool enabled;
   const void *context;
   uint64_t id, draws, clears, dispatches, epochs, launches, upload_bytes, graph_launches, uploads;
   int64_t record_ns, submit_start, submit_ns, completion_ns, recycle_wait_ns;
   uint64_t indirect_batches;
   int64_t indirect_wait_ns;
};
struct ir_fence {
   unsigned refs;
   struct ir_hip_event *event;
};
struct ir_frame {
   struct ir_profile profile;
   struct util_dynarray commands;
   struct util_dynarray clears;
   struct util_dynarray resources;
   struct util_dynarray upload;
   struct util_dynarray relocations;
   unsigned last_resources[IR_NUM_STAGES], last_generic_code[IR_NUM_STAGES];
   const struct ir_generic_shader *last_generic[IR_NUM_STAGES];
   void *host, *device, *scratch;
   size_t capacity, scratch_capacity, scratch_bytes;
   struct ir_fence *fence;
   struct ir_hip_module *module;
   unsigned char module_key[BLAKE3_OUT_LEN];
   struct ir_hip_graph *graph;
   unsigned char graph_key[BLAKE3_OUT_LEN];
   uint64_t graph_kernels;
   bool graph_seen;
};
struct ir_shader {
   atomic_uint refs;
   struct util_queue_fence emit_fence;
   atomic_bool emitted;
   bool emit_queued;
   char *emit_error;
   struct ir_exec_device *emit_screen;
   struct nir_shader *nir;
   char *source;
   struct ir_generic_shader *generic;
   char name[BLAKE3_HEX_LEN + 8];
   unsigned input_slot[IR_MAX_SLOTS];
   uint64_t inputs;
   struct ir_nir_resources resources;
   struct ir_stream_output_info stream_output;
   unsigned output_slot[IR_MAX_SLOTS];
};
struct ir_program {
   unsigned refs;
   struct ir_shader *vs;
   struct ir_shader *fs;
   struct ir_shader *gs, *tcs, *tes;
   struct ir_program *next;
};
struct ir_relocation {
   unsigned offset, target;
};
struct ir_draw {
   struct ir_program *program;
   struct ir_raster_state state;
   void *depth;
   unsigned vertex_state, indices, edge_masks, indirect, stream_output, viewports;
   unsigned ubos[IR_NUM_STAGES], resources[IR_NUM_STAGES];
   unsigned instances, input_vertices, input_primitives;
   bool restart;
   unsigned tess_input;
   float tess_outer[4], tess_inner[2];
   unsigned read_start, read_end;
   struct ir_resource_use color_resources[IR_MAX_RENDER_TARGETS], depth_resource;
};
struct ir_compute {
   struct ir_shader *shader;
   unsigned block[3], grid[3];
   unsigned ubos, resources;
};
struct ir_command {
   bool draw, compute;
   union {
      struct ir_draw d;
      struct ir_compute cs;
      struct {
         struct ir_hip_clear_batch batch;
         unsigned offset;
      } clear;
   };
};
struct ir_exec_context {
   struct ir_exec_device *screen;
   struct ir_frame frames[3];
   unsigned current_frame;
   bool robust, profile_enabled, graph_enabled;
   unsigned active_occlusion, active_primitive_queries;
   uint64_t next_profile_id;
   struct ir_exec_context *next;
};

void ir_exec_context_init(struct ir_exec_context *ctx, struct ir_exec_device *screen);
void ir_exec_context_finish(struct ir_exec_context *ctx);
void ir_exec_device_init(struct ir_exec_device *screen, struct ir_hip *hip);
void ir_exec_device_finish(struct ir_exec_device *screen);
void ir_exec_check_completed(struct ir_exec_device *screen);
void ir_exec_submit(struct ir_exec_context *ctx, struct ir_fence **fence);
void ir_exec_submit_batch(struct ir_exec_context *ctx, struct ir_fence **fence);
void ir_fence_reference(struct ir_fence **ptr, struct ir_fence *fence);
void ir_frame_recycle(struct ir_exec_device *screen, struct ir_frame *frame);
struct ir_frame *ir_recording_frame(struct ir_exec_context *ctx);
unsigned ir_frame_alloc(struct ir_frame *frame, const void *data, size_t bytes);
unsigned ir_frame_alloc_shared(struct ir_frame *frame, unsigned *last, const void *data, size_t bytes);
void ir_frame_relocate(struct ir_frame *frame, unsigned offset, unsigned target);
void ir_finish_clears(struct ir_frame *frame);
void ir_program_release(struct ir_program *program);
void ir_shader_release(struct ir_shader *shader);
void ir_shader_emit(struct ir_shader *shader, const char *name, const char *label, const char *reject);
void ir_shader_emit_execute(void *data, void *gdata, int index);
void ir_shader_emit_cleanup(void *data, void *gdata, int index);
void ir_exec_prewarm(struct ir_exec_device *screen, struct ir_shader *const shaders[3]);
#endif
