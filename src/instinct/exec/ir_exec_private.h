/* SPDX-License-Identifier: MIT */
#ifndef IR_EXEC_PRIVATE_H
#define IR_EXEC_PRIVATE_H
#include "ir_exec.h"
#include "ir_state.h"

#define IR_MAX_SLOTS IR_RASTER_SLOTS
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
   unsigned waiters; /* Protected by compile_mutex. */
   struct ir_hip *hip;
   struct ir_exec_device *screen;
   char *source, *error;
   size_t bytes;
   struct ir_hip_module *module;
   unsigned char key[BLAKE3_OUT_LEN];
   uint64_t age;
};

struct ir_exec_device {
   struct ir_hip *hip;
   simple_mtx_t *submit_mutex;
   struct util_queue shader_queue, compile_queue, generic_queue;
   atomic_uint shader_jobs;
   atomic_bool submission_failure_reported;
   /* Lock order: compile_mutex before ready_mutex; ready readers never compile. */
   mtx_t compile_mutex, ready_mutex;
   struct ir_module_job *modules[IR_MODULE_CACHE_ENTRIES];
   uint64_t compile_age;
   size_t compile_bytes;
   struct ir_hip_module *generic_module;
   atomic_bool generic_done, generic_started, generic_used, generic_cancel;
   bool generic_debug, generic_low_priority, generic_draw_trigger;
   mtx_t completion_mutex;
   struct u_cnd_monotonic completion;
   uint64_t completion_serial, generic_frames, exact_frames, generic_draws, generic_full_draws;
   char *blend_source;
   bool enable_bc;
};
/* Allocation identity describes imported aliases without frontend objects. */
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
struct ir_command_stream {
   struct ir_profile profile;
   struct util_dynarray commands;
   struct util_dynarray clears;
   struct util_dynarray resources;
   struct util_dynarray upload;
   struct util_dynarray relocations;
   unsigned last_resources[IR_NUM_STAGES], last_generic_code[IR_NUM_STAGES];
   const struct ir_generic_shader *last_generic[IR_NUM_STAGES];
   bool sealed;
   bool statistics;
   /* Submission_mutex protects native resident arena publication. Sealed arena
    * bytes are immutable, so overlapping submissions may share this upload.
    */
   struct ir_hip *resident_hip;
   void *resident_host, *resident_device;
   size_t resident_capacity;
   bool resident_valid;
   struct ir_hip_graph *resident_graph;
};
struct ir_indirect_allocation {
   void *pointer;
   size_t size;
   bool raster;
};
struct ir_frame {
   struct ir_command_stream stream;
   const struct ir_command_stream *recorded;
   void *host, *device, *scratch;
   size_t capacity, scratch_capacity, scratch_bytes;
   struct util_dynarray indirect_allocations, indirect_metadata, indirect_retired;
   unsigned indirect_allocation_cursor;
   uint64_t indirect_slot_grows;
   struct ir_fence *fence;
   struct ir_hip_module *module;
   unsigned char module_key[BLAKE3_OUT_LEN];
   struct ir_hip_graph *graph;
   unsigned char graph_key[BLAKE3_OUT_LEN];
   uint64_t graph_kernels;
   bool graph_seen;
};
struct ir_relocation {
   unsigned offset, target;
};
struct ir_submission {
   struct ir_exec_device *device;
   struct ir_exec_context *context;
   bool context_owned, batch;
   struct ir_hip_event *event;
};
struct ir_exec_context {
   struct ir_exec_device *screen;
   struct ir_submission submission;
   struct ir_frame frames[3];
   /* One stream-ordered large arena shared by device draws across frames.
    * Slot zero is setup/output scratch, slots 1..7 are bin wave storage,
    * and slot 8 is the tile-sized active list. */
   struct ir_indirect_allocation device_draw_arena[9];
   unsigned current_frame;
   bool robust, profile_enabled, graph_enabled, submit_failed, out_of_memory;
   unsigned active_occlusion, active_primitive_queries;
   uint64_t next_profile_id;
   struct ir_exec_context *next;
};

void ir_exec_device_init(struct ir_exec_device *screen, struct ir_hip *hip);
void ir_exec_device_finish(struct ir_exec_device *screen);
void ir_exec_check_completed(struct ir_exec_device *screen);
void ir_exec_submit(struct ir_exec_context *ctx, struct ir_fence **fence);
void ir_exec_submit_batch(struct ir_exec_context *ctx, struct ir_fence **fence);
void ir_fence_reference(struct ir_fence **ptr, struct ir_fence *fence);
void ir_frame_recycle(struct ir_exec_device *screen, struct ir_frame *frame);
void ir_shader_emit_execute(void *data, void *gdata, int index);
void ir_shader_emit_cleanup(void *data, void *gdata, int index);
void ir_exec_prewarm(struct ir_exec_device *screen, struct ir_shader *const shaders[3]);
void ir_exec_context_init(struct ir_exec_context *ctx, struct ir_exec_device *screen);
void ir_exec_context_finish(struct ir_exec_context *ctx);
#endif
