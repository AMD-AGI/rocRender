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
#define IR_MAX_FRAMES 64
#define IR_MAX_BATCH 16
#define IR_CULL_MODULES 64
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
   /* Draw-cull modules by frame module key; see ir_cull_module_get. */
   mtx_t cull_mutex;
   unsigned cull_count;
   unsigned char cull_keys[IR_CULL_MODULES][BLAKE3_OUT_LEN];
   struct ir_hip_module *cull_modules[IR_CULL_MODULES];
   uint64_t compile_age;
   size_t compile_bytes;
   struct ir_hip_module *generic_module;
   atomic_bool generic_done, generic_started, generic_used, generic_cancel;
   mtx_t completion_mutex;
   struct u_cnd_monotonic completion;
   uint64_t completion_serial;
   char *blend_source;
   bool enable_bc;
   bool enable_vb;
   bool enable_vb_depthless;
};
/* Allocation identity describes imported aliases without frontend objects. */
struct ir_fence {
   unsigned refs;
   struct ir_hip_event *event;
};
struct ir_native_copy_group {
   unsigned first, end, offset, count;
   uint64_t bytes;
};
struct ir_command_stream {
   struct util_dynarray commands;
   struct util_dynarray copy_groups;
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
   /* Frontend proof: every device byte range [lo, hi) the sealed recording
    * may write (writes[2 * i], writes[2 * i + 1]). Unset means unknown. */
   bool writes_known;
   unsigned write_count;
   uint64_t *writes;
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
   /* Leader-owned staging survives until the shared deferred completion. */
   void *batch_upload_host, *batch_upload_device;
   size_t batch_upload_capacity;
   size_t capacity, scratch_capacity, scratch_bytes;
   struct util_dynarray indirect_allocations, indirect_metadata, indirect_retired;
   unsigned indirect_allocation_cursor;
   uint64_t indirect_slot_grows;
   struct ir_fence *fence;
   struct ir_hip_module *module;
   unsigned char module_key[BLAKE3_OUT_LEN];
   /* Prepared epochs and frame variants, valid until the frame is emitted. */
   struct util_dynarray epochs, variants;
   /* Prepared and uploaded, not yet emitted; batch_slots reserves batch tables. */
   bool deferred;
   unsigned batch_slots;
   /* Draw-cull bounds already accumulated by an earlier epoch of this frame,
    * by bounds key (struct ir_cull_key -> device record address). */
   void *cull_cache_mem;
   struct hash_table *cull_cache;
   /* scratch is the context's shared_scratch (not owned by this frame). */
   bool scratch_shared;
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
   /* Ring of frame slots in use order; slots beyond the inline three are
    * heap-allocated and frame addresses never move. */
   struct ir_frame *frames[IR_MAX_FRAMES];
   struct ir_frame ring[3];
   unsigned frame_count;
   unsigned frame_limit; /* zero preserves the legacy IR_MAX_FRAMES limit */
   /* Deferred frames in submission order; chain i is frames
    * [chain_first[i], chain_first[i + 1]) of one Vulkan submit. */
   struct ir_frame *deferred[IR_MAX_FRAMES];
   unsigned deferred_count, deferred_chains, chain_first[IR_MAX_FRAMES + 1];
   /* One stream-ordered large arena shared by device draws across frames.
    * Slot zero is setup/output scratch, slots 1..7 are bin wave storage,
    * and slot 8 is the tile-sized active list. */
   struct ir_indirect_allocation device_draw_arena[9];
   /* Epoch scratch of every non-batched frame of this context. Their kernels
    * run in stream order and every epoch initializes what it reads, so one
    * buffer serves them all; growth goes through ir_hip_free's retire path. */
   void *shared_scratch;
   size_t shared_scratch_capacity;
   unsigned current_frame;
   bool robust, submit_failed, out_of_memory;
   unsigned active_occlusion, active_primitive_queries;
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
bool ir_exec_context_grow(struct ir_exec_context *ctx);
#endif
