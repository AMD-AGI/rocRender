/* SPDX-License-Identifier: MIT */
#ifndef IR_EXEC_H
#define IR_EXEC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "ir_hip.h"
#include "util/format/u_formats.h"
#include "ir_nir.h"
#include "ir_raster.h"
#include "ir_state.h"
#include "ir_vertex.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ir_hip;
struct ir_hip_event;
struct ir_exec_device;
struct ir_command_stream;
struct ir_submission;
struct ir_shader;
struct ir_raster_state;
struct ir_vertex_state;
struct ir_texture;
struct ir_shader_resources;

/* Shared frontend proof for eliding fragment shading on depth-only draws.
 * color_writes counts only attached targets with a nonzero write mask. */
static inline bool
ir_raster_depth_only(const struct ir_nir_resources *fs,
                     const struct ir_raster_state *state, bool color_writes,
                     bool depth_attachment, ir_address depth,
                     bool depth_bounds, bool statistics, bool conservative)
{
   return fs && fs->depth_elidable && !color_writes && depth_attachment && depth &&
      state->depth_format && state->sample_count == 1 && !state->per_sample &&
      !state->alpha_to_coverage && state->depth_test &&
      (state->depth_func == IR_FUNC_NEVER || state->depth_func == IR_FUNC_LESS ||
       state->depth_func == IR_FUNC_LEQUAL || state->depth_func == IR_FUNC_GREATER ||
       state->depth_func == IR_FUNC_GEQUAL || state->depth_func == IR_FUNC_ALWAYS) &&
      !state->stencil_enable && !depth_bounds && !state->occlusion && !statistics &&
      !state->alpha_enable && !state->polygon_stipple_enable && !state->line_stipple_factor &&
      state->fill_front == IR_POLYGON_MODE_FILL && state->fill_back == IR_POLYGON_MODE_FILL &&
      !conservative;
}

enum ir_load_op {
   IR_LOAD_OP_LOAD,
   IR_LOAD_OP_CLEAR,
   IR_LOAD_OP_DONT_CARE,
};

enum ir_store_op {
   IR_STORE_OP_STORE,
   IR_STORE_OP_DONT_CARE,
};

enum ir_command_type {
   IR_CMD_DRAW,
   IR_CMD_DISPATCH,
   IR_CMD_CLEAR,
   IR_CMD_EPOCH_BEGIN,
   IR_CMD_EPOCH_END,
   IR_CMD_BARRIER,
   IR_CMD_COPY,
   IR_CMD_FILL,
   IR_CMD_RESOLVE,
   IR_CMD_BLIT,
   IR_CMD_QUERY,
   IR_CMD_TIMESTAMP,
   IR_CMD_WAIT_VALUE,
};

/** Stages/accesses describe execution dependencies, not frontend enum values.
 * A barrier closes the current tile epoch. The executor must complete preceding
 * writes before issuing dependent work on the ordered HIP stream. Queue/external
 * synchronization belongs to the frontend; this is not a host completion wait.
 */
enum ir_pipeline_stage {
   IR_STAGE_FETCH_BIT = 1 << 0,
   IR_STAGE_VERTEX_BIT = 1 << 1,
   IR_STAGE_FRAGMENT_BIT = 1 << 2,
   IR_STAGE_ATTACHMENT_BIT = 1 << 3,
   IR_STAGE_COMPUTE_BIT = 1 << 4,
   IR_STAGE_TRANSFER_BIT = 1 << 5,
   IR_STAGE_INDIRECT_BIT = 1 << 6,
   IR_STAGE_HOST_BIT = 1 << 7,
   IR_STAGE_ALL_BITS = 0xff,
};

enum ir_access {
   IR_ACCESS_READ_BIT = 1 << 0,
   IR_ACCESS_WRITE_BIT = 1 << 1,
};

struct ir_barrier {
   uint32_t src_stages, dst_stages;
   uint32_t src_access, dst_access;
   ir_address address;
   uint64_t size;
};

/** A descriptor table can reside in the recording arena or in external device
 * memory. Exactly one of arena_offset/device_address is nonzero. host_address
 * is an optional coherent CPU alias, borrowed until submit has consumed it.
 * immutable_at_submit reserves permission for future specialization on submit
 * contents, never on the table address. Runtime-format sampling is always
 * preserved; no specialization is added. Without that guarantee shaders use runtime
 * descriptor loads. GPU-written/update-after-bind tables cannot be specialized.
 * Set bases and byte offsets are deliberately independent of API binding models.
 */
struct ir_descriptor_table {
   ir_offset arena_offset;
   uint32_t size;
   ir_address device_address;
   const void *host_address;
   bool immutable_at_submit;
};

struct ir_attachment {
   struct ir_image_view view;
   enum ir_load_op load_op;
   enum ir_store_op store_op;
   uint32_t clear_value[4];
   /** Packed storage masks for independent aspects; zero means all bytes. */
   uint32_t clear_mask[4];
};

/** Offsets select immutable attachment/state blocks in the recording arena.
 * Depth and stencil have independent load/store ops, even in packed storage.
 * Ending an epoch makes its stores visible to subsequent ordered commands.
 */
struct ir_rendering {
   ir_offset color_attachments;
   uint32_t color_count;
   ir_offset depth_attachment, stencil_attachment;
   uint32_t x, y, width, height, layers;
   uint32_t view_mask;
};

enum ir_draw_type {
   IR_DRAW_DIRECT,
   IR_DRAW_INDIRECT,
   IR_DRAW_INDIRECT_COUNT,
};

/** Indirect arguments and count stay in device memory. Count is clamped to
 * max_draw_count. Indexedness determines the argument layout (4 or 5 uint32_t
 * words), not a frontend token. Each draw carries its own state, shader and
 * descriptor blocks; indirect execution must not mutate the recorded stream.
 * GL's bounded continuation executor is retained. Fully device-resident count
 * execution is not implemented; reserving these fields does not advertise it.
 */
struct ir_draw_arguments {
   enum ir_draw_type type;
   bool indexed;
   uint32_t count, instance_count, first, first_instance;
   int32_t base_vertex;
   ir_address argument_address, count_address;
   uint64_t argument_size;
   uint32_t stride, max_draw_count;
   /* Zero preserves ordinary indirect arguments. Otherwise address is a
    * 32-bit byte counter, decoded on device instead of an argument array. */
   uint32_t byte_count_stride, byte_count_offset;
};

struct ir_resource_use {
   uint64_t address, size, offset, identity[2];
};

/** Index address/type/robust byte bound live in ir_vertex_state; indexedness
 * selects direct/indirect argument interpretation. sample_locations live in
 * ir_raster_state: an interned device table indexed by sample_count - 1 +
 * sample, or zero selecting the GL preset. Other frontends can supply their
 * own ordering without expanding every draw/epoch state block.
 */
struct ir_cmd_draw {
   struct ir_program *program;
   /* API arguments plus the lowered work bounds below. Indirect work bounds
    * are derived by host continuation. */
   struct ir_draw_arguments arguments;
   union {
      struct { ir_offset constants; uint32_t constant_bytes; };
      /* Vulkan statistics reuse the unused draw-constant ABI words. */
      ir_address statistics;
   };
   struct ir_raster_state state;
   ir_address depth;
   unsigned vertex_state, indices, edge_masks, indirect, stream_output, viewports;
   unsigned ubos[IR_NUM_STAGES], resources[IR_NUM_STAGES];
   /* Submit visibility for the per-stage table records. resources[] is the
    * lowered table binding currently consumed by HIP; visibility metadata is
    * kept separately so it adds no device descriptor loads.
    */
   struct ir_descriptor_table descriptor_tables[IR_NUM_STAGES];
   /** Arena sample table resolved into derived immutable epoch state. */
   ir_offset sample_locations;
   unsigned instances, input_vertices, input_primitives;
   bool restart;
   /** Require the exact shader module, without the table-based fallback. */
   bool exact;
   /** Secondary draws inherit attachment views/render area at composition. */
   bool inherit_rendering;
   /** One-based physical color attachment per output location; zero is unused. */
   uint8_t color_attachment_map[IR_MAX_RENDER_TARGETS];
   bool remap_color_attachments;
   /** Opt-in device argument expansion; GL continuation stays separate. */
   bool device_indirect;
   uint32_t draw_id_offset;
   unsigned tess_input;
   /** Flip domain winding relative to the shader's declared orientation. */
   bool tess_flip_winding;
   float tess_outer[4], tess_inner[2];
   unsigned read_start, read_end;
   struct ir_resource_use color_resources[IR_MAX_RENDER_TARGETS], depth_resource;
};

struct ir_dispatch_arguments {
   uint32_t block[3], grid[3], base[3];
   ir_address indirect_address;
};

struct ir_cmd_dispatch {
   struct ir_shader *shader;
   struct ir_dispatch_arguments arguments;
   ir_offset constants;
   uint32_t constant_bytes;
   unsigned block[3], grid[3];
   unsigned ubos, resources;
   struct ir_descriptor_table descriptor_table;
   /* Native exact compute: prepared shader kernel, no graphics frame/status
    * executor. ubos/resources are compact immutable ABI blocks in the arena.
    */
   bool native;
};

enum ir_image_aspect {
   IR_ASPECT_COLOR_BIT = 1 << 0,
   IR_ASPECT_DEPTH_BIT = 1 << 1,
   IR_ASPECT_STENCIL_BIT = 1 << 2,
};

/** In-epoch clears select attachment + aspects, rectangle and relative layers.
 * Outside an epoch the explicit view selects storage (GL clear_texture).
 * Clear values/masks are packed IR-format bits, not frontend unions.
 */
struct ir_cmd_clear {
   bool attachment;
   uint32_t attachment_index, aspects;
   struct ir_image_view view;
   uint32_t offset[3], extent[3];
   uint32_t value[4], mask[4];
};

struct ir_fill {
   ir_address dst;
   uint64_t size;
   uint32_t value;
};

enum ir_query_type {
   IR_QUERY_OCCLUSION_PRECISE,
   IR_QUERY_OCCLUSION_BOOLEAN,
   IR_QUERY_PIPELINE_STATISTICS,
   IR_QUERY_TRANSFORM_FEEDBACK_PRIMITIVES,
   IR_QUERY_TIMESTAMP,
};

enum ir_query_result_flags {
   IR_QUERY_RESULT_64_BIT = 1 << 0,
   IR_QUERY_RESULT_PARTIAL_BIT = 1 << 1,
   IR_QUERY_RESULT_WITH_AVAILABILITY_BIT = 1 << 2,
   IR_QUERY_RESULT_WAIT_BIT = 1 << 3,
};

enum ir_query_op {
   IR_QUERY_RESET,
   IR_QUERY_BEGIN,
   IR_QUERY_END,
   IR_QUERY_COPY_RESULTS,
   IR_QUERY_ADD_DISPATCH,
};

/** Result/counter storage belongs to the frontend; no query-object references.
 * Availability is a separate 64-bit word; timestamps use the HIP clock domain.
 */
struct ir_query_command {
   enum ir_query_op op;
   enum ir_query_type type;
   uint32_t statistics_mask, result_flags;
   ir_address counter, result, availability;
   uint32_t count, stride;
   /* Zero defaults: 16-byte source records, value at 0, availability at 8.
    * second_offset == 0 means a single result value. */
   uint32_t source_stride, value_offset, second_offset, availability_offset;
   /* Zero selects the one/two-value layout. */
   uint32_t value_count, dispatch_grid[3];
   bool wait;
};

enum ir_value_compare {
   IR_VALUE_EQUAL,
   IR_VALUE_NOT_EQUAL,
   IR_VALUE_GREATER_EQUAL,
};

struct ir_cmd_value {
   ir_address address;
   uint64_t value;
   uint32_t bits; /* 32 or 64 */
   uint32_t stages;
   enum ir_value_compare compare;
};

struct ir_cmd_conditional {
   ir_address predicate;
   bool inverted;
};

struct ir_cmd_transform_feedback {
   ir_offset buffers; /* address + size buffer descriptor array */
   ir_offset counters; /* device counter address array */
   uint32_t first, count;
};

struct ir_cmd {
   enum ir_command_type type;
   union {
      struct ir_cmd_draw d;
      struct ir_cmd_dispatch cs;
      struct {
         struct ir_hip_clear_batch batch;
         unsigned offset;
         struct ir_cmd_clear region;
      } clear;
      struct ir_rendering rendering;
      struct ir_barrier barrier;
      struct ir_copy copy;
      struct ir_fill fill;
      struct ir_cmd_resolve resolve;
      struct ir_cmd_blit blit;
      struct ir_query_command query;
      struct ir_cmd_value value;
      struct ir_cmd_conditional conditional;
      struct ir_cmd_transform_feedback transform_feedback;
   };
};

/** Frontend-neutral API: device creation/destruction, ir_command_stream_*
 * recording/resource/profile operations (except finish_clears below), and
 * ir_submission_* queue operations. Native frontends use this set directly;
 * they do not depend on the GL recorder ring conveniences below.
 *
 * Public recording surface. Append reserves a command in place (no per-draw
 * copy); callers finish its state before another append and transfer one owned
 * core program/shader reference to each draw/dispatch. append(DRAW) leaves
 * raster state uninitialized for the producer to fill, avoiding duplicate
 * initialization. record() instead retains
 * its own reference. Allocations/maps are
 * invalidated by subsequent arena growth. Offsets remain valid. Seal forbids
 * modification; reset requires completion of all using submissions.
 */
struct ir_exec_device *ir_exec_device_create(struct ir_hip *hip);
/* Enable raw block-compressed sampled codecs before compiling any shaders. */
void ir_exec_device_enable_bc(struct ir_exec_device *device);
/* Background jobs may emit shaders and synchronously request modules. They
 * must not run on the emission or module queues they wait on. */
struct util_queue;
struct util_queue *ir_exec_device_background_queue(struct ir_exec_device *device);
void ir_exec_device_destroy(struct ir_exec_device *device);
struct ir_command_stream *ir_command_stream_create(void);
void ir_command_stream_destroy(struct ir_command_stream *stream);
uint32_t ir_format_from_pipe(enum pipe_format format);
bool ir_command_stream_begin(struct ir_command_stream *stream);
ir_offset ir_command_stream_alloc(struct ir_command_stream *stream,
                                 const void *data, size_t bytes);
void *ir_command_stream_map(struct ir_command_stream *stream, ir_offset offset);
void ir_command_stream_relocate(struct ir_command_stream *stream, ir_offset offset, ir_offset target);
struct ir_cmd *ir_command_stream_append(struct ir_command_stream *stream, enum ir_command_type type);
bool ir_command_stream_record(struct ir_command_stream *stream, const struct ir_cmd *command);
void ir_command_stream_mark_statistics(struct ir_command_stream *stream);
bool ir_command_stream_has_statistics(const struct ir_command_stream *stream);
uint32_t ir_command_stream_count(struct ir_command_stream *stream);
void ir_command_stream_inherit_statistics(struct ir_command_stream *stream, uint32_t first,
                                          ir_address counter, uint32_t view_mask);
bool ir_command_stream_seal(struct ir_command_stream *stream);
/** Record the frontend's proof of a sealed stream's device writes: `count`
 * half-open byte ranges [ranges[2i], ranges[2i+1]). Any device byte outside
 * them is not written while the stream executes. Reset/re-record forgets it.
 */
void ir_command_stream_set_writes(struct ir_command_stream *stream,
                                  const uint64_t *ranges, unsigned count);
/** Copy a sealed recording into an unsealed destination, adjusting arena
 * offsets/relocations and retaining shader references. Source remains immutable
 * and independently reusable; external descriptor/resource addresses are not
 * copied or specialized. Recording is single-writer; sealed sources may be
 * read concurrently. On failure, destination is unchanged.
 */
bool ir_command_stream_execute(struct ir_command_stream *dst,
                               const struct ir_command_stream *src);
/** Compose a secondary recording and apply the inherited attachment/render-area
 * view only to draws marked inherit_rendering. Neither source nor shader,
 * blend, depth/stencil test or viewport transform state is modified. */
bool ir_command_stream_execute_rendering(struct ir_command_stream *dst,
                                         const struct ir_command_stream *src,
                                         const struct ir_rendering *rendering);
void ir_command_stream_reset(struct ir_command_stream *stream);
void ir_command_stream_reference(struct ir_command_stream *stream, const struct ir_resource_use *use);
uint32_t ir_command_stream_resource_count(const struct ir_command_stream *stream);
void ir_command_stream_clear(struct ir_command_stream *stream, const struct ir_hip_clear_cmd *clear);
/** GL adapter convenience for its incremental clear/draw recorder. Neutral
 * clients rely on append/seal to finish pending clears automatically.
 */
void ir_command_stream_finish_clears(struct ir_command_stream *stream);
ir_offset ir_command_stream_resources(struct ir_command_stream *stream, unsigned stage,
                                     struct ir_shader_resources *resources,
                                     const struct ir_generic_shader *generic);
bool ir_command_stream_pending(const struct ir_command_stream *stream);
struct ir_submission *ir_submission_create(struct ir_exec_device *device);
void ir_submission_destroy(struct ir_submission *submission);
/** Limit this submission's independently owned frame ring. Configure before
 * first submit; exhaustion flushes deferred frames and waits on slot reuse. */
void ir_submission_set_frame_limit(struct ir_submission *submission, unsigned limit);
/** Consumable one-shot recordings move into the submission, avoiding an extra
 * arena copy. Reusable sealed recordings remain immutable and must outlive all
 * submissions using them (including wait/reset/destruction). Wait events order
 * queue work; signal is a borrowed completion event held by the submission.
 */
bool ir_submission_submit(struct ir_submission *submission,
                          struct ir_command_stream *const *streams, uint32_t count,
                          bool consume, struct ir_hip_event *const *waits,
                          uint32_t wait_count, struct ir_hip_event **signal);
bool ir_submission_out_of_memory(struct ir_submission *submission);
bool ir_submission_wait(struct ir_submission *submission, uint64_t timeout_ns);
/** Optional lock scope for ir_submission_submit_unlocking. The caller holds the
 * owner submission mutex; lock->unlock/lock release and reacquire exactly that
 * mutex. The submission releases it only while waiting for the completion of a
 * frame slot it is about to recycle (any number of times, so submits with more
 * streams than the slot ring work), never around other work, and re-reads slot
 * state after reacquiring. Submits remain serialized per queue by the caller.
 */
struct ir_submit_lock {
   void (*unlock)(void *data);
   void (*lock)(void *data);
   void *data;
};
bool ir_submission_submit_unlocking(struct ir_submission *submission,
                                    struct ir_command_stream *const *streams, uint32_t count,
                                    bool consume, struct ir_hip_event *const *waits,
                                    uint32_t wait_count, struct ir_hip_event **signal,
                                    const struct ir_submit_lock *lock);
/** Batching: defer prepares the streams of one submit (no waits or signals)
 * without launching them; flush launches all deferred work and records one
 * completion event. Normal submits, wait and destroy flush first. Callers hold
 * the submission mutex and must only defer submits proven memory-disjoint
 * from every deferred one.
 */
bool ir_submission_defer(struct ir_submission *submission,
                         struct ir_command_stream *const *streams, uint32_t count,
                         const struct ir_submit_lock *lock);
bool ir_submission_flush(struct ir_submission *submission);
bool ir_submission_deferred(const struct ir_submission *submission);
struct ir_hip_event *ir_submission_event(struct ir_submission *submission);
/** Release completed submission-owned state and borrowed recordings without a
 * host wait. Call under the owner's submission mutex before resetting/freeing
 * a recording whose uses have completed. Incomplete uses stay borrowed.
 */
void ir_submission_reap(struct ir_submission *submission);
/** GL adapter conveniences: ir_exec_context_* (including recording_slot and
 * active-query tracking) and ir_exec_device_check_completed implement the
 * Gallium recorder ring/lifetime policy. They are not the native frontend API.
 * Vulkan must use the neutral stream/submission set above; missing capabilities
 * are added there rather than bypassed through a GL context or private executor.
 *
 * GL recorder rings use the same public submit path, collecting already
 * recorded independent streams without a batch window. Frontends retain their
 * resource references per returned slot until recycle. Queue operations and
 * recorder create/destroy/recycle are externally serialized by the HIP owner
 * submission mutex (ir_hip_submission_mutex); recording is single-writer.
 * Registration is queue-local; no frontend pointer is inspected by the executor.
 */
struct ir_exec_context;
struct ir_exec_context *ir_exec_context_create(struct ir_exec_device *device, bool robust);
void ir_exec_context_destroy(struct ir_exec_context *context);
struct ir_command_stream *ir_exec_context_recording(struct ir_exec_context *context, unsigned *slot);
unsigned ir_exec_context_recording_slot(const struct ir_exec_context *context);
bool ir_exec_context_inflight(struct ir_exec_context *context, unsigned slot);
void ir_exec_context_recycle(struct ir_exec_context *context, unsigned slot);
void ir_exec_context_queries(struct ir_exec_context *context, unsigned occlusion, unsigned primitives);
void ir_exec_context_submit(struct ir_exec_context *context, bool batch, struct ir_hip_event **event);
void ir_exec_device_check_completed(struct ir_exec_device *device);

/** Recording/lifetime contract
 *
 * Frontends record API-neutral commands and copy immutable state into an arena.
 * Relocations are (arena byte offset, target byte offset), never pointers into
 * a growable CPU allocation. Device resources are addresses plus descriptors;
 * the core never references/refcounts pipe_resource, VkImage or other frontend
 * objects. Frontends retain resources and shader objects through completion.
 *
 * A sealed stream is reusable and immutable. Graphics submissions own derived
 * upload/scratch/status state. Native exact-compute/transfer streams may
 * cache an immutable device-resident arena, shared by ordered submissions on
 * their owning HIP stream; reset frees it only after all uses complete. Neither
 * path patches CPU recording bytes or device descriptor contents at replay. Pool reset is legal only after every using submission
 * completes. Secondary streams may be flattened by copying arena blocks and
 * adjusting offsets; no Gallium callback replay is required.
 *
 * The GL draw/compute/clear executor and explicit epoch-breaking barriers are
 * implemented. Remaining command classes are reserved and must
 * be rejected explicitly until
 * implemented. Support is not implied by an opcode's presence in this contract.
 * The execution representation is private, not a serialized or stable ABI.
 */

#ifdef __cplusplus
}
#endif
#endif
