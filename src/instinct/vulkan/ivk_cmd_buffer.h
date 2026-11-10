/* SPDX-License-Identifier: MIT */
#ifndef IVK_CMD_BUFFER_H
#define IVK_CMD_BUFFER_H
#include "ivk_private.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "ivk_descriptor_set.h"
#include "ivk_hazard.h"
#include "util/u_dynarray.h"

struct ivk_query_slab {
   struct ivk_query_slab *next;
   void *device;
   uint64_t size, used;
};

struct ivk_cmd_buffer {
   struct vk_command_buffer vk;
   struct ir_command_stream *stream;
   struct vk_shader *shaders[MESA_SHADER_STAGES];
   struct ivk_rt_pipeline *rt_pipeline;
   /* Recording-only context for the synchronous common BVH encode callback. */
   uint64_t as_split_triangles, as_split_proxies, as_split_total;
   uint32_t as_split_primitives;
   struct {
      struct ivk_descriptor_set *sets[IVK_MAX_SETS];
      struct ivk_descriptor_set push[IVK_MAX_SETS];
      struct ir_descriptor_root root;
   } descriptors[3]; /* graphics, compute, ray tracing bind points */
   struct ir_descriptor_root compute_snapshot;
   ir_offset compute_root, compute_ubos, compute_resources;
   struct ir_compute_resources resource_snapshot;
   struct vk_vertex_input_state vertex_input;
   struct vk_sample_locations_state sample_locations;
   ir_offset standard_samples;
   struct {
      ir_address address;
      uint64_t size;
   } vertex_buffers[IR_VERTEX_MAX_ELEMENTS];
   ir_address occlusion_counter, statistics_counter;
   uint32_t inherited_statistics;
   /* VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT: no per-recording device counters. */
   bool simultaneous_use;
   bool meta_dispatch;
   struct ivk_query_slab *query_slabs;
   /* Persistent device allocation: four XFB offsets, then four PGQ lanes. */
   void *xfb_counter_device;
   ir_address xfb_counters;
   struct { ir_address address; uint64_t size; } xfb_buffers[4];
   bool xfb_active;
   ir_address xfb_written[IR_GS_MAX_STREAMS], xfb_needed[IR_GS_MAX_STREAMS];
   ir_address generated_queries[IR_GS_MAX_STREAMS];
   ir_address index_address;
   uint64_t index_size;
   VkIndexType index_type;
   struct ir_rendering rendering;
   VkRenderingAttachmentInfo attachments[IR_MAX_RENDER_TARGETS + 2];
   VkFormat inherited_formats[IR_MAX_RENDER_TARGETS + 2];
   bool rendering_active;
   VkRenderingFlags rendering_flags;
   /* Memory hazard summary (ivk_hazard.h): ranges recorded so far, graphics
    * descriptor sets used by draws (scanned at seal), and the sealed summary
    * set by EndCommandBuffer (NULL = unknown). */
   struct ivk_hazard_builder hazard;
   struct util_dynarray hazard_sets;
   struct ivk_hazard *summary;
};
VK_DEFINE_HANDLE_CASTS(ivk_cmd_buffer, vk.base, VkCommandBuffer,
                      VK_OBJECT_TYPE_COMMAND_BUFFER)
static inline void
ivk_hazard_add_view(struct ivk_hazard_builder *b, bool write, const struct ir_image_view *v)
{
   uint64_t layer = v->layer_stride ? v->layer_stride : v->row_stride * v->height;
   ivk_hazard_builder_add(b, write, v->address, layer * MAX2(v->layers, 1));
}
static inline bool
ivk_cmd_record(struct ivk_cmd_buffer *cmd, const struct ir_cmd *c)
{
   /* Hazard allowlist. Draws are summarized by ivk_record_draw, attachments
    * at BeginRendering; copy, fill, blit, query, timestamp, wait and dispatch
    * are unknown (fills also implement events, copies query results). */
   switch (c->type) {
   case IR_CMD_DRAW: case IR_CMD_EPOCH_BEGIN: case IR_CMD_EPOCH_END: case IR_CMD_BARRIER:
      break;
   case IR_CMD_CLEAR: /* attachment-relative clears are inside the epoch's W */
      if (!c->clear.region.attachment)
         ivk_hazard_add_view(&cmd->hazard, true, &c->clear.region.view);
      break;
   case IR_CMD_RESOLVE:
      ivk_hazard_add_view(&cmd->hazard, false, &c->resolve.region.src);
      ivk_hazard_add_view(&cmd->hazard, true, &c->resolve.region.dst);
      break;
   default:
      ivk_hazard_builder_set_unknown(&cmd->hazard, "copy/fill/blit/query/timestamp/wait/dispatch");
   }
   if (ir_command_stream_record(cmd->stream, c))
      return true;
   vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   return false;
}
bool ivk_upload_push_sets(struct ivk_cmd_buffer *cmd, unsigned bind, ir_offset offsets[IVK_MAX_SETS]);
ir_offset ivk_upload_root(struct ivk_cmd_buffer *cmd, unsigned bind, const void *data, uint32_t size,
                          const ir_offset push_offsets[IVK_MAX_SETS], ir_offset *ubo_offset);
bool ivk_cmd_buffer_ensure_xfb_counters(struct ivk_cmd_buffer *cmd);
void ivk_write_as_query(struct ivk_cmd_buffer *cmd, VkQueryPool handle, uint32_t index, uint64_t source);
void ivk_dispatch_unaligned(struct ivk_cmd_buffer *cmd, uint32_t x, uint32_t y, uint32_t z);
extern const struct vk_command_buffer_ops ivk_cmd_buffer_ops;
void ivk_record_indirect(struct ivk_cmd_buffer *cmd, VkBuffer buffer, VkDeviceSize offset,
                         VkBuffer count_buffer, VkDeviceSize count_offset,
                         uint32_t count, uint32_t stride, bool indexed);
void ivk_hazard_scan_set(struct ivk_hazard_builder *b, const struct ivk_descriptor_set *set);
void ivk_pack_clear(VkFormat format, VkImageAspectFlags aspects,
                    const VkClearValue *clear, uint32_t value[4], uint32_t mask[4]);
#endif
