/* SPDX-License-Identifier: MIT */
#include "ivk_cmd_buffer.h"
#include "ivk_entrypoints.h"
#include "ivk_memory.h"
#include "vk_render_pass.h"

static VkResult
ivk_cmd_buffer_create(struct vk_command_pool *pool, VkCommandBufferLevel level,
                       struct vk_command_buffer **out)
{
   struct ivk_cmd_buffer *cmd = vk_zalloc(&pool->alloc, sizeof(*cmd), 8,
                                         VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!cmd)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   VkResult result = vk_command_buffer_init(pool, &cmd->vk, &ivk_cmd_buffer_ops, level);
   if (result != VK_SUCCESS) {
      vk_free(&pool->alloc, cmd);
      return result;
   }
   vk_dynamic_graphics_state_init(&cmd->vk.dynamic_graphics_state);
   cmd->vk.dynamic_graphics_state.vi = &cmd->vertex_input;
   cmd->vk.dynamic_graphics_state.ms.sample_locations = &cmd->sample_locations;
   cmd->stream = ir_command_stream_create();
   if (!cmd->stream) {
      vk_command_buffer_finish(&cmd->vk);
      vk_free(&pool->alloc, cmd);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   *out = &cmd->vk;
   return VK_SUCCESS;
}

bool
ivk_cmd_buffer_ensure_xfb_counters(struct ivk_cmd_buffer *cmd)
{
   if (cmd->xfb_counter_device)
      return true;
   struct ivk_device *device = container_of(cmd->vk.base.device, struct ivk_device, vk);
   /* One graphics queue orders all submissions using these device counters. */
   cmd->xfb_counter_device = ir_hip_alloc(device->hip, 64);
   if (!cmd->xfb_counter_device) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }
   cmd->xfb_counters = (uintptr_t)cmd->xfb_counter_device;
   return true;
}

static void
ivk_cmd_buffer_reap(struct vk_command_buffer *vk_cmd)
{
   struct ivk_device *device = container_of(vk_cmd->base.device, struct ivk_device, vk);
   for (unsigned i = 0; i < ARRAY_SIZE(device->queues); i++) {
      struct ivk_queue *queue = &device->queues[i];
      if (!device->has_queue[i])
         continue;
      /* A threaded submit retains the recording until driver_submit returns.
       * Do not reset its bytes while an accepted CPU submit still refers to
       * this command buffer. Wait only for those submits, not queue idle. */
      mtx_lock(&queue->vk.submit.mutex);
      for (;;) {
         bool pending = false;
         list_for_each_entry(struct vk_queue_submit, submit, &queue->vk.submit.submits, link) {
            for (unsigned c = 0; c < submit->command_buffer_count; c++)
               pending |= submit->command_buffers[c] == vk_cmd;
         }
         if (!pending || vk_device_is_lost(&device->vk))
            break;
         cnd_wait(&queue->vk.submit.pop, &queue->vk.submit.mutex);
      }
      mtx_unlock(&queue->vk.submit.mutex);
      simple_mtx_lock(ir_hip_submission_mutex(queue->hip));
      ir_submission_reap(queue->submission);
      simple_mtx_unlock(ir_hip_submission_mutex(queue->hip));
      for (unsigned l = 1; l < queue->lanes; l++) {
         simple_mtx_lock(ir_hip_submission_mutex(queue->lane_hip[l]));
         ir_submission_reap(queue->lane_submission[l]);
         simple_mtx_unlock(ir_hip_submission_mutex(queue->lane_hip[l]));
      }
   }
}

static void
ivk_cmd_buffer_free_push(struct ivk_cmd_buffer *cmd)
{
   struct vk_device *device = cmd->vk.base.device;
   for (unsigned state = 0; state < ARRAY_SIZE(cmd->descriptors); state++) {
      for (unsigned i = 0; i < IVK_MAX_SETS; i++) {
         struct ivk_descriptor_set *push = &cmd->descriptors[state].push[i];
         if (push->layout) {
            vk_descriptor_set_layout_unref(device, &push->layout->vk);
            vk_object_base_finish(&push->base);
         }
         vk_free(&cmd->vk.pool->alloc, push->host);
      }
   }
}

static void
ivk_cmd_buffer_reset(struct vk_command_buffer *vk_cmd, VkCommandBufferResetFlags flags)
{
   struct ivk_cmd_buffer *cmd = container_of(vk_cmd, struct ivk_cmd_buffer, vk);
   ivk_cmd_buffer_reap(vk_cmd);
   ir_command_stream_reset(cmd->stream);
   ivk_hazard_unref(cmd->summary);
   cmd->summary = NULL;
   ivk_hazard_builder_reset(&cmd->hazard);
   util_dynarray_clear(&cmd->hazard_sets);
   ivk_cmd_buffer_free_push(cmd);
   memset(cmd->shaders, 0, sizeof(cmd->shaders));
   cmd->rt_pipeline = NULL;
   memset(cmd->descriptors, 0, sizeof(cmd->descriptors));
   cmd->compute_root = cmd->compute_ubos = cmd->compute_resources = 0;
   memset(cmd->vertex_buffers, 0, sizeof(cmd->vertex_buffers));
   cmd->index_address = cmd->index_size = 0;
   cmd->occlusion_counter = cmd->statistics_counter = 0;
   cmd->inherited_statistics = 0;
   for (struct ivk_query_slab *slab = cmd->query_slabs; slab; slab = slab->next)
      slab->used = 0;
   cmd->xfb_active = false;
   memset(cmd->xfb_buffers, 0, sizeof(cmd->xfb_buffers));
   memset(cmd->xfb_written, 0, sizeof(cmd->xfb_written));
   memset(cmd->xfb_needed, 0, sizeof(cmd->xfb_needed));
   memset(cmd->generated_queries, 0, sizeof(cmd->generated_queries));
   cmd->standard_samples = 0;
   cmd->rendering_active = false;
   vk_dynamic_graphics_state_clear(&cmd->vk.dynamic_graphics_state);
   vk_command_buffer_reset(vk_cmd);
}

static void
ivk_cmd_buffer_destroy(struct vk_command_buffer *vk_cmd)
{
   struct ivk_cmd_buffer *cmd = container_of(vk_cmd, struct ivk_cmd_buffer, vk);
   struct vk_command_pool *pool = vk_cmd->pool;
   ivk_cmd_buffer_reap(vk_cmd);
   struct ivk_device *device = container_of(cmd->vk.base.device, struct ivk_device, vk);
   while (cmd->query_slabs) {
      struct ivk_query_slab *slab = cmd->query_slabs;
      cmd->query_slabs = slab->next;
      ir_hip_free(device->hip, slab->device);
      vk_free(&pool->alloc, slab);
   }
   ir_hip_free(device->hip, cmd->xfb_counter_device);
   ir_command_stream_destroy(cmd->stream);
   ivk_hazard_unref(cmd->summary);
   ivk_hazard_builder_finish(&cmd->hazard);
   util_dynarray_fini(&cmd->hazard_sets);
   ivk_cmd_buffer_free_push(cmd);
   vk_command_buffer_finish(vk_cmd);
   vk_free(&pool->alloc, cmd);
}

/* Labels are CPU diagnostics only; don't copy strings into native recordings. */
VKAPI_ATTR void VKAPI_CALL
ivk_CmdBeginDebugUtilsLabelEXT(VkCommandBuffer commandBuffer,
                               const VkDebugUtilsLabelEXT *pLabelInfo)
{
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdEndDebugUtilsLabelEXT(VkCommandBuffer commandBuffer)
{
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdInsertDebugUtilsLabelEXT(VkCommandBuffer commandBuffer,
                                const VkDebugUtilsLabelEXT *pLabelInfo)
{
}

static void
ivk_hazard_add_texture(struct ivk_hazard_builder *b, const struct ir_texture *t)
{
   for (unsigned l = 0; l <= t->last_level && l < IR_MAX_TEXTURE_LEVELS; l++) {
      const struct ir_texture_level *level = &t->levels[l];
      /* Texel buffers have no layer stride: width elements of `bytes`. */
      uint64_t size = level->layer_stride ?
         level->layer_stride * MAX2(MAX2(t->layers, level->depth), 1) : (uint64_t)level->width * t->bytes;
      ivk_hazard_builder_add(b, false, level->address, size);
   }
}

/* Adds every descriptor a graphics stage may read through `set` as R. */
void
ivk_hazard_scan_set(struct ivk_hazard_builder *b, const struct ivk_descriptor_set *set)
{
   const struct ivk_descriptor_set_layout *layout = set->layout;
   for (unsigned i = 0; i < layout->binding_count && !b->unknown; i++) {
      const struct ivk_descriptor_binding *binding = &layout->bindings[i];
      /* Samplers and host-written inline blocks touch no device memory;
       * dynamic buffers are added from the root at each draw. */
      if (!binding->count || !(binding->stages & VK_SHADER_STAGE_ALL_GRAPHICS) ||
          binding->type == VK_DESCRIPTOR_TYPE_SAMPLER ||
          binding->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK ||
          binding->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
          binding->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
         continue;
      /* UAB contents may change until submit; phase A does not rescan. */
      if (binding->flags & VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT) {
         ivk_hazard_builder_set_unknown(b, "update-after-bind descriptor");
         return;
      }
      uint32_t count = binding->flags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT ?
                       set->variable_count : binding->count;
      for (unsigned j = 0; j < count; j++) {
         const uint8_t *desc = (const uint8_t *)set->host + binding->offset + j * binding->stride;
         switch (binding->type) {
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: {
            struct ir_shader_buffer buffer;
            memcpy(&buffer, desc, sizeof(buffer));
            ivk_hazard_builder_add(b, false, buffer.address, buffer.size);
            break;
         }
         case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
         case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
         case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
            for (unsigned p = 0; p < MAX2(binding->plane_count, 1); p++) {
               struct ir_texture texture;
               memcpy(&texture, desc + p * ivk_descriptor_stride(binding->type), sizeof(texture));
               ivk_hazard_add_texture(b, &texture);
            }
            break;
         default: /* acceleration structures, mutable descriptors */
            ivk_hazard_builder_set_unknown(b, "acceleration structure/mutable descriptor");
            return;
         }
      }
   }
}

const struct vk_command_buffer_ops ivk_cmd_buffer_ops = {
   .create = ivk_cmd_buffer_create,
   .reset = ivk_cmd_buffer_reset,
   .destroy = ivk_cmd_buffer_destroy,
};

VKAPI_ATTR VkResult VKAPI_CALL
ivk_BeginCommandBuffer(VkCommandBuffer commandBuffer, const VkCommandBufferBeginInfo *pInfo)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   vk_command_buffer_begin(&cmd->vk, pInfo);
   cmd->simultaneous_use = pInfo->flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   memset(cmd->inherited_formats, 0, sizeof(cmd->inherited_formats));
   cmd->inherited_statistics = cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY &&
      pInfo->pInheritanceInfo ? pInfo->pInheritanceInfo->pipelineStatistics : 0;
   const VkCommandBufferInheritanceRenderingInfo *inheritance =
      vk_get_command_buffer_inheritance_rendering_info(cmd->vk.level, pInfo);
   if (inheritance) {
      cmd->rendering.view_mask = inheritance->viewMask;
      cmd->rendering.layers = inheritance->viewMask ? util_last_bit(inheritance->viewMask) : 1;
      vk_cmd_set_cb_attachment_count(&cmd->vk, inheritance->colorAttachmentCount);
      const VkRenderingAttachmentLocationInfo *locations =
         vk_find_struct_const(inheritance->pNext, RENDERING_ATTACHMENT_LOCATION_INFO);
      VkRenderingAttachmentLocationInfo identity = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO,
         .colorAttachmentCount = inheritance->colorAttachmentCount,
      };
      vk_cmd_set_rendering_attachment_locations(&cmd->vk, locations ? locations : &identity);
      if (inheritance->colorAttachmentCount)
         memcpy(cmd->inherited_formats, inheritance->pColorAttachmentFormats,
                inheritance->colorAttachmentCount * sizeof(VkFormat));
      cmd->inherited_formats[IR_MAX_RENDER_TARGETS] = inheritance->depthAttachmentFormat;
      cmd->inherited_formats[IR_MAX_RENDER_TARGETS + 1] = inheritance->stencilAttachmentFormat;
   }
   if (!ir_command_stream_begin(cmd->stream))
      return vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   if (!ir_command_stream_seal(cmd->stream))
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   /* Non-UAB sets cannot change while bound without invalidating the command
    * buffer, so their contents at seal are the contents at execution. */
   util_dynarray_foreach(&cmd->hazard_sets, struct ivk_descriptor_set *, set)
      ivk_hazard_scan_set(&cmd->hazard, *set);
   if (!vk_command_buffer_has_error(&cmd->vk))
      cmd->summary = ivk_hazard_builder_seal(&cmd->hazard);
   if (cmd->summary) {
      STATIC_ASSERT(sizeof(struct ivk_range) == 2 * sizeof(uint64_t));
      ir_command_stream_set_writes(cmd->stream, (const uint64_t *)cmd->summary->w, cmd->summary->n_w);
   }
   return vk_command_buffer_end(&cmd->vk);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdExecuteCommands(VkCommandBuffer commandBuffer, uint32_t commandBufferCount,
                       const VkCommandBuffer *pCommandBuffers)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   for (unsigned i = 0; i < commandBufferCount; i++) {
      VK_FROM_HANDLE(ivk_cmd_buffer, secondary, pCommandBuffers[i]);
      bool statistics = ir_command_stream_has_statistics(secondary->stream);
      uint32_t first = statistics ? ir_command_stream_count(cmd->stream) : 0;
      bool success = cmd->rendering_active ?
         ir_command_stream_execute_rendering(cmd->stream, secondary->stream, &cmd->rendering) :
         ir_command_stream_execute(cmd->stream, secondary->stream);
      if (!success) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
      ivk_hazard_builder_merge(&cmd->hazard, secondary->summary);
      if (statistics) ir_command_stream_inherit_statistics(cmd->stream, first, cmd->statistics_counter,
                                            cmd->rendering.view_mask);
   }
   /* Vulkan command state is undefined after executing secondaries. */
   memset(cmd->shaders, 0, sizeof(cmd->shaders));
   cmd->rt_pipeline = NULL;
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdDrawIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer,
                    VkDeviceSize offset, uint32_t drawCount, uint32_t stride)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   ivk_record_indirect(cmd, buffer, offset, VK_NULL_HANDLE, 0, drawCount, stride, false);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdDrawIndexedIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer,
                           VkDeviceSize offset, uint32_t drawCount, uint32_t stride)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   ivk_record_indirect(cmd, buffer, offset, VK_NULL_HANDLE, 0, drawCount, stride, true);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdDrawIndirectCount(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
                         VkBuffer countBuffer, VkDeviceSize countBufferOffset,
                         uint32_t maxDrawCount, uint32_t stride)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   ivk_record_indirect(cmd, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride, false);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdDrawIndexedIndirectCount(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
                                VkBuffer countBuffer, VkDeviceSize countBufferOffset,
                                uint32_t maxDrawCount, uint32_t stride)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   ivk_record_indirect(cmd, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride, true);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdPipelineBarrier2(VkCommandBuffer commandBuffer, const VkDependencyInfo *pInfo)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   struct ir_cmd barrier = {.type = IR_CMD_BARRIER,
                            .barrier = {.src_stages = IR_STAGE_ALL_BITS,
                                        .dst_stages = IR_STAGE_ALL_BITS,
                                        .src_access = IR_ACCESS_READ_BIT | IR_ACCESS_WRITE_BIT,
                                        .dst_access = IR_ACCESS_READ_BIT | IR_ACCESS_WRITE_BIT}};
   /* One ordered stream, coherent host storage and linear images: no cache
    * flush/layout transition is needed. The core barrier closes tile epochs.
    */
   ivk_cmd_record(cmd, &barrier);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdCopyBuffer2(VkCommandBuffer commandBuffer, const VkCopyBufferInfo2 *pInfo)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_buffer, src, pInfo->srcBuffer);
   VK_FROM_HANDLE(ivk_buffer, dst, pInfo->dstBuffer);
   for (unsigned i = 0; i < pInfo->regionCount; i++) {
      const VkBufferCopy2 *region = &pInfo->pRegions[i];
      struct ir_cmd copy = {.type = IR_CMD_COPY,
                            .copy = {.src = src->vk.device_address + region->srcOffset,
                                     .dst = dst->vk.device_address + region->dstOffset,
                                     .size = region->size}};
      if (!ivk_cmd_record(cmd, &copy))
         return;
   }
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdFillBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                  VkDeviceSize dstOffset, VkDeviceSize size, uint32_t data)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_buffer, dst, dstBuffer);
   struct ir_cmd fill = {.type = IR_CMD_FILL,
                         .fill = {.dst = dst->vk.device_address + dstOffset,
                                  .size = vk_buffer_range(&dst->vk, dstOffset, size) & ~3ull,
                                  .value = data}};
   ivk_cmd_record(cmd, &fill);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdUpdateBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                    VkDeviceSize dstOffset, VkDeviceSize dataSize, const void *pData)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_buffer, dst, dstBuffer);
   ir_offset offset = ir_command_stream_alloc(cmd->stream, pData, dataSize);
   struct ir_cmd copy = {.type = IR_CMD_COPY,
                         .copy = {.src_offset = offset,
                                  .dst = dst->vk.device_address + dstOffset, .size = dataSize}};
   ivk_cmd_record(cmd, &copy);
}
