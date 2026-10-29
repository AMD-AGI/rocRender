/* SPDX-License-Identifier: MIT */
#include "ivk_cmd_buffer.h"
#include "ivk_entrypoints.h"
#include "ivk_image.h"
#include "vk_format.h"
#include "util/format/u_format.h"
#include "util/u_math.h"

void
ivk_pack_clear(VkFormat format, VkImageAspectFlags aspects,
               const VkClearValue *clear, uint32_t packed_value[4], uint32_t packed_mask[4])
{
   memset(packed_value, 0, 16);
   memset(packed_mask, 0, 16);
   if (aspects & VK_IMAGE_ASPECT_COLOR_BIT) {
      util_format_pack_rgba(vk_format_to_pipe_format(format),
                            packed_value, (*clear).color.uint32, 1);
      memset(packed_mask, 0xff, 16);
   } else {
      uint8_t *value = (void *)packed_value;
      uint8_t *mask = (void *)packed_mask;
      if (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
         if (format == VK_FORMAT_D16_UNORM) {
            uint16_t depth = llrint((double)CLAMP((*clear).depthStencil.depth, 0.0f, 1.0f) * 65535.0);
            memcpy(value, &depth, sizeof(depth));
            memset(mask, 0xff, sizeof(depth));
         } else if (format == VK_FORMAT_X8_D24_UNORM_PACK32 ||
                    format == VK_FORMAT_D24_UNORM_S8_UINT) {
            uint32_t depth = llrint((double)CLAMP((*clear).depthStencil.depth, 0.0f, 1.0f) * 16777215.0);
            memcpy(value, &depth, 3);
            memset(mask, 0xff, 3);
         } else {
            memcpy(value, &(*clear).depthStencil.depth, sizeof(float));
            memset(mask, 0xff, sizeof(float));
         }
      }
      if (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) {
         unsigned offset = format == VK_FORMAT_D24_UNORM_S8_UINT ? 3 :
                           format == VK_FORMAT_D32_SFLOAT_S8_UINT ? 4 : 0;
         value[offset] = (*clear).depthStencil.stencil;
         mask[offset] = 0xff;
      }
   }
}

static ir_offset
ivk_rendering_attachment(struct ivk_cmd_buffer *cmd,
                         const VkRenderingAttachmentInfo *info, VkImageAspectFlags aspects)
{
   if (!info || info->imageView == VK_NULL_HANDLE)
      return 0;
   VK_FROM_HANDLE(ivk_image_view, view, info->imageView);
   const struct ir_texture_level *level = &view->texture.levels[0];
   struct ir_attachment attachment = {
      .view = {
         .address = level->address, .row_stride = level->stride,
         .layer_stride = level->layer_stride,
         .width = level->width, .height = level->height,
         .layers = view->texture.layers, .samples = view->texture.sample_count,
         .format = view->texture.format, .element_bytes = view->texture.bytes,
      },
      .load_op = info->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD ? IR_LOAD_OP_LOAD :
                 info->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR ? IR_LOAD_OP_CLEAR : IR_LOAD_OP_DONT_CARE,
      .store_op = info->storeOp == VK_ATTACHMENT_STORE_OP_STORE ? IR_STORE_OP_STORE : IR_STORE_OP_DONT_CARE,
   };
   ivk_pack_clear(view->vk.format, aspects, &info->clearValue,
                  attachment.clear_value, attachment.clear_mask);
   return ir_command_stream_alloc(cmd->stream, &attachment, sizeof(attachment));
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdBeginRendering(VkCommandBuffer commandBuffer, const VkRenderingInfo *info)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   cmd->rendering = (struct ir_rendering){
      .x = info->renderArea.offset.x, .y = info->renderArea.offset.y,
      .width = info->renderArea.extent.width, .height = info->renderArea.extent.height,
      .layers = info->viewMask ? util_last_bit(info->viewMask) : info->layerCount, .view_mask = info->viewMask,
      .color_count = info->colorAttachmentCount,
   };
   cmd->rendering_active = true;
   cmd->rendering_flags = info->flags;
   memset(cmd->attachments, 0, sizeof(cmd->attachments));
   struct ir_attachment colors[IR_MAX_RENDER_TARGETS] = {0};
   for (unsigned i = 0; i < info->colorAttachmentCount; i++) {
      cmd->attachments[i] = info->pColorAttachments[i];
      ir_offset offset = ivk_rendering_attachment(cmd, &info->pColorAttachments[i], VK_IMAGE_ASPECT_COLOR_BIT);
      if (offset)
         memcpy(&colors[i], ir_command_stream_map(cmd->stream, offset), sizeof(colors[i]));
   }
   if (info->colorAttachmentCount)
      cmd->rendering.color_attachments = ir_command_stream_alloc(cmd->stream, colors,
                                            info->colorAttachmentCount * sizeof(colors[0]));
   if (info->pDepthAttachment)
      cmd->attachments[IR_MAX_RENDER_TARGETS] = *info->pDepthAttachment;
   if (info->pStencilAttachment)
      cmd->attachments[IR_MAX_RENDER_TARGETS + 1] = *info->pStencilAttachment;
   cmd->rendering.depth_attachment = ivk_rendering_attachment(cmd, info->pDepthAttachment, VK_IMAGE_ASPECT_DEPTH_BIT);
   cmd->rendering.stencil_attachment = ivk_rendering_attachment(cmd, info->pStencilAttachment, VK_IMAGE_ASPECT_STENCIL_BIT);
   vk_cmd_set_cb_attachment_count(&cmd->vk, info->colorAttachmentCount);
   const VkRenderingAttachmentLocationInfo *locations =
      vk_find_struct_const(info->pNext, RENDERING_ATTACHMENT_LOCATION_INFO);
   VkRenderingAttachmentLocationInfo identity = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO,
      .colorAttachmentCount = info->colorAttachmentCount,
   };
   vk_cmd_set_rendering_attachment_locations(&cmd->vk, locations ? locations : &identity);
   if (!(info->flags & VK_RENDERING_RESUMING_BIT)) {
      struct ir_cmd begin = {.type = IR_CMD_EPOCH_BEGIN, .rendering = cmd->rendering};
      if (!ir_command_stream_record(cmd->stream, &begin))
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
}

static void
ivk_resolve_attachment(struct ivk_cmd_buffer *cmd, const VkRenderingAttachmentInfo *info,
                        unsigned aspects)
{
   if (!info->imageView || !info->resolveImageView || info->resolveMode == VK_RESOLVE_MODE_NONE)
      return;
   VK_FROM_HANDLE(ivk_image_view, src, info->imageView);
   VK_FROM_HANDLE(ivk_image_view, dst, info->resolveImageView);
   struct ir_cmd resolve = {.type = IR_CMD_RESOLVE, .resolve = {
      .aspects = aspects, .srgb = src->texture.srgb,
      .mode = info->resolveMode == VK_RESOLVE_MODE_AVERAGE_BIT ? IR_RESOLVE_AVERAGE :
              info->resolveMode == VK_RESOLVE_MODE_MIN_BIT ? IR_RESOLVE_MIN :
              info->resolveMode == VK_RESOLVE_MODE_MAX_BIT ? IR_RESOLVE_MAX : IR_RESOLVE_SAMPLE_ZERO,
      .region = {.src_offset = {cmd->rendering.x, cmd->rendering.y, 0},
                 .dst_offset = {cmd->rendering.x, cmd->rendering.y, 0},
                 .extent = {cmd->rendering.width, cmd->rendering.height, cmd->rendering.layers}},
   }};
   const struct ivk_image_view *views[] = {src, dst};
   struct ir_image_view *targets[] = {&resolve.resolve.region.src, &resolve.resolve.region.dst};
   for (unsigned i = 0; i < 2; i++) {
      const struct ir_texture *t = &views[i]->texture;
      *targets[i] = (struct ir_image_view){
         .address = t->levels[0].address, .row_stride = t->levels[0].stride,
         .layer_stride = t->levels[0].layer_stride, .width = t->levels[0].width,
         .height = t->levels[0].height, .layers = t->layers, .samples = t->sample_count,
         .format = t->format, .element_bytes = t->bytes,
      };
      if (aspects == IR_ASPECT_STENCIL_BIT) {
         VkFormat format = views[i]->vk.format;
         targets[i]->format = IR_TEXTURE_STENCIL |
            (format == VK_FORMAT_D24_UNORM_S8_UINT ? 3 :
             format == VK_FORMAT_D32_SFLOAT_S8_UINT ? 4 : 0);
      }
   }
   unsigned mask = cmd->rendering.view_mask;
   do {
      if (cmd->rendering.view_mask) {
         unsigned view = u_bit_scan(&mask);
         resolve.resolve.region.src_offset[2] = resolve.resolve.region.dst_offset[2] = view;
         resolve.resolve.region.extent[2] = 1;
      }
      if (!ir_command_stream_record(cmd->stream, &resolve))
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   } while (mask);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdEndRendering(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   struct ir_cmd end = {.type = IR_CMD_EPOCH_END, .rendering = cmd->rendering};
   if (!(cmd->rendering_flags & VK_RENDERING_SUSPENDING_BIT) &&
       !ir_command_stream_record(cmd->stream, &end))
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   if (!(cmd->rendering_flags & VK_RENDERING_SUSPENDING_BIT)) {
      for (unsigned i = 0; i < cmd->rendering.color_count; i++)
         ivk_resolve_attachment(cmd, &cmd->attachments[i], IR_ASPECT_COLOR_BIT);
      ivk_resolve_attachment(cmd, &cmd->attachments[IR_MAX_RENDER_TARGETS], IR_ASPECT_DEPTH_BIT);
      ivk_resolve_attachment(cmd, &cmd->attachments[IR_MAX_RENDER_TARGETS + 1], IR_ASPECT_STENCIL_BIT);
   }
   cmd->rendering_active = false;
   cmd->rendering.view_mask = 0;
}
