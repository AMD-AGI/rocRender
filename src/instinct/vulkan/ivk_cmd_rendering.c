/* SPDX-License-Identifier: MIT */
#include "ivk_cmd_buffer.h"
#include "ivk_entrypoints.h"
#include "ivk_image.h"
#include "vk_format.h"
#include "util/format/u_format.h"
#include "util/u_math.h"

static ir_offset
ivk_rendering_attachment(struct ivk_cmd_buffer *cmd,
                         const VkRenderingAttachmentInfo *info)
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
   if (view->vk.aspects & VK_IMAGE_ASPECT_COLOR_BIT) {
      util_format_pack_rgba(vk_format_to_pipe_format(view->vk.view_format),
                            attachment.clear_value, info->clearValue.color.uint32, 1);
   } else {
      uint8_t *value = (void *)attachment.clear_value;
      uint8_t *mask = (void *)attachment.clear_mask;
      if (view->vk.aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
         if (view->vk.view_format == VK_FORMAT_D16_UNORM) {
            uint16_t depth = llrint((double)CLAMP(info->clearValue.depthStencil.depth, 0.0f, 1.0f) * 65535.0);
            memcpy(value, &depth, sizeof(depth));
            memset(mask, 0xff, sizeof(depth));
         } else if (view->vk.view_format == VK_FORMAT_X8_D24_UNORM_PACK32 ||
                    view->vk.view_format == VK_FORMAT_D24_UNORM_S8_UINT) {
            uint32_t depth = llrint((double)CLAMP(info->clearValue.depthStencil.depth, 0.0f, 1.0f) * 16777215.0);
            memcpy(value, &depth, 3);
            memset(mask, 0xff, 3);
         } else {
            memcpy(value, &info->clearValue.depthStencil.depth, sizeof(float));
            memset(mask, 0xff, sizeof(float));
         }
      }
      if (view->vk.aspects & VK_IMAGE_ASPECT_STENCIL_BIT) {
         unsigned offset = view->vk.view_format == VK_FORMAT_D24_UNORM_S8_UINT ? 3 :
                           view->vk.view_format == VK_FORMAT_D32_SFLOAT_S8_UINT ? 4 : 0;
         value[offset] = info->clearValue.depthStencil.stencil;
         mask[offset] = 0xff;
      }
   }
   return ir_command_stream_alloc(cmd->stream, &attachment, sizeof(attachment));
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdBeginRendering(VkCommandBuffer commandBuffer, const VkRenderingInfo *info)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   cmd->rendering = (struct ir_rendering){
      .x = info->renderArea.offset.x, .y = info->renderArea.offset.y,
      .width = info->renderArea.extent.width, .height = info->renderArea.extent.height,
      .layers = info->layerCount, .view_mask = info->viewMask,
      .color_count = info->colorAttachmentCount,
   };
   cmd->rendering_active = true;
   cmd->rendering_flags = info->flags;
   memset(cmd->attachments, 0, sizeof(cmd->attachments));
   struct ir_attachment colors[IR_MAX_RENDER_TARGETS] = {0};
   for (unsigned i = 0; i < info->colorAttachmentCount; i++) {
      cmd->attachments[i] = info->pColorAttachments[i];
      ir_offset offset = ivk_rendering_attachment(cmd, &info->pColorAttachments[i]);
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
   cmd->rendering.depth_attachment = ivk_rendering_attachment(cmd, info->pDepthAttachment);
   cmd->rendering.stencil_attachment = ivk_rendering_attachment(cmd, info->pStencilAttachment);
   vk_cmd_set_cb_attachment_count(&cmd->vk, info->colorAttachmentCount);
   if (!(info->flags & VK_RENDERING_RESUMING_BIT)) {
      struct ir_cmd begin = {.type = IR_CMD_EPOCH_BEGIN, .rendering = cmd->rendering};
      if (!ir_command_stream_record(cmd->stream, &begin))
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdEndRendering(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   struct ir_cmd end = {.type = IR_CMD_EPOCH_END, .rendering = cmd->rendering};
   if (!(cmd->rendering_flags & VK_RENDERING_SUSPENDING_BIT) &&
       !ir_command_stream_record(cmd->stream, &end))
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   cmd->rendering_active = false;
}
