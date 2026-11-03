/* SPDX-License-Identifier: MIT */
#include "ivk_cmd_buffer.h"
#include "ivk_entrypoints.h"
#include "ivk_image.h"
#include "ivk_memory.h"
#include "vk_format.h"
#include "util/format/u_format.h"

static void
ivk_copy_region(struct ivk_cmd_buffer *cmd, ir_address dst, ir_address src, uint64_t size)
{
   struct ir_cmd copy = {.type = IR_CMD_COPY, .copy = {.dst = dst, .src = src, .size = size}};
   if (!ir_command_stream_record(cmd->stream, &copy))
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
}

static void
ivk_copy_buffer_image(struct ivk_cmd_buffer *cmd, const struct ivk_image *image,
                       ir_address buffer, const VkBufferImageCopy2 *region, bool to_image)
{
   struct vk_image_buffer_layout layout = vk_image_buffer_copy_layout(&image->vk, region);
   const VkImageSubresourceLayers *s = &region->imageSubresource;
   unsigned plane = ivk_image_aspect_plane(image, s->aspectMask);
   const struct ivk_image_level *l = ivk_image_plane_level_const(image, plane, s->mipLevel);
   ir_address image_base = ivk_image_plane_address(image, plane, s->mipLevel,
                                                   s->baseArrayLayer, &region->imageOffset);
   const struct util_format_description *desc =
      vk_format_description(vk_format_get_plane_format(image->vk.format, plane));
   unsigned width = DIV_ROUND_UP(region->imageExtent.width, desc->block.width);
   unsigned height = DIV_ROUND_UP(region->imageExtent.height, desc->block.height);
   unsigned depth = MAX2(region->imageExtent.depth, vk_image_subresource_layer_count(&image->vk, s));
   for (unsigned z = 0; z < depth; z++) {
      for (unsigned y = 0; y < height; y++) {
         ir_address a = image_base + z * l->layer_stride + y * l->row_stride;
         ir_address b = buffer + region->bufferOffset + z * layout.image_stride_B + y * layout.row_stride_B;
         unsigned packed_bytes = vk_format_get_blocksize(image->vk.format);
         bool stencil = s->aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT;
         bool packed = stencil ? packed_bytes > 1 :
            s->aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT && vk_format_has_stencil(image->vk.format);
         if (packed) {
            unsigned offset = stencil ? (image->vk.format == VK_FORMAT_D24_UNORM_S8_UINT ? 3 : 4) : 0;
            unsigned bytes = stencil ? 1 : image->vk.format == VK_FORMAT_D24_UNORM_S8_UINT ? 3 : 4;
            a += offset;
            struct ir_cmd copy = {.type = IR_CMD_COPY, .copy = {
               .src = to_image ? b : a, .dst = to_image ? a : b,
               .size = region->imageExtent.width, .element_bytes = bytes,
               .src_stride = to_image ? layout.element_size_B : packed_bytes,
               .dst_stride = to_image ? packed_bytes : layout.element_size_B,
               .byte_mask = BITFIELD_MASK(bytes),
            }};
            if (!ir_command_stream_record(cmd->stream, &copy))
               vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         } else {
            ivk_copy_region(cmd, to_image ? a : b, to_image ? b : a,
                             (uint64_t)width * layout.element_size_B);
         }
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdCopyBufferToImage2(VkCommandBuffer commandBuffer, const VkCopyBufferToImageInfo2 *pInfo)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_image, image, pInfo->dstImage);
   VK_FROM_HANDLE(ivk_buffer, buffer, pInfo->srcBuffer);
   for (unsigned i = 0; i < pInfo->regionCount; i++)
      ivk_copy_buffer_image(cmd, image, buffer->vk.device_address, &pInfo->pRegions[i], true);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdCopyImageToBuffer2(VkCommandBuffer commandBuffer, const VkCopyImageToBufferInfo2 *pInfo)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_image, image, pInfo->srcImage);
   VK_FROM_HANDLE(ivk_buffer, buffer, pInfo->dstBuffer);
   for (unsigned i = 0; i < pInfo->regionCount; i++)
      ivk_copy_buffer_image(cmd, image, buffer->vk.device_address, &pInfo->pRegions[i], false);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdCopyImage2(VkCommandBuffer commandBuffer, const VkCopyImageInfo2 *pInfo)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_image, src, pInfo->srcImage);
   VK_FROM_HANDLE(ivk_image, dst, pInfo->dstImage);
   for (unsigned i = 0; i < pInfo->regionCount; i++) {
      const VkImageCopy2 *r = &pInfo->pRegions[i];
      unsigned sp = ivk_image_aspect_plane(src, r->srcSubresource.aspectMask);
      unsigned dp = ivk_image_aspect_plane(dst, r->dstSubresource.aspectMask);
      ir_address s = ivk_image_plane_address(src, sp, r->srcSubresource.mipLevel,
                                             r->srcSubresource.baseArrayLayer, &r->srcOffset);
      ir_address d = ivk_image_plane_address(dst, dp, r->dstSubresource.mipLevel,
                                             r->dstSubresource.baseArrayLayer, &r->dstOffset);
      const struct ivk_image_level *sl = ivk_image_plane_level_const(src, sp, r->srcSubresource.mipLevel);
      const struct ivk_image_level *dl = ivk_image_plane_level_const(dst, dp, r->dstSubresource.mipLevel);
      unsigned depth = MAX2(r->extent.depth, vk_image_subresource_layer_count(&src->vk, &r->srcSubresource));
      const struct util_format_description *src_desc =
         vk_format_description(vk_format_get_plane_format(src->vk.format, sp));
      unsigned width = DIV_ROUND_UP(r->extent.width, src_desc->block.width);
      unsigned height = DIV_ROUND_UP(r->extent.height, src_desc->block.height);
      unsigned src_bytes = src_desc->block.bits / 8;
      unsigned dst_bytes = vk_format_get_blocksize(vk_format_get_plane_format(dst->vk.format, dp));
      VkImageAspectFlags aspects = r->srcSubresource.aspectMask;
      bool stencil = aspects == VK_IMAGE_ASPECT_STENCIL_BIT;
      bool packed = stencil ? src_bytes > 1 || dst_bytes > 1 :
         aspects == VK_IMAGE_ASPECT_DEPTH_BIT &&
         (vk_format_has_stencil(src->vk.format) || vk_format_has_stencil(dst->vk.format));
      if (stencil) {
         s += src->vk.format == VK_FORMAT_D24_UNORM_S8_UINT ? 3 :
              src->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT ? 4 : 0;
         d += dst->vk.format == VK_FORMAT_D24_UNORM_S8_UINT ? 3 :
              dst->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT ? 4 : 0;
      }
      unsigned bytes = stencil ? 1 : src->vk.format == VK_FORMAT_D24_UNORM_S8_UINT ? 3 :
                       packed ? vk_format_get_blocksize(vk_format_get_aspect_format(src->vk.format, aspects)) : src_bytes;
      for (unsigned z = 0; z < depth; z++) {
         for (unsigned y = 0; y < height; y++) {
            ir_address source = s + z * sl->layer_stride + y * sl->row_stride;
            ir_address destination = d + z * dl->layer_stride + y * dl->row_stride;
            if (packed) {
               struct ir_cmd copy = {.type = IR_CMD_COPY, .copy = {
                  .src = source, .dst = destination, .size = (uint64_t)r->extent.width * src->vk.samples,
                  .element_bytes = bytes, .src_stride = src_bytes, .dst_stride = dst_bytes,
                  .byte_mask = BITFIELD_MASK(bytes),
               }};
               if (!ir_command_stream_record(cmd->stream, &copy))
                  vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            } else {
               ivk_copy_region(cmd, destination, source, (uint64_t)width * src_bytes * src->vk.samples);
            }
         }
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdClearColorImage(VkCommandBuffer commandBuffer, VkImage _image, VkImageLayout layout,
                       const VkClearColorValue *pColor, uint32_t rangeCount,
                       const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_image, image, _image);
   uint8_t value[16] = {0};
   util_format_pack_rgba(vk_format_to_pipe_format(image->vk.format), value, pColor->uint32, 1);
   for (unsigned i = 0; i < rangeCount; i++) {
      const VkImageSubresourceRange *r = &pRanges[i];
      unsigned levels = vk_image_subresource_level_count(&image->vk, r);
      unsigned layers = vk_image_subresource_layer_count(&image->vk, r);
      for (unsigned level = r->baseMipLevel; level < r->baseMipLevel + levels; level++) {
         VkExtent3D extent = vk_image_mip_level_extent(&image->vk, level);
         const struct ivk_image_level *l = &image->levels[level];
         struct ir_cmd clear = {.type = IR_CMD_CLEAR};
         clear.clear.region.view = (struct ir_image_view){
            .address = image->address + l->offset + r->baseArrayLayer * l->layer_stride,
            .width = extent.width, .height = extent.height, .layers = MAX2(layers, extent.depth),
            .row_stride = l->row_stride, .layer_stride = l->layer_stride,
            .samples = image->vk.samples, .element_bytes = vk_format_get_blocksize(image->vk.format),
         };
         clear.clear.region.extent[0] = extent.width;
         clear.clear.region.extent[1] = extent.height;
         clear.clear.region.extent[2] = MAX2(layers, extent.depth);
         memcpy(clear.clear.region.value, value, sizeof(value));
         memset(clear.clear.region.mask, 0xff, sizeof(clear.clear.region.mask));
         if (!ir_command_stream_record(cmd->stream, &clear))
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }
}

static struct ir_image_view
ivk_transfer_view(const struct ivk_image *image, unsigned level)
{
   VkExtent3D extent = vk_image_mip_level_extent(&image->vk, level);
   const struct ivk_image_level *l = &image->levels[level];
   return (struct ir_image_view){
      .address = image->address + l->offset, .row_stride = l->row_stride, .layer_stride = l->layer_stride,
      .width = extent.width, .height = extent.height, .layers = MAX2(extent.depth, image->vk.array_layers),
      .samples = image->vk.samples, .format = ivk_format_to_ir(image->vk.format),
      .element_bytes = vk_format_get_blocksize(image->vk.format),
   };
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdBlitImage2(VkCommandBuffer commandBuffer, const VkBlitImageInfo2 *pInfo)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_image, src, pInfo->srcImage);
   VK_FROM_HANDLE(ivk_image, dst, pInfo->dstImage);
   for (unsigned i = 0; i < pInfo->regionCount; i++) {
      const VkImageBlit2 *r = &pInfo->pRegions[i];
      struct ir_cmd blit = {.type = IR_CMD_BLIT, .blit = {
         .src = ivk_transfer_view(src, r->srcSubresource.mipLevel),
         .dst = ivk_transfer_view(dst, r->dstSubresource.mipLevel),
         .src_layer = r->srcSubresource.baseArrayLayer, .dst_layer = r->dstSubresource.baseArrayLayer,
         .layer_count = vk_image_subresource_layer_count(&src->vk, &r->srcSubresource),
         .linear = pInfo->filter == VK_FILTER_LINEAR,
         .src_srgb = vk_format_is_srgb(src->vk.format), .dst_srgb = vk_format_is_srgb(dst->vk.format),
         .src_3d = src->vk.image_type == VK_IMAGE_TYPE_3D, .dst_3d = dst->vk.image_type == VK_IMAGE_TYPE_3D,
      }};
      /* Nearest depth blits use the existing one-channel plain codecs. These
       * preserve D32 bits and round-trip D16, without touching color hot paths.
       * Combined depth/stencil blits remain unadvertised. */
      if (src->vk.format == VK_FORMAT_D16_UNORM || src->vk.format == VK_FORMAT_D32_SFLOAT) {
         blit.blit.src.format = IR_TEXTURE_BUFFER | 0x10u |
            (src->vk.format == VK_FORMAT_D16_UNORM ? 2u : IR_TEXTURE_BUFFER_FLOAT | 4u);
         blit.blit.dst.format = blit.blit.src.format;
      }
      const struct util_format_description *src_format = vk_format_description(src->vk.format);
      const struct util_format_description *dst_format = vk_format_description(dst->vk.format);
      for (unsigned c = 0; c < 4; c++) {
         blit.blit.src_swizzle[c] = src_format->swizzle[c];
         blit.blit.dst_swizzle[c] = c;
         for (unsigned channel = 0; channel < 4; channel++)
            if (dst_format->swizzle[channel] == c)
               blit.blit.dst_swizzle[c] = channel;
      }
      /* Packed and plain BGR codecs already expose logical RGBA channels. */
      if (!(blit.blit.src.format & IR_TEXTURE_BUFFER) ||
          (blit.blit.src.format & IR_TEXTURE_BUFFER_BGR))
         for (unsigned c = 0; c < 4; c++) blit.blit.src_swizzle[c] = c;
      if (!(blit.blit.dst.format & IR_TEXTURE_BUFFER) ||
          (blit.blit.dst.format & IR_TEXTURE_BUFFER_BGR))
         for (unsigned c = 0; c < 4; c++) blit.blit.dst_swizzle[c] = c;
      memcpy(blit.blit.src_offset, r->srcOffsets, sizeof(blit.blit.src_offset));
      memcpy(blit.blit.dst_offset, r->dstOffsets, sizeof(blit.blit.dst_offset));
      if (!ir_command_stream_record(cmd->stream, &blit))
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdClearDepthStencilImage(VkCommandBuffer commandBuffer, VkImage image, VkImageLayout layout,
                              const VkClearDepthStencilValue *pClear, uint32_t rangeCount,
                              const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_image, src, image);
   VkClearValue value = {.depthStencil = *pClear};
   for (unsigned i = 0; i < rangeCount; i++) {
      const VkImageSubresourceRange *range = &pRanges[i];
      unsigned levels = vk_image_subresource_level_count(&src->vk, range);
      unsigned layers = vk_image_subresource_layer_count(&src->vk, range);
      for (unsigned level = range->baseMipLevel; level < range->baseMipLevel + levels; level++) {
         VkExtent3D extent = vk_image_mip_level_extent(&src->vk, level);
         const struct ivk_image_level *layout = &src->levels[level];
         unsigned slices = MAX2(layers, extent.depth);
         struct ir_cmd clear = {.type = IR_CMD_CLEAR};
         clear.clear.region.view = (struct ir_image_view){
            .address = src->address + layout->offset + range->baseArrayLayer * layout->layer_stride,
            .row_stride = layout->row_stride, .layer_stride = layout->layer_stride,
            .width = extent.width, .height = extent.height, .layers = slices,
            .samples = src->vk.samples, .element_bytes = vk_format_get_blocksize(src->vk.format),
         };
         clear.clear.region.extent[0] = extent.width;
         clear.clear.region.extent[1] = extent.height;
         clear.clear.region.extent[2] = slices;
         ivk_pack_clear(src->vk.format, range->aspectMask, &value,
                         clear.clear.region.value, clear.clear.region.mask);
         if (!ir_command_stream_record(cmd->stream, &clear))
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdClearAttachments(VkCommandBuffer commandBuffer, uint32_t attachmentCount,
                        const VkClearAttachment *pAttachments, uint32_t rectCount,
                        const VkClearRect *pRects)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   for (unsigned i = 0; i < attachmentCount; i++) {
      const VkClearAttachment *attachment = &pAttachments[i];
      unsigned index = attachment->aspectMask & VK_IMAGE_ASPECT_COLOR_BIT ? attachment->colorAttachment :
                       attachment->aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT ? IR_MAX_RENDER_TARGETS : IR_MAX_RENDER_TARGETS + 1;
      VK_FROM_HANDLE(ivk_image_view, view,
         cmd->rendering_active ? cmd->attachments[index].imageView : VK_NULL_HANDLE);
      VkFormat format = view ? view->vk.format : cmd->inherited_formats[index];
      if (format == VK_FORMAT_UNDEFINED)
         continue;
      for (unsigned r = 0; r < rectCount; r++) {
         const VkClearRect *rect = &pRects[r];
         struct ir_cmd clear = {.type = IR_CMD_CLEAR};
         if (view) {
            const struct ir_texture_level *level = &view->texture.levels[0];
            clear.clear.region.view = (struct ir_image_view){
               .address = level->address, .row_stride = level->stride,
               .layer_stride = level->layer_stride, .width = level->width, .height = level->height,
               .layers = view->texture.layers, .samples = view->texture.sample_count,
               .element_bytes = view->texture.bytes,
            };
         } else {
            clear.clear.region.attachment = true;
            clear.clear.region.attachment_index = index;
         }
         clear.clear.region.offset[0] = rect->rect.offset.x;
         clear.clear.region.offset[1] = rect->rect.offset.y;
         clear.clear.region.offset[2] = rect->baseArrayLayer;
         clear.clear.region.extent[0] = rect->rect.extent.width;
         clear.clear.region.extent[1] = rect->rect.extent.height;
         clear.clear.region.extent[2] = rect->layerCount;
         ivk_pack_clear(format, attachment->aspectMask, &attachment->clearValue,
                         clear.clear.region.value, clear.clear.region.mask);
         uint32_t views = cmd->rendering.view_mask;
         do {
            if (cmd->rendering.view_mask) {
               clear.clear.region.offset[2] = u_bit_scan(&views);
               clear.clear.region.extent[2] = 1;
            }
            if (!ir_command_stream_record(cmd->stream, &clear))
               vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         } while (views);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdResolveImage2(VkCommandBuffer commandBuffer, const VkResolveImageInfo2 *pInfo)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_image, src, pInfo->srcImage);
   VK_FROM_HANDLE(ivk_image, dst, pInfo->dstImage);
   for (unsigned i = 0; i < pInfo->regionCount; i++) {
      const VkImageResolve2 *r = &pInfo->pRegions[i];
      struct ir_cmd resolve = {.type = IR_CMD_RESOLVE, .resolve = {
         .region = {.src = ivk_transfer_view(src, r->srcSubresource.mipLevel),
                    .dst = ivk_transfer_view(dst, r->dstSubresource.mipLevel),
                    .extent = {r->extent.width, r->extent.height, vk_image_subresource_layer_count(&src->vk, &r->srcSubresource)}},
         .aspects = IR_ASPECT_COLOR_BIT,
         .mode = IR_TEXTURE_IS_INTEGER(ivk_format_to_ir(src->vk.format)) ? IR_RESOLVE_SAMPLE_ZERO : IR_RESOLVE_AVERAGE,
         .srgb = vk_format_is_srgb(src->vk.format),
      }};
      memcpy(resolve.resolve.region.src_offset, &r->srcOffset, sizeof(r->srcOffset));
      memcpy(resolve.resolve.region.dst_offset, &r->dstOffset, sizeof(r->dstOffset));
      resolve.resolve.region.src_offset[2] = r->srcSubresource.baseArrayLayer;
      resolve.resolve.region.dst_offset[2] = r->dstSubresource.baseArrayLayer;
      if (!ir_command_stream_record(cmd->stream, &resolve))
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
}
