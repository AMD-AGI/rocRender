/* SPDX-License-Identifier: MIT */
#include "ivk_buffer_view.h"
#include "ivk_image.h"
#include "ivk_entrypoints.h"
#include "vk_buffer.h"
#include "vk_format.h"

VKAPI_ATTR VkResult VKAPI_CALL
ivk_CreateBufferView(VkDevice _device, const VkBufferViewCreateInfo *pInfo,
                      const VkAllocationCallbacks *pAllocator, VkBufferView *pView)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   uint32_t format = ivk_format_to_ir(pInfo->format);
   if (format == UINT32_MAX)
      return vk_error(&device->vk, VK_ERROR_FORMAT_NOT_SUPPORTED);
   struct ivk_buffer_view *view = vk_buffer_view_create(&device->vk, pInfo, pAllocator, sizeof(*view));
   if (!view)
      return vk_error(&device->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   view->texture = (struct ir_texture){
      .levels[0] = {.address = view->vk.buffer->device_address + view->vk.offset,
                    .width = view->vk.elements, .height = 1, .depth = 1},
      .layers = 1, .dimension = 1, .sample_count = 1,
      .format = format, .bytes = vk_format_get_blocksize(pInfo->format),
      .swizzle = {0, 1, 2, 3},
   };
   const struct util_format_description *desc = vk_format_description(pInfo->format);
   if (format & IR_TEXTURE_BUFFER)
      for (unsigned c = 0; c < 4; c++)
         view->texture.swizzle[c] = (format & IR_TEXTURE_BUFFER_BGR) &&
            desc->swizzle[c] < PIPE_SWIZZLE_0 ? c : desc->swizzle[c];
   /* Packed codecs already return logical RGBA, including BGR565 and
    * RGBA4444. A second legacy layout swizzle would corrupt texel fetches. */
   *pView = ivk_buffer_view_to_handle(view);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ivk_DestroyBufferView(VkDevice _device, VkBufferView _view, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   VK_FROM_HANDLE(ivk_buffer_view, view, _view);
   if (view)
      vk_buffer_view_destroy(&device->vk, pAllocator, &view->vk);
}
