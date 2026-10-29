/* SPDX-License-Identifier: MIT */
#include "ivk_descriptor_set.h"
#include "ivk_entrypoints.h"
#include "vk_common_entrypoints.h"
#include "util/u_math.h"

uint32_t
ivk_descriptor_stride(VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
      return sizeof(struct ir_shader_buffer);
   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
      return 1;
   case VK_DESCRIPTOR_TYPE_SAMPLER:
      return align(sizeof(struct ir_sampler), 16);
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      return align(sizeof(struct ir_texture) + sizeof(struct ir_sampler), 16);
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
      return sizeof(struct ir_texture);
   default:
      return 0;
   }
}

static void
ivk_descriptor_set_layout_destroy(struct vk_device *device,
                                  struct vk_descriptor_set_layout *layout)
{
   vk_object_free(device, NULL, layout);
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_CreateDescriptorSetLayout(VkDevice _device, const VkDescriptorSetLayoutCreateInfo *pInfo,
                              const VkAllocationCallbacks *pAllocator, VkDescriptorSetLayout *pLayout)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   uint32_t count = 0;
   for (unsigned i = 0; i < pInfo->bindingCount; i++) {
      if (pInfo->pBindings[i].binding == UINT32_MAX)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      count = MAX2(count, pInfo->pBindings[i].binding + 1);
   }
   size_t bytes = sizeof(struct ivk_descriptor_set_layout) +
                  (size_t)count * sizeof(struct ivk_descriptor_binding);
   struct ivk_descriptor_set_layout *layout = vk_descriptor_set_layout_zalloc(&device->vk,
                                                                             bytes, pInfo);
   if (!layout)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   layout->vk.destroy = ivk_descriptor_set_layout_destroy;
   layout->binding_count = count;
   for (unsigned i = 0; i < pInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &pInfo->pBindings[i];
      layout->bindings[b->binding] = (struct ivk_descriptor_binding){
         .type = b->descriptorType, .count = b->descriptorCount,
         .stride = ivk_descriptor_stride(b->descriptorType),
      };
      /* Immutable sampler support is enabled with sampler/image descriptors. */
      if (!layout->bindings[b->binding].stride ||
          (b->pImmutableSamplers && (b->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER ||
                                    b->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER))) {
         vk_descriptor_set_layout_unref(&device->vk, &layout->vk);
         return VK_ERROR_FEATURE_NOT_PRESENT;
      }
   }
   uint64_t size = 0;
   for (unsigned i = 0; i < count; i++) {
      struct ivk_descriptor_binding *b = &layout->bindings[i];
      size = align64(size, 16);
      b->offset = size;
      size += (uint64_t)b->count * b->stride;
      if (size > UINT32_MAX - 15) {
         vk_descriptor_set_layout_unref(&device->vk, &layout->vk);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
      if (b->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
          b->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {
         if (b->count > IVK_MAX_DYNAMIC_BUFFERS - layout->vk.dynamic_descriptor_count) {
            vk_descriptor_set_layout_unref(&device->vk, &layout->vk);
            return VK_ERROR_FEATURE_NOT_PRESENT;
         }
         b->dynamic_index = layout->vk.dynamic_descriptor_count;
         layout->vk.dynamic_descriptor_count += b->count;
      }
   }
   layout->size = align64(size, 16);
   struct mesa_blake3 hash;
   _mesa_blake3_init(&hash);
   _mesa_blake3_update(&hash, &layout->vk.flags, sizeof(layout->vk.flags));
   _mesa_blake3_update(&hash, layout->bindings, count * sizeof(layout->bindings[0]));
   _mesa_blake3_final(&hash, layout->vk.blake3);
   *pLayout = ivk_descriptor_set_layout_to_handle(layout);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ivk_GetDescriptorSetLayoutSupport(VkDevice device, const VkDescriptorSetLayoutCreateInfo *pInfo,
                                   VkDescriptorSetLayoutSupport *pSupport)
{
   uint64_t size = 0, dynamic = 0;
   for (unsigned i = 0; i < pInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &pInfo->pBindings[i];
      uint32_t stride = ivk_descriptor_stride(b->descriptorType);
      if (!stride ||
          (b->pImmutableSamplers && (b->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER ||
                                    b->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER))) {
         pSupport->supported = false;
         return;
      }
      size += (uint64_t)b->descriptorCount * stride + 15;
      if (b->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
          b->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
         dynamic += b->descriptorCount;
   }
   pSupport->supported = size <= UINT32_MAX && dynamic <= IVK_MAX_DYNAMIC_BUFFERS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_CreatePipelineLayout(VkDevice device, const VkPipelineLayoutCreateInfo *pInfo,
                          const VkAllocationCallbacks *pAllocator, VkPipelineLayout *pLayout)
{
   if (pInfo->setLayoutCount > IVK_MAX_SETS)
      return VK_ERROR_FEATURE_NOT_PRESENT;
   uint32_t dynamic = 0;
   for (unsigned i = 0; i < pInfo->setLayoutCount; i++) {
      VK_FROM_HANDLE(vk_descriptor_set_layout, layout, pInfo->pSetLayouts[i]);
      if (layout) {
         if (layout->dynamic_descriptor_count > IVK_MAX_DYNAMIC_BUFFERS - dynamic)
            return VK_ERROR_FEATURE_NOT_PRESENT;
         dynamic += layout->dynamic_descriptor_count;
      }
   }
   return vk_common_CreatePipelineLayout(device, pInfo, pAllocator, pLayout);
}
