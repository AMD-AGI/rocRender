/* SPDX-License-Identifier: MIT */
#include "ivk_descriptor_set.h"
#include "ivk_entrypoints.h"
#include "ivk_sampler.h"
#include "vk_common_entrypoints.h"
#include "vk_ycbcr_conversion.h"
#include "vk_format.h"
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
   case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
      return sizeof(uint64_t);
   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
      return 1;
   case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
      /* One representation large enough for every mutable descriptor type.
       * Combined samplers, dynamic buffers and inline blocks are not mutable. */
      return sizeof(struct ir_texture);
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

static unsigned
ivk_binding_planes(const VkDescriptorSetLayoutBinding *binding)
{
   unsigned planes = 1;
   if (binding->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
       binding->pImmutableSamplers) {
      for (unsigned i = 0; i < binding->descriptorCount; i++) {
         VK_FROM_HANDLE(ivk_sampler, sampler, binding->pImmutableSamplers[i]);
         if (sampler->vk.ycbcr_conversion)
            planes = MAX2(planes, vk_format_get_plane_count(sampler->vk.ycbcr_conversion->state.format));
      }
   }
   return planes;
}

static uint32_t
ivk_binding_stride(const VkDescriptorSetLayoutBinding *binding)
{
   return ivk_descriptor_stride(binding->descriptorType) * ivk_binding_planes(binding);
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
   uint64_t immutable_bytes = 0;
   const VkDescriptorSetLayoutBindingFlagsCreateInfo *binding_flags =
      vk_find_struct_const(pInfo->pNext, DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO);
   const VkMutableDescriptorTypeCreateInfoEXT *mutable =
      vk_find_struct_const(pInfo->pNext, MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT);
   for (unsigned i = 0; i < pInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &pInfo->pBindings[i];
      if (b->pImmutableSamplers && (b->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER ||
                                    b->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)) {
         unsigned planes = ivk_binding_planes(b);
         immutable_bytes += (uint64_t)b->descriptorCount * planes * sizeof(struct ir_sampler);
         if (planes > 1)
            immutable_bytes += (uint64_t)b->descriptorCount * sizeof(struct vk_ycbcr_conversion_state);
      }
      if (pInfo->pBindings[i].binding == UINT32_MAX)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      count = MAX2(count, pInfo->pBindings[i].binding + 1);
   }
   uint64_t header_bytes = sizeof(struct ivk_descriptor_set_layout) +
                           (uint64_t)count * sizeof(struct ivk_descriptor_binding);
   if (header_bytes + immutable_bytes > UINT32_MAX)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   size_t bytes = header_bytes + immutable_bytes;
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
         .stride = ivk_binding_stride(b), .stages = b->stageFlags,
         .plane_count = ivk_binding_planes(b),
         .flags = binding_flags && binding_flags->bindingCount ? binding_flags->pBindingFlags[i] : 0,
         .immutable_offset = b->pImmutableSamplers &&
                             (b->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER ||
                              b->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      };
      if (b->descriptorType == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
         const VkMutableDescriptorTypeListEXT *types = &mutable->pMutableDescriptorTypeLists[i];
         for (unsigned j = 0; j < types->descriptorTypeCount; j++) {
            VkDescriptorType type = types->pDescriptorTypes[j];
            if (type <= VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
               layout->bindings[b->binding].mutable_types |= 1u << type;
         }
      }
      if (!layout->bindings[b->binding].stride) {
         vk_descriptor_set_layout_unref(&device->vk, &layout->vk);
         return VK_ERROR_FEATURE_NOT_PRESENT;
      }
   }
   uint64_t size = 0;
   for (unsigned i = 0; i < count; i++) {
      struct ivk_descriptor_binding *b = &layout->bindings[i];
      size = align64(size, 16);
      b->offset = size;
      if (b->immutable_offset) {
         b->immutable_offset = header_bytes;
         header_bytes += (uint64_t)b->count * b->plane_count * sizeof(struct ir_sampler);
         if (b->plane_count > 1) {
            b->ycbcr_offset = header_bytes;
            header_bytes += (uint64_t)b->count * sizeof(struct vk_ycbcr_conversion_state);
         }
      }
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
   for (unsigned i = 0; i < pInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &pInfo->pBindings[i];
      uint32_t offset = layout->bindings[b->binding].immutable_offset;
      if (!offset)
         continue;
      for (unsigned j = 0; j < b->descriptorCount; j++) {
         VK_FROM_HANDLE(ivk_sampler, sampler, b->pImmutableSamplers[j]);
         const struct ivk_descriptor_binding *binding = &layout->bindings[b->binding];
         const struct vk_ycbcr_conversion_state *conversion = sampler->vk.ycbcr_conversion ?
            &sampler->vk.ycbcr_conversion->state : NULL;
         for (unsigned p = 0; p < binding->plane_count; p++) {
            struct ir_sampler descriptor = sampler->descriptor;
            if (p && conversion)
               descriptor.min_linear = descriptor.mag_linear = conversion->chroma_filter == VK_FILTER_LINEAR;
            memcpy((uint8_t *)layout + offset + (j * binding->plane_count + p) * sizeof(descriptor),
                   &descriptor, sizeof(descriptor));
         }
         if (conversion && binding->ycbcr_offset)
            memcpy((uint8_t *)layout + binding->ycbcr_offset + j * sizeof(*conversion),
                   conversion, sizeof(*conversion));
      }
   }
   struct mesa_blake3 hash;
   _mesa_blake3_init(&hash);
   _mesa_blake3_update(&hash, &layout->vk.flags, sizeof(layout->vk.flags));
   _mesa_blake3_update(&hash, layout->bindings, bytes - sizeof(*layout));
   _mesa_blake3_final(&hash, layout->vk.blake3);
   *pLayout = ivk_descriptor_set_layout_to_handle(layout);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ivk_GetDescriptorSetLayoutSupport(VkDevice device, const VkDescriptorSetLayoutCreateInfo *pInfo,
                                   VkDescriptorSetLayoutSupport *pSupport)
{
   VK_FROM_HANDLE(ivk_device, dev, device);
   uint64_t size = 0, dynamic = 0;
   for (unsigned i = 0; i < pInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &pInfo->pBindings[i];
      uint32_t stride = ivk_binding_stride(b);
      if (!stride) {
         pSupport->supported = false;
         return;
      }
      size += (uint64_t)b->descriptorCount * stride + 15;
      if (b->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
          b->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
         dynamic += b->descriptorCount;
   }
   pSupport->supported = size <= UINT32_MAX && dynamic <= IVK_MAX_DYNAMIC_BUFFERS;
   VkDescriptorSetVariableDescriptorCountLayoutSupport *variable =
      vk_find_struct(pSupport->pNext, DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT);
   if (variable) {
      variable->maxVariableDescriptorCount = 0;
      const VkDescriptorSetLayoutBindingFlagsCreateInfo *flags =
         vk_find_struct_const(pInfo->pNext, DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO);
      for (unsigned i = 0; flags && i < flags->bindingCount; i++) {
         if (!(flags->pBindingFlags[i] & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT))
            continue;
         const VkDescriptorSetLayoutBinding *b = &pInfo->pBindings[i];
         uint64_t fixed = size - (uint64_t)b->descriptorCount * ivk_descriptor_stride(b->descriptorType);
         uint32_t limit = b->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK ?
            dev->vk.physical->properties.maxInlineUniformBlockSize :
            dev->vk.physical->properties.maxPerSetDescriptors;
         if (fixed < UINT32_MAX)
            variable->maxVariableDescriptorCount = MIN2(limit,
               (UINT32_MAX - fixed) / ivk_descriptor_stride(b->descriptorType));
      }
   }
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
