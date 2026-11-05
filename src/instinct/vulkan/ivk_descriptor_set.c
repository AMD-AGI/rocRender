/* SPDX-License-Identifier: MIT */
#include "ivk_descriptor_set.h"
#include "ivk_entrypoints.h"
#include "ivk_memory.h"
#include "ivk_image.h"
#include "ivk_buffer_view.h"
#include "ivk_sampler.h"
#include "vk_pipeline_layout.h"
#include "vk_descriptor_update_template.h"
#include "util/u_math.h"

static void
ivk_descriptor_set_free(struct ivk_device *device, struct ivk_descriptor_set *set)
{
   if (set->size)
      util_vma_heap_free(&set->pool->heap, set->address, set->size);
   set->pool->set_count--;
   list_del(&set->link);
   vk_descriptor_set_layout_unref(&device->vk, &set->layout->vk);
   vk_object_free(&device->vk, NULL, set);
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_CreateDescriptorPool(VkDevice _device, const VkDescriptorPoolCreateInfo *pInfo,
                         const VkAllocationCallbacks *pAllocator, VkDescriptorPool *pPool)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   uint64_t size = (uint64_t)pInfo->maxSets * 16;
   for (unsigned i = 0; i < pInfo->poolSizeCount; i++) {
      uint32_t stride = ivk_descriptor_stride(pInfo->pPoolSizes[i].type);
      if (!stride)
         return vk_error(&device->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      size += (uint64_t)pInfo->pPoolSizes[i].descriptorCount * MAX2(stride, 16);
   }
   if (size > UINT32_MAX)
      return vk_error(&device->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   struct ivk_descriptor_pool *pool = vk_object_zalloc(&device->vk, pAllocator,
                                                       sizeof(*pool), VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   if (!pool)
      return vk_error(&device->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   void *address = NULL;
   pool->host = ir_hip_alloc_coherent(device->hip, MAX2(size, 16), &address);
   if (!pool->host) {
      vk_object_free(&device->vk, pAllocator, pool);
      return vk_error(&device->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }
   pool->address = (uintptr_t)address;
   pool->max_sets = pInfo->maxSets;
   list_inithead(&pool->sets);
   util_vma_heap_init(&pool->heap, pool->address, MAX2(size, 16));
   *pPool = ivk_descriptor_pool_to_handle(pool);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_ResetDescriptorPool(VkDevice _device, VkDescriptorPool descriptorPool,
                        VkDescriptorPoolResetFlags flags)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   VK_FROM_HANDLE(ivk_descriptor_pool, pool, descriptorPool);
   list_for_each_entry_safe(struct ivk_descriptor_set, set, &pool->sets, link)
      ivk_descriptor_set_free(device, set);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ivk_DestroyDescriptorPool(VkDevice _device, VkDescriptorPool descriptorPool,
                          const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   VK_FROM_HANDLE(ivk_descriptor_pool, pool, descriptorPool);
   if (!pool)
      return;
   ivk_ResetDescriptorPool(_device, descriptorPool, 0);
   util_vma_heap_finish(&pool->heap);
   ir_hip_free_pinned_complete(device->hip, pool->host);
   vk_object_free(&device->vk, pAllocator, pool);
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_AllocateDescriptorSets(VkDevice _device, const VkDescriptorSetAllocateInfo *pInfo,
                           VkDescriptorSet *pSets)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   VK_FROM_HANDLE(ivk_descriptor_pool, pool, pInfo->descriptorPool);
   memset(pSets, 0, pInfo->descriptorSetCount * sizeof(*pSets));
   VkResult result = VK_ERROR_OUT_OF_POOL_MEMORY;
   unsigned allocated = 0;
   const VkDescriptorSetVariableDescriptorCountAllocateInfo *variable =
      vk_find_struct_const(pInfo->pNext, DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO);
   for (; allocated < pInfo->descriptorSetCount; allocated++) {
      VK_FROM_HANDLE(ivk_descriptor_set_layout, layout, pInfo->pSetLayouts[allocated]);
      if (pool->set_count == pool->max_sets)
         goto fail;
      struct ivk_descriptor_set *set = vk_object_zalloc(&device->vk, NULL,
                                                        sizeof(*set), VK_OBJECT_TYPE_DESCRIPTOR_SET);
      if (!set) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto fail;
      }
      set->size = layout->size;
      if (layout->binding_count) {
         const struct ivk_descriptor_binding *last = &layout->bindings[layout->binding_count - 1];
         if (last->flags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) {
            uint32_t count = variable && variable->descriptorSetCount ?
                             variable->pDescriptorCounts[allocated] : 0;
            set->variable_count = count;
            set->size = align(last->offset + count * last->stride, 16);
         }
      }
      set->address = set->size ? util_vma_heap_alloc(&pool->heap, set->size, 16) : pool->address;
      if (!set->address) {
         vk_object_free(&device->vk, NULL, set);
         goto fail;
      }
      set->pool = pool;
      set->layout = layout;
      vk_descriptor_set_layout_ref(&layout->vk);
      set->host = (uint8_t *)pool->host + (set->address - pool->address);
      memset(set->host, 0, set->size);
      for (unsigned b = 0; b < layout->binding_count; b++) {
         const struct ivk_descriptor_binding *binding = &layout->bindings[b];
         if (!binding->immutable_offset)
            continue;
         unsigned sampler_offset = binding->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ?
                                   sizeof(struct ir_texture) : 0;
         uint32_t count = binding->flags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT ?
                          set->variable_count : binding->count;
         for (unsigned j = 0; j < count; j++)
            for (unsigned p = 0; p < binding->plane_count; p++)
               memcpy((uint8_t *)set->host + binding->offset + j * binding->stride + sampler_offset +
                         p * ivk_descriptor_stride(binding->type),
                      (uint8_t *)layout + binding->immutable_offset +
                         (j * binding->plane_count + p) * sizeof(struct ir_sampler),
                      sizeof(struct ir_sampler));
      }
      list_addtail(&set->link, &pool->sets);
      pool->set_count++;
      pSets[allocated] = ivk_descriptor_set_to_handle(set);
   }
   return VK_SUCCESS;
fail:
   for (unsigned i = 0; i < allocated; i++) {
      VK_FROM_HANDLE(ivk_descriptor_set, set, pSets[i]);
      ivk_descriptor_set_free(device, set);
      pSets[i] = VK_NULL_HANDLE;
   }
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_FreeDescriptorSets(VkDevice _device, VkDescriptorPool pool, uint32_t count,
                       const VkDescriptorSet *pSets)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   for (unsigned i = 0; i < count; i++) {
      VK_FROM_HANDLE(ivk_descriptor_set, set, pSets[i]);
      if (set)
         ivk_descriptor_set_free(device, set);
   }
   return VK_SUCCESS;
}

static void *
ivk_descriptor_pointer(struct ivk_descriptor_set *set, uint32_t *binding, uint32_t *element)
{
   while (*binding < set->layout->binding_count &&
          *element >= set->layout->bindings[*binding].count) {
      *element -= set->layout->bindings[*binding].count;
      (*binding)++;
   }
   if (*binding >= set->layout->binding_count)
      return NULL; /* Invalid application writes must not walk past the layout. */
   const struct ivk_descriptor_binding *b = &set->layout->bindings[*binding];
   return (uint8_t *)set->host + b->offset + *element * b->stride;
}

VKAPI_ATTR void VKAPI_CALL
ivk_UpdateDescriptorSets(VkDevice device, uint32_t writeCount,
                         const VkWriteDescriptorSet *pWrites,
                         uint32_t copyCount, const VkCopyDescriptorSet *pCopies)
{
   for (unsigned i = 0; i < writeCount; i++) {
      const VkWriteDescriptorSet *write = &pWrites[i];
      VK_FROM_HANDLE(ivk_descriptor_set, set, write->dstSet);
      uint32_t binding = write->dstBinding, element = write->dstArrayElement;
      if (write->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         const VkWriteDescriptorSetInlineUniformBlock *inline_data =
            vk_find_struct_const(write->pNext, WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK);
         void *dst = ivk_descriptor_pointer(set, &binding, &element);
         if (dst)
            memcpy(dst, inline_data->pData, inline_data->dataSize);
         continue;
      }
      for (unsigned j = 0; j < write->descriptorCount; j++, element++) {
         void *dst = ivk_descriptor_pointer(set, &binding, &element);
         if (!dst)
            break;
         switch (write->descriptorType) {
         case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {
            const VkWriteDescriptorSetAccelerationStructureKHR *as =
               vk_find_struct_const(write->pNext, WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR);
            VK_FROM_HANDLE(vk_acceleration_structure, accel, as->pAccelerationStructures[j]);
            uint64_t address = accel ? vk_acceleration_structure_get_va(accel) : 0;
            memcpy(dst, &address, sizeof(address));
            break;
         }
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
            const VkDescriptorBufferInfo *info = &write->pBufferInfo[j];
            VK_FROM_HANDLE(ivk_buffer, buffer, info->buffer);
            struct ir_shader_buffer desc = {0};
            if (buffer) {
               desc.address = buffer->vk.device_address + info->offset;
               desc.size = MIN2(vk_buffer_range(&buffer->vk, info->offset, info->range), UINT32_MAX);
            }
            memcpy(dst, &desc, sizeof(desc));
            break;
         }
         case VK_DESCRIPTOR_TYPE_SAMPLER:
         case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: {
            if (!set->layout->bindings[binding].immutable_offset) {
               VK_FROM_HANDLE(ivk_sampler, sampler, write->pImageInfo[j].sampler);
               struct ir_sampler descriptor = sampler ? sampler->descriptor : (struct ir_sampler){0};
               unsigned offset = write->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ?
                                 sizeof(struct ir_texture) : 0;
               memcpy((uint8_t *)dst + offset, &descriptor, sizeof(descriptor));
            }
            if (write->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER)
               break;
         }
         /* fall through */
         case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
         case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: {
            VK_FROM_HANDLE(ivk_image_view, view, write->pImageInfo[j].imageView);
            struct ir_texture texture = view ? view->texture : (struct ir_texture){0};
            memcpy(dst, &texture, sizeof(texture));
            if (write->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
               for (unsigned p = 1; p < set->layout->bindings[binding].plane_count; p++) {
                  struct ir_texture chroma = view && p < view->plane_count ? view->chroma[p - 1] : texture;
                  memcpy((uint8_t *)dst + p * ivk_descriptor_stride(write->descriptorType),
                         &chroma, sizeof(chroma));
               }
            break;
         }
         case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: {
            VK_FROM_HANDLE(ivk_buffer_view, view, write->pTexelBufferView[j]);
            struct ir_texture texture = view ? view->texture : (struct ir_texture){0};
            memcpy(dst, &texture, sizeof(texture));
            break;
         }
         default:
            UNREACHABLE("unsupported descriptor type");
         }
      }
   }
   for (unsigned i = 0; i < copyCount; i++) {
      const VkCopyDescriptorSet *copy = &pCopies[i];
      VK_FROM_HANDLE(ivk_descriptor_set, src, copy->srcSet);
      VK_FROM_HANDLE(ivk_descriptor_set, dst, copy->dstSet);
      uint32_t sb = copy->srcBinding, se = copy->srcArrayElement;
      uint32_t db = copy->dstBinding, de = copy->dstArrayElement;
      for (unsigned j = 0; j < copy->descriptorCount; j++, se++, de++) {
         void *s = ivk_descriptor_pointer(src, &sb, &se);
         void *d = ivk_descriptor_pointer(dst, &db, &de);
         if (!s || !d)
            break;
         const struct ivk_descriptor_binding *binding = &dst->layout->bindings[db];
         /* Mutable descriptors share the same payload prefix but may be larger
          * than a concrete destination binding. Do not copy its padding into
          * adjacent ordinary descriptors. */
         unsigned bytes = MIN2(src->layout->bindings[sb].stride, binding->stride);
         if (binding->immutable_offset) {
            bytes = binding->type == VK_DESCRIPTOR_TYPE_SAMPLER ? 0 : sizeof(struct ir_texture);
            for (unsigned p = 0; p < binding->plane_count; p++)
               memcpy((uint8_t *)d + p * ivk_descriptor_stride(binding->type),
                      (uint8_t *)s + p * ivk_descriptor_stride(binding->type), bytes);
         } else {
            memcpy(d, s, bytes);
         }
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
ivk_UpdateDescriptorSetWithTemplate(VkDevice device, VkDescriptorSet descriptorSet,
                                    VkDescriptorUpdateTemplate descriptorUpdateTemplate,
                                    const void *pData)
{
   VK_FROM_HANDLE(vk_descriptor_update_template, template, descriptorUpdateTemplate);
   for (unsigned i = 0; i < template->entry_count; i++) {
      const struct vk_descriptor_template_entry *entry = &template->entries[i];
      if (entry->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         VkWriteDescriptorSetInlineUniformBlock inline_data = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK,
            .dataSize = entry->array_count, .pData = (const uint8_t *)pData + entry->offset,
         };
         VkWriteDescriptorSet write = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .pNext = &inline_data,
            .dstSet = descriptorSet, .dstBinding = entry->binding,
            .dstArrayElement = entry->array_element, .descriptorCount = entry->array_count,
            .descriptorType = entry->type,
         };
         ivk_UpdateDescriptorSets(device, 1, &write, 0, NULL);
         continue;
      }
      for (unsigned j = 0; j < entry->array_count; j++) {
         const void *data = (const uint8_t *)pData + entry->offset + j * entry->stride;
         VkWriteDescriptorSet write = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = descriptorSet, .dstBinding = entry->binding,
            .dstArrayElement = entry->array_element + j,
            .descriptorCount = 1, .descriptorType = entry->type,
         };
         if (entry->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
             entry->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
             entry->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
             entry->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
            write.pBufferInfo = data;
         else if (entry->type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
                  entry->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER)
            write.pTexelBufferView = data;
         else
            write.pImageInfo = data;
         VkWriteDescriptorSetAccelerationStructureKHR as = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
            .accelerationStructureCount = 1, .pAccelerationStructures = data,
         };
         if (entry->type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR)
            write.pNext = &as;
         ivk_UpdateDescriptorSets(device, 1, &write, 0, NULL);
      }
   }
}
