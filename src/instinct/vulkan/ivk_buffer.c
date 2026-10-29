/* SPDX-License-Identifier: MIT */
#include "ivk_memory.h"
#include "ivk_entrypoints.h"
#include "util/u_math.h"

VKAPI_ATTR VkResult VKAPI_CALL
ivk_CreateBuffer(VkDevice _device, const VkBufferCreateInfo *pInfo,
                  const VkAllocationCallbacks *pAllocator, VkBuffer *pBuffer)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   if (pInfo->size > device->vk.physical->properties.maxBufferSize)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   struct ivk_buffer *buffer = vk_buffer_create(&device->vk, pInfo, pAllocator, sizeof(*buffer));
   if (!buffer)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   *pBuffer = ivk_buffer_to_handle(buffer);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ivk_DestroyBuffer(VkDevice _device, VkBuffer _buffer,
                   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   VK_FROM_HANDLE(ivk_buffer, buffer, _buffer);
   if (buffer)
      vk_buffer_destroy(&device->vk, pAllocator, &buffer->vk);
}

VKAPI_ATTR void VKAPI_CALL
ivk_GetDeviceBufferMemoryRequirements(VkDevice device,
                                      const VkDeviceBufferMemoryRequirements *pInfo,
                                      VkMemoryRequirements2 *pRequirements)
{
   pRequirements->memoryRequirements = (VkMemoryRequirements){
      .size = align64(pInfo->pCreateInfo->size, 64),
      .alignment = 64,
      .memoryTypeBits = 3,
   };
   vk_foreach_struct(ext, pRequirements->pNext) {
      if (ext->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
         VkMemoryDedicatedRequirements *dedicated = (void *)ext;
         dedicated->prefersDedicatedAllocation = false;
         dedicated->requiresDedicatedAllocation = false;
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_BindBufferMemory2(VkDevice device, uint32_t bindInfoCount,
                      const VkBindBufferMemoryInfo *pBindInfos)
{
   for (unsigned i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(ivk_buffer, buffer, pBindInfos[i].buffer);
      VK_FROM_HANDLE(ivk_device_memory, memory, pBindInfos[i].memory);
      buffer->vk.device_address = memory->address + pBindInfos[i].memoryOffset;
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkDeviceAddress VKAPI_CALL
ivk_GetBufferDeviceAddress(VkDevice device, const VkBufferDeviceAddressInfo *pInfo)
{
   VK_FROM_HANDLE(ivk_buffer, buffer, pInfo->buffer);
   return buffer->vk.device_address;
}

VKAPI_ATTR void VKAPI_CALL
ivk_GetPhysicalDeviceExternalBufferProperties(VkPhysicalDevice physicalDevice,
                                              const VkPhysicalDeviceExternalBufferInfo *pInfo,
                                              VkExternalBufferProperties *pProperties)
{
   pProperties->externalMemoryProperties = (VkExternalMemoryProperties){
      .compatibleHandleTypes = pInfo->handleType,
   };
}
