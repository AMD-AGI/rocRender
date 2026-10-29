/* SPDX-License-Identifier: MIT */
#include "ivk_memory.h"
#include "ivk_entrypoints.h"
#include "util/u_math.h"
#include "vk_util.h"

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
   const VkExternalMemoryBufferCreateInfo *external =
      vk_find_struct_const(pInfo->pNext, EXTERNAL_MEMORY_BUFFER_CREATE_INFO);
   buffer->external_handle_types = external ? external->handleTypes : 0;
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
   const VkExternalMemoryBufferCreateInfo *external =
      vk_find_struct_const(pInfo->pCreateInfo->pNext, EXTERNAL_MEMORY_BUFFER_CREATE_INFO);
   pRequirements->memoryRequirements = (VkMemoryRequirements){
      .size = align64(pInfo->pCreateInfo->size, 64),
      .alignment = 64,
      .memoryTypeBits = external && external->handleTypes ? 1 : 3,
   };
   vk_foreach_struct(ext, pRequirements->pNext) {
      if (ext->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
         VkMemoryDedicatedRequirements *dedicated = (void *)ext;
         dedicated->prefersDedicatedAllocation = false;
         dedicated->requiresDedicatedAllocation = false;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
ivk_GetBufferMemoryRequirements2(VkDevice device, const VkBufferMemoryRequirementsInfo2 *pInfo,
                                VkMemoryRequirements2 *pRequirements)
{
   VK_FROM_HANDLE(ivk_buffer, buffer, pInfo->buffer);
   VkExternalMemoryBufferCreateInfo external = {
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
      .handleTypes = buffer->external_handle_types,
   };
   VkBufferCreateInfo create = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = &external,
      .size = buffer->vk.size,
   };
   VkDeviceBufferMemoryRequirements info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS, .pCreateInfo = &create,
   };
   ivk_GetDeviceBufferMemoryRequirements(device, &info, pRequirements);
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_BindBufferMemory2(VkDevice device, uint32_t bindInfoCount,
                      const VkBindBufferMemoryInfo *pBindInfos)
{
   for (unsigned i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(ivk_buffer, buffer, pBindInfos[i].buffer);
      VK_FROM_HANDLE(ivk_device_memory, memory, pBindInfos[i].memory);
      buffer->vk.device_address = memory->address + pBindInfos[i].memoryOffset;
      const VkBindMemoryStatus *status = vk_find_struct_const(pBindInfos[i].pNext, BIND_MEMORY_STATUS);
      if (status)
         *status->pResult = VK_SUCCESS;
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
   if (pInfo->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT &&
       !(pInfo->flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT)) {
      pProperties->externalMemoryProperties.externalMemoryFeatures =
         VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT | VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT;
      pProperties->externalMemoryProperties.exportFromImportedHandleTypes = pInfo->handleType;
   }
}
