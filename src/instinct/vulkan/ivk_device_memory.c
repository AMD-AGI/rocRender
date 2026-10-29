/* SPDX-License-Identifier: MIT */
#include "ivk_memory.h"
#include "ivk_entrypoints.h"
#include "util/os_misc.h"

VKAPI_ATTR VkResult VKAPI_CALL
ivk_AllocateMemory(VkDevice _device, const VkMemoryAllocateInfo *pInfo,
                   const VkAllocationCallbacks *pAllocator, VkDeviceMemory *pMemory)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   *pMemory = VK_NULL_HANDLE;
   uint64_t available = 0;
   if (pInfo->memoryTypeIndex == 1 && os_get_available_system_memory(&available) &&
       pInfo->allocationSize > available / 2)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   if (pInfo->allocationSize > device->vk.physical->properties.maxMemoryAllocationSize)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   struct ivk_device_memory *memory = vk_device_memory_create(&device->vk, pInfo,
                                                             pAllocator, sizeof(*memory));
   if (!memory)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   if (pInfo->memoryTypeIndex == 1) {
      void *address = NULL;
      memory->host = ir_hip_alloc_coherent(device->hip, pInfo->allocationSize, &address);
      memory->address = (uintptr_t)address;
   } else {
      memory->address = (uintptr_t)ir_hip_alloc(device->hip, pInfo->allocationSize);
   }
   if (!memory->address) {
      vk_device_memory_destroy(&device->vk, pAllocator, &memory->vk);
      return ir_hip_device_reset(device->hip) ? VK_ERROR_DEVICE_LOST : VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }
   *pMemory = ivk_device_memory_to_handle(memory);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ivk_FreeMemory(VkDevice _device, VkDeviceMemory _memory,
               const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   VK_FROM_HANDLE(ivk_device_memory, memory, _memory);
   if (!memory)
      return;
   if (memory->host)
      ir_hip_free_pinned_complete(device->hip, memory->host);
   else
      ir_hip_free(device->hip, (void *)(uintptr_t)memory->address);
   vk_device_memory_destroy(&device->vk, pAllocator, &memory->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_MapMemory2KHR(VkDevice _device, const VkMemoryMapInfoKHR *pInfo, void **ppData)
{
   VK_FROM_HANDLE(ivk_device_memory, memory, pInfo->memory);
   if (!memory->host || memory->mapped)
      return VK_ERROR_MEMORY_MAP_FAILED;
   memory->mapped = true;
   *ppData = (uint8_t *)memory->host + pInfo->offset;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_UnmapMemory2KHR(VkDevice _device, const VkMemoryUnmapInfoKHR *pInfo)
{
   VK_FROM_HANDLE(ivk_device_memory, memory, pInfo->memory);
   memory->mapped = false;
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ivk_GetDeviceMemoryCommitment(VkDevice device, VkDeviceMemory memory, VkDeviceSize *pCommitted)
{
   /* No lazily allocated memory types are exposed. */
   *pCommitted = 0;
}

VKAPI_ATTR uint64_t VKAPI_CALL
ivk_GetDeviceMemoryOpaqueCaptureAddress(VkDevice device, const VkDeviceMemoryOpaqueCaptureAddressInfo *pInfo)
{
   /* Capture/replay is not advertised. */
   return 0;
}

VKAPI_ATTR uint64_t VKAPI_CALL
ivk_GetBufferOpaqueCaptureAddress(VkDevice device, const VkBufferDeviceAddressInfo *pInfo)
{
   return 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_FlushMappedMemoryRanges(VkDevice device, uint32_t memoryRangeCount,
                            const VkMappedMemoryRange *pMemoryRanges)
{
   /* Coherent mappings need no cache management. Queue submission provides the
    * host-write ordering; no HIP stream wait belongs in a flush/invalidate.
    */
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_InvalidateMappedMemoryRanges(VkDevice device, uint32_t memoryRangeCount,
                                 const VkMappedMemoryRange *pMemoryRanges)
{
   return VK_SUCCESS;
}
