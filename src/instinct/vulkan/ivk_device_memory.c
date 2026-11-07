/* SPDX-License-Identifier: MIT */
#include "ivk_memory.h"
#include "ivk_entrypoints.h"
#include "util/os_misc.h"
#include "vk_util.h"
#include "ir_debug.h"
#include "util/log.h"
#include <unistd.h>

VKAPI_ATTR VkResult VKAPI_CALL
ivk_AllocateMemory(VkDevice _device, const VkMemoryAllocateInfo *pInfo,
                   const VkAllocationCallbacks *pAllocator, VkDeviceMemory *pMemory)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   struct ivk_physical_device *pdev = container_of(device->vk.physical, struct ivk_physical_device, vk);
   *pMemory = VK_NULL_HANDLE;
   uint64_t available = 0;
   if (pInfo->memoryTypeIndex == 1 && os_get_available_system_memory(&available) &&
       pInfo->allocationSize > available / 2)
      return vk_error(&device->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   if (pInfo->allocationSize > device->vk.physical->properties.maxMemoryAllocationSize)
      return vk_error(&device->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   const VkImportMemoryFdInfoKHR *import = vk_find_struct_const(pInfo->pNext, IMPORT_MEMORY_FD_INFO_KHR);
   /* Imported storage already exists; host allocations do not consume this
    * device-local allowance. Both plain and exported new storage must leave
    * the current runtime scratch reserve intact.
    */
   if (pInfo->memoryTypeIndex == 0 && !(import && import->handleType)) {
      uint64_t total, reserve = ir_hip_memory_reserve(pdev->info.ordinal);
      if (!ir_hip_get_memory_info(pdev->info.ordinal, &available, &total) ||
          pInfo->allocationSize > available - MIN2(available, reserve))
         return vk_error(&device->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }
   struct ivk_device_memory *memory = vk_device_memory_create(&device->vk, pInfo,
                                                             pAllocator, sizeof(*memory));
   if (!memory)
      return vk_error(&device->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   if (import && import->handleType) {
      if (import->handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT || pInfo->memoryTypeIndex != 0)
         goto invalid_import;
      memory->external = ir_hip_memory_import(device->hip, import->fd);
      size_t size = 0;
      if (memory->external)
         memory->address = (uintptr_t)ir_hip_memory_address(memory->external, &size);
      if (!memory->address || size < pInfo->allocationSize) {
         if (memory->external)
            ir_hip_memory_destroy(memory->external);
         goto invalid_import;
      }
      close(import->fd);
   } else if (memory->vk.export_handle_types) {
      if (memory->vk.export_handle_types != VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT || pInfo->memoryTypeIndex != 0)
         goto invalid_import;
      memory->external = ir_hip_memory_create(device->hip, pInfo->allocationSize);
      size_t size;
      if (memory->external)
         memory->address = (uintptr_t)ir_hip_memory_address(memory->external, &size);
   } else if (pInfo->memoryTypeIndex == 1) {
      void *address = NULL;
      memory->host = ir_hip_alloc_coherent(device->hip, pInfo->allocationSize, &address);
      memory->address = (uintptr_t)address;
   } else {
      memory->address = (uintptr_t)ir_hip_alloc(device->hip, pInfo->allocationSize);
   }
   if (!memory->address) {
      if (memory->external)
         ir_hip_memory_destroy(memory->external);
      vk_device_memory_destroy(&device->vk, pAllocator, &memory->vk);
      if (ir_hip_device_reset(device->hip)) {
         ivk_device_report_lost(device, "ivk_AllocateMemory", "HIP memory allocation failed");
         return vk_error(&device->vk, VK_ERROR_DEVICE_LOST);
      }
      return vk_error(&device->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }
   *pMemory = ivk_device_memory_to_handle(memory);
   return VK_SUCCESS;

invalid_import:
   vk_device_memory_destroy(&device->vk, pAllocator, &memory->vk);
   return vk_error(&device->vk, VK_ERROR_INVALID_EXTERNAL_HANDLE);
}

VKAPI_ATTR void VKAPI_CALL
ivk_FreeMemory(VkDevice _device, VkDeviceMemory _memory,
               const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   VK_FROM_HANDLE(ivk_device_memory, memory, _memory);
   if (!memory)
      return;
   /* Allocations belong to device->hip, but graphics work can use them on
    * another stream. Flush the threaded queues and cover both lanes before
    * unmapping or putting storage into the owner's reuse cache. On device loss
    * retain the allocation rather than recycling possibly live storage. */
   if (device->queues[0].lane_submission) {
      atomic_fetch_add_explicit(&device->lanes_memory_drains, 1, memory_order_relaxed);
      if (ir_debug(IR_DEBUG_HAZARDS))
         mesa_logi("lanes: memory drain begin");
      if (device->vk.dispatch_table.DeviceWaitIdle(_device) != VK_SUCCESS)
         return;
   }
   if (memory->external)
      ir_hip_memory_destroy(memory->external);
   else if (memory->host)
      ir_hip_free_pinned_complete(device->hip, memory->host);
   else
      ir_hip_free(device->hip, (void *)(uintptr_t)memory->address);
   vk_device_memory_destroy(&device->vk, pAllocator, &memory->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_GetMemoryFdKHR(VkDevice device, const VkMemoryGetFdInfoKHR *pInfo, int *pFd)
{
   VK_FROM_HANDLE(ivk_device_memory, memory, pInfo->memory);
   *pFd = -1;
   if (!memory->external || pInfo->handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT)
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;
   *pFd = ir_hip_memory_export(memory->external);
   return *pFd >= 0 ? VK_SUCCESS : VK_ERROR_INVALID_EXTERNAL_HANDLE;
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_GetMemoryFdPropertiesKHR(VkDevice device, VkExternalMemoryHandleTypeFlagBits handleType,
                             int fd, VkMemoryFdPropertiesKHR *pProperties)
{
   /* OPAQUE_FD must not be queried with this entrypoint. */
   return VK_ERROR_INVALID_EXTERNAL_HANDLE;
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_MapMemory2KHR(VkDevice _device, const VkMemoryMapInfoKHR *pInfo, void **ppData)
{
   VK_FROM_HANDLE(ivk_device_memory, memory, pInfo->memory);
   if (!memory->host || memory->mapped)
      return vk_error(&memory->vk.base, VK_ERROR_MEMORY_MAP_FAILED);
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
