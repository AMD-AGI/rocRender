/* SPDX-License-Identifier: MIT */
#ifndef IVK_MEMORY_H
#define IVK_MEMORY_H
#include "ivk_private.h"
#include "vk_buffer.h"
#include "vk_device_memory.h"

struct ivk_device_memory {
   struct vk_device_memory vk;
   void *host;
   struct ir_hip_memory *external;
   ir_address address;
   bool mapped;
};
struct ivk_buffer {
   struct vk_buffer vk;
   VkExternalMemoryHandleTypeFlags external_handle_types;
};
VK_DEFINE_NONDISP_HANDLE_CASTS(ivk_device_memory, vk.base, VkDeviceMemory,
                              VK_OBJECT_TYPE_DEVICE_MEMORY)
VK_DEFINE_NONDISP_HANDLE_CASTS(ivk_buffer, vk.base, VkBuffer, VK_OBJECT_TYPE_BUFFER)

static inline void
ivk_clear_dedicated_requirements(VkMemoryRequirements2 *requirements)
{
   vk_foreach_struct(ext, requirements->pNext) {
      if (ext->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
         VkMemoryDedicatedRequirements *dedicated = (void *)ext;
         dedicated->prefersDedicatedAllocation = false;
         dedicated->requiresDedicatedAllocation = false;
      }
   }
}
#endif
