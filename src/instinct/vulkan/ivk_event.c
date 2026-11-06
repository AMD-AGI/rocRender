/* SPDX-License-Identifier: MIT */
#include "ivk_private.h"
#include "ivk_cmd_buffer.h"
#include "ivk_entrypoints.h"
#include <stdatomic.h>

struct ivk_event {
   struct vk_object_base base;
   _Atomic uint32_t *host;
   ir_address address;
};
VK_DEFINE_NONDISP_HANDLE_CASTS(ivk_event, base, VkEvent, VK_OBJECT_TYPE_EVENT)

VKAPI_ATTR VkResult VKAPI_CALL
ivk_CreateEvent(VkDevice _device, const VkEventCreateInfo *pInfo,
                const VkAllocationCallbacks *pAllocator, VkEvent *pEvent)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   struct ivk_event *event = vk_object_zalloc(&device->vk, pAllocator, sizeof(*event), VK_OBJECT_TYPE_EVENT);
   if (!event)
      return vk_error(&device->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   void *address = NULL;
   event->host = ir_hip_alloc_coherent(device->hip, sizeof(*event->host), &address);
   if (!event->host) {
      vk_object_free(&device->vk, pAllocator, event);
      return vk_error(&device->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }
   event->address = (uintptr_t)address;
   atomic_init(event->host, VK_EVENT_RESET);
   *pEvent = ivk_event_to_handle(event);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ivk_DestroyEvent(VkDevice _device, VkEvent _event, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   VK_FROM_HANDLE(ivk_event, event, _event);
   if (!event)
      return;
   ir_hip_free_pinned_complete(device->hip, event->host);
   vk_object_free(&device->vk, pAllocator, event);
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_GetEventStatus(VkDevice _device, VkEvent _event)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   VK_FROM_HANDLE(ivk_event, event, _event);
   if (ir_hip_device_reset(device->hip)) {
      ivk_device_report_lost(device, "ivk_GetEventStatus", "event status device reset");
      return vk_error(&device->vk, VK_ERROR_DEVICE_LOST);
   }
   return atomic_load_explicit(event->host, memory_order_acquire);
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_SetEvent(VkDevice device, VkEvent _event)
{
   VK_FROM_HANDLE(ivk_event, event, _event);
   atomic_store_explicit(event->host, VK_EVENT_SET, memory_order_release);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_ResetEvent(VkDevice device, VkEvent _event)
{
   VK_FROM_HANDLE(ivk_event, event, _event);
   atomic_store_explicit(event->host, VK_EVENT_RESET, memory_order_release);
   return VK_SUCCESS;
}

static void
ivk_cmd_event(struct ivk_cmd_buffer *cmd, struct ivk_event *event, uint32_t value)
{
   struct ir_cmd command = {.type = IR_CMD_FILL,
                            .fill = {.dst = event->address, .size = 4, .value = value}};
   ivk_cmd_record(cmd, &command);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdSetEvent2(VkCommandBuffer commandBuffer, VkEvent _event, const VkDependencyInfo *pInfo)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_event, event, _event);
   ivk_CmdPipelineBarrier2(commandBuffer, pInfo);
   ivk_cmd_event(cmd, event, VK_EVENT_SET);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdResetEvent2(VkCommandBuffer commandBuffer, VkEvent _event, VkPipelineStageFlags2 stageMask)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_event, event, _event);
   /* Wait for stageMask like SetEvent2; the barrier records no memory dependency. */
   ivk_CmdPipelineBarrier2(commandBuffer, &(VkDependencyInfo){.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO});
   ivk_cmd_event(cmd, event, VK_EVENT_RESET);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdWaitEvents2(VkCommandBuffer commandBuffer, uint32_t eventCount,
                   const VkEvent *pEvents, const VkDependencyInfo *pInfos)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   for (unsigned i = 0; i < eventCount; i++) {
      VK_FROM_HANDLE(ivk_event, event, pEvents[i]);
      struct ir_cmd wait = {.type = IR_CMD_WAIT_VALUE,
                            .value = {.address = event->address, .value = VK_EVENT_SET,
                                      .bits = 32, .compare = IR_VALUE_EQUAL}};
      if (!ivk_cmd_record(cmd, &wait))
         return;
      ivk_CmdPipelineBarrier2(commandBuffer, &pInfos[i]);
   }
}
