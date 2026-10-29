/* SPDX-License-Identifier: MIT */
#include "ivk_private.h"
#include "ivk_entrypoints.h"
#include "ivk_sync.h"
#include "ivk_cmd_buffer.h"
#include "ivk_shader.h"
#include "vk_pipeline_cache.h"
#include "vk_common_entrypoints.h"

VKAPI_ATTR VkResult VKAPI_CALL
ivk_CreateGraphicsPipelines(VkDevice device, VkPipelineCache pipelineCache,
                            uint32_t createInfoCount, const VkGraphicsPipelineCreateInfo *pCreateInfos,
                            const VkAllocationCallbacks *pAllocator, VkPipeline *pPipelines)
{
   /* V2 is compute-only. Reject graphics before common graphics-state/shader
    * callbacks are reached; never expose a half-constructed graphics pipeline.
    */
   memset(pPipelines, 0, createInfoCount * sizeof(*pPipelines));
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

static VkResult
ivk_queue_submit(struct vk_queue *vk_queue, struct vk_queue_submit *submit)
{
   struct ivk_queue *queue = container_of(vk_queue, struct ivk_queue, vk);
   struct ivk_device *device = container_of(vk_queue->base.device, struct ivk_device, vk);
   struct ir_command_stream **streams = calloc(submit->command_buffer_count, sizeof(*streams));
   if (submit->command_buffer_count && !streams)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   for (unsigned i = 0; i < submit->command_buffer_count; i++) {
      struct ivk_cmd_buffer *cmd = container_of(submit->command_buffers[i], struct ivk_cmd_buffer, vk);
      streams[i] = cmd->stream;
   }

   struct ir_hip_event **waits = calloc(submit->wait_count, sizeof(*waits));
   if (submit->wait_count && !waits) {
      free(streams);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   for (unsigned i = 0; i < submit->wait_count; i++)
      waits[i] = ivk_sync_get_event(container_of(submit->waits[i].sync, struct ivk_sync, vk));
   uint32_t wait_count = 0;
   for (unsigned i = 0; i < submit->wait_count; i++)
      if (waits[i])
         waits[wait_count++] = waits[i];

   struct ir_hip_event *signal = NULL;
   simple_mtx_lock(ir_hip_submission_mutex(device->hip));
   bool success = ir_submission_submit(queue->submission, streams, submit->command_buffer_count,
                                       false, waits, wait_count, &signal);
   simple_mtx_unlock(ir_hip_submission_mutex(device->hip));
   for (unsigned i = 0; i < wait_count; i++)
      ir_hip_event_destroy(waits[i]);
   free(waits);
   free(streams);
   if (!success)
      return vk_queue_set_lost(vk_queue, "HIP submission failed");
   for (unsigned i = 0; i < submit->signal_count; i++)
      ivk_sync_set_event(container_of(submit->signals[i].sync, struct ivk_sync, vk), signal);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_CreateDevice(VkPhysicalDevice physicalDevice, const VkDeviceCreateInfo *pCreateInfo,
                 const VkAllocationCallbacks *pAllocator, VkDevice *pDevice)
{
   VK_FROM_HANDLE(ivk_physical_device, pdev, physicalDevice);
   struct ivk_device *device = vk_zalloc2(&pdev->vk.instance->alloc, pAllocator,
                                         sizeof(*device), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!device)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   struct vk_device_dispatch_table dispatch;
   vk_device_dispatch_table_from_entrypoints(&dispatch, &ivk_device_entrypoints, true);
   vk_device_dispatch_table_from_entrypoints(&dispatch, &vk_common_device_entrypoints, false);
   VkResult result = vk_device_init(&device->vk, &pdev->vk, &dispatch, pCreateInfo, pAllocator);
   if (result != VK_SUCCESS)
      goto fail_alloc;
   /* Unimplemented V3 entrypoints reject object creation before applications
    * can reach absent command/shader callbacks. */
   device->vk.shader_ops = &ivk_device_shader_ops;
   device->vk.command_buffer_ops = &ivk_cmd_buffer_ops;
   device->vk.command_dispatch_table = &device->vk.dispatch_table;
   device->hip = ir_hip_create_device(pdev->info.ordinal);
   if (!device->hip) {
      result = vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED, "HIP device creation failed");
      goto fail_vk;
   }
   simple_mtx_lock(ir_hip_submission_mutex(device->hip));
   bool transfers = ir_hip_prepare_transfers(device->hip);
   simple_mtx_unlock(ir_hip_submission_mutex(device->hip));
   if (!transfers) {
      result = VK_ERROR_INITIALIZATION_FAILED;
      goto fail_hip;
   }
   device->exec = ir_exec_device_create(device->hip);
   if (!device->exec) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_hip;
   }
   const struct vk_pipeline_cache_create_info cache_info = {.force_enable = true};
   device->vk.mem_cache = vk_pipeline_cache_create(&device->vk, &cache_info, NULL);
   if (!device->vk.mem_cache) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_exec;
   }
   if (pCreateInfo->queueCreateInfoCount) {
      result = vk_queue_init(&device->queue.vk, &device->vk,
                             &pCreateInfo->pQueueCreateInfos[0], 0);
      if (result != VK_SUCCESS)
         goto fail_cache;
      device->has_queue = true;
      device->queue.vk.driver_submit = ivk_queue_submit;
      device->queue.submission = ir_submission_create(device->exec);
      if (!device->queue.submission) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto fail_queue;
      }
   }
   *pDevice = ivk_device_to_handle(device);
   return VK_SUCCESS;

fail_queue:
   vk_queue_finish(&device->queue.vk);
fail_cache:
   vk_pipeline_cache_destroy(device->vk.mem_cache, NULL);
fail_exec:
   ir_exec_device_destroy(device->exec);
fail_hip:
   ir_hip_destroy(device->hip);
fail_vk:
   vk_device_finish(&device->vk);
fail_alloc:
   vk_free2(&pdev->vk.instance->alloc, pAllocator, device);
   return result;
}

VKAPI_ATTR void VKAPI_CALL
ivk_DestroyDevice(VkDevice _device, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   if (!device)
      return;
   if (device->has_queue) {
      vk_queue_finish(&device->queue.vk);
      ir_submission_destroy(device->queue.submission);
   }
   vk_pipeline_cache_destroy(device->vk.mem_cache, NULL);
   ir_exec_device_destroy(device->exec);
   ir_hip_destroy(device->hip);
   vk_device_finish(&device->vk);
   vk_free(&device->vk.alloc, device);
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_CreateSampler(VkDevice device, const VkSamplerCreateInfo *pInfo,
                   const VkAllocationCallbacks *pAllocator, VkSampler *pSampler)
{
   *pSampler = VK_NULL_HANDLE;
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_CreateBufferView(VkDevice device, const VkBufferViewCreateInfo *pInfo,
                      const VkAllocationCallbacks *pAllocator, VkBufferView *pView)
{
   *pView = VK_NULL_HANDLE;
   return VK_ERROR_FORMAT_NOT_SUPPORTED;
}
