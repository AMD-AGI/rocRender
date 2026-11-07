/* SPDX-License-Identifier: MIT */
#define MESA_LOG_TAG "instinct"
#include "ivk_private.h"
#include "util/log.h"
#include "ivk_entrypoints.h"
#include "ivk_sync.h"
#include "ivk_cmd_buffer.h"
#include "ivk_shader.h"
#include "ir_debug.h"
#include <inttypes.h>
#include <stdio.h>
#include "ivk_acceleration_structure.h"
#include "vk_pipeline_cache.h"
#include "vk_common_entrypoints.h"
#include "nir_builder.h"
#include "vulkan/wsi/wsi_common_entrypoints.h"

void
ivk_device_report_lost(struct ivk_device *device, const char *where, const char *reason)
{
   if (atomic_exchange_explicit(&device->lost_reported, true, memory_order_relaxed))
      return;
   struct ir_hip *hip = device->hip;
   for (unsigned i = 0; i < ARRAY_SIZE(device->queues); i++) {
      if (device->has_queue[i] && ir_hip_device_reset(device->queues[i].hip)) {
         hip = device->queues[i].hip;
         break;
      }
   }
   if (ir_hip_device_reset(hip))
      mesa_loge("device lost: %s (%s; HIP device reset, HIP status %d)",
                where, reason, ir_hip_device_reset_status(hip));
   else
      mesa_loge("device lost: %s (%s)", where, reason);
}

static void
ivk_submission_unlock(void *hip)
{
   simple_mtx_unlock(ir_hip_submission_mutex(hip));
}

static void
ivk_submission_lock(void *hip)
{
   simple_mtx_lock(ir_hip_submission_mutex(hip));
}

/* Logs whether this submit's memory accesses are provably disjoint from the
 * previous submit's on the same queue. Diagnostics only; sync is not considered. */
static void
ivk_queue_log_hazards(struct ivk_queue *queue, const struct vk_queue_submit *submit)
{
   struct ivk_hazard_builder builder = {0};
   for (unsigned i = 0; i < submit->command_buffer_count; i++) {
      struct ivk_cmd_buffer *cmd = container_of(submit->command_buffers[i], struct ivk_cmd_buffer, vk);
      if (!cmd->summary)
         ivk_hazard_builder_set_unknown(&builder, cmd->hazard.unknown ? cmd->hazard.unknown : "recording error");
      ivk_hazard_builder_merge(&builder, cmd->summary);
   }
   struct ivk_hazard *summary = ivk_hazard_builder_seal(&builder);
   char unknown[96];
   snprintf(unknown, sizeof(unknown), "unknown: %s", builder.unknown ? builder.unknown : "");
   const char *verdict = !summary ? unknown : !queue->hazard_prev ? "previous unknown" :
                         ivk_hazard_disjoint(summary, queue->hazard_prev) ? "disjoint" : "conflict";
   mesa_logi("hazard: submit %"PRIu64" cbs=%u waits=%u signals=%u W=%u R=%u -> %s",
             queue->hazard_submits++, submit->command_buffer_count, submit->wait_count,
             submit->signal_count, summary ? summary->n_w : 0, summary ? summary->n_r : 0, verdict);
   ivk_hazard_unref(queue->hazard_prev);
   queue->hazard_prev = summary;
   ivk_hazard_builder_finish(&builder);
}

static void
ivk_queue_batch_clear(struct ivk_queue *queue)
{
   for (unsigned i = 0; i < queue->batch_count; i++)
      ivk_hazard_unref(queue->batch[i]);
   queue->batch_count = 0;
}

/* A submit may be deferred only while more submits are queued behind it (so
 * deferred work never waits for the application), when it has no waits or
 * signals (so nothing observable covers it), and when its summary is known and
 * disjoint from every deferred one (so batched emission may reorder them).
 * Returns the submit's summary with a reference, or NULL to execute now. */
static struct ivk_hazard *
ivk_queue_batch_candidate(struct ivk_queue *queue, const struct vk_queue_submit *submit,
                          const char **why)
{
   *why = !queue->batch_max ? "nobatch" : submit->wait_count || submit->signal_count ? "sync" :
          !submit->command_buffer_count || vk_queue_submit_has_bind(submit) ||
          submit->perf_pass_index ? "no draws" : NULL;
   if (*why)
      return NULL;
   mtx_lock(&queue->vk.submit.mutex);
   bool queued = queue->vk.submit.submits.next->next != &queue->vk.submit.submits;
   mtx_unlock(&queue->vk.submit.mutex);
   if (!queued) {
      *why = "queue empty";
      return NULL;
   }
   *why = "unknown summary";
   struct ivk_hazard_builder builder = {0};
   for (unsigned i = 0; i < submit->command_buffer_count; i++) {
      struct ivk_cmd_buffer *cmd = container_of(submit->command_buffers[i], struct ivk_cmd_buffer, vk);
      ivk_hazard_builder_merge(&builder, cmd->summary);
   }
   struct ivk_hazard *summary = ivk_hazard_builder_seal(&builder);
   ivk_hazard_builder_finish(&builder);
   return summary;
}

static VkResult
ivk_queue_submit(struct vk_queue *vk_queue, struct vk_queue_submit *submit)
{
   struct ivk_queue *queue = container_of(vk_queue, struct ivk_queue, vk);
   struct ir_command_stream **streams = calloc(submit->command_buffer_count, sizeof(*streams));
   if (submit->command_buffer_count && !streams)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   for (unsigned i = 0; i < submit->command_buffer_count; i++) {
      struct ivk_cmd_buffer *cmd = container_of(submit->command_buffers[i], struct ivk_cmd_buffer, vk);
      streams[i] = cmd->stream;
   }
   if (ir_debug(IR_DEBUG_HAZARDS) && submit->command_buffer_count)
      ivk_queue_log_hazards(queue, submit);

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
   simple_mtx_lock(ir_hip_submission_mutex(queue->hip));
   /* Recycle waits for GPU completion of a reused frame slot; the submission
    * drops the mutex around just those waits (also when a submit has more
    * command buffers than ring slots) so reap/reset never queue behind them. */
   const struct ir_submit_lock lock = {ivk_submission_unlock, ivk_submission_lock, queue->hip};
   const char *why;
   struct ivk_hazard *summary = ivk_queue_batch_candidate(queue, submit, &why);
   bool disjoint = summary && queue->batch_count < queue->batch_max;
   for (unsigned i = 0; disjoint && i < queue->batch_count; i++)
      disjoint = ivk_hazard_disjoint(summary, queue->batch[i]);
   bool success = true;
   if (ir_debug(IR_DEBUG_HAZARDS))
      mesa_logi("batch: submit %s%s (deferred %u)", !summary ? "runs: " : disjoint ? "defers" : "flushes first",
                !summary ? why : "", queue->batch_count);
   if (summary && !disjoint) {
      success = ir_submission_flush(queue->submission);
      ivk_queue_batch_clear(queue);
   }
   if (summary && success) {
      success = ir_submission_defer(queue->submission, streams, submit->command_buffer_count, &lock);
      /* Defer flushes by itself when a frame cannot be batched. */
      if (!ir_submission_deferred(queue->submission)) {
         ivk_queue_batch_clear(queue);
      } else {
         queue->batch[queue->batch_count++] = summary;
         summary = NULL;
      }
      if (success && queue->batch_count == queue->batch_max) {
         success = ir_submission_flush(queue->submission);
         ivk_queue_batch_clear(queue);
      }
      ivk_hazard_unref(summary);
   } else {
      ivk_queue_batch_clear(queue);
      ivk_hazard_unref(summary);
      if (success)
         success = ir_submission_submit_unlocking(queue->submission, streams,
                                                  submit->command_buffer_count, false, waits,
                                                  wait_count, &signal, &lock);
   }
   simple_mtx_unlock(ir_hip_submission_mutex(queue->hip));
   for (unsigned i = 0; i < wait_count; i++)
      ir_hip_event_destroy(waits[i]);
   free(waits);
   free(streams);
   /* Immediate submits return OOM; common Mesa threaded queues turn late
    * failures after acceptance into device loss. Do not report a HIP reset. */
   if (!success && !ir_hip_device_reset(queue->hip) &&
       ir_submission_out_of_memory(queue->submission))
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   if (!success) {
      ivk_device_report_lost(container_of(vk_queue->base.device, struct ivk_device, vk),
                             "ivk_queue_submit", "HIP submission failed");
      return vk_queue_set_lost(vk_queue, "HIP submission failed");
   }
   for (unsigned i = 0; i < submit->signal_count; i++)
      ivk_sync_set_event(container_of(submit->signals[i].sync, struct ivk_sync, vk), signal);
   return VK_SUCCESS;
}

static void
ivk_device_finish_queues(struct ivk_device *device)
{
   for (unsigned i = 0; i < ARRAY_SIZE(device->queues); i++) {
      struct ivk_queue *queue = &device->queues[i];
      if (!device->has_queue[i])
         continue;
      vk_queue_finish(&queue->vk);
      ivk_hazard_unref(queue->hazard_prev);
      queue->hazard_prev = NULL;
      ivk_queue_batch_clear(queue);
      ir_submission_destroy(queue->submission);
      if (i) {
         ir_exec_device_destroy(queue->exec);
         ir_hip_destroy(queue->hip);
      }
   }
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
   atomic_init(&device->lost_reported, false);
   struct vk_device_dispatch_table dispatch;
   vk_device_dispatch_table_from_entrypoints(&dispatch, &ivk_device_entrypoints, true);
   vk_device_dispatch_table_from_entrypoints(&dispatch, &wsi_device_entrypoints, false);
   vk_device_dispatch_table_from_entrypoints(&dispatch, &vk_common_device_entrypoints, false);
   VkResult result = vk_device_init(&device->vk, &pdev->vk, &dispatch, pCreateInfo, pAllocator);
   if (result != VK_SUCCESS)
      goto fail_alloc;
   device->vk.shader_ops = &ivk_device_shader_ops;
   device->vk.command_buffer_ops = &ivk_cmd_buffer_ops;
   device->vk.command_dispatch_table = &device->vk.dispatch_table;
   vk_device_enable_threaded_submit(&device->vk);
   for (unsigned i = 0; i < pCreateInfo->queueCreateInfoCount; i++) {
      const VkDeviceQueueGlobalPriorityCreateInfo *global = vk_find_struct_const(
         pCreateInfo->pQueueCreateInfos[i].pNext, DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO);
      if (global && global->globalPriority != VK_QUEUE_GLOBAL_PRIORITY_MEDIUM) {
         result = VK_ERROR_INITIALIZATION_FAILED;
         goto fail_vk;
      }
   }
   float graphics_priority = 0.0f;
   for (unsigned i = 0; i < pCreateInfo->queueCreateInfoCount; i++)
      if (pCreateInfo->pQueueCreateInfos[i].queueFamilyIndex == 0)
         graphics_priority = pCreateInfo->pQueueCreateInfos[i].pQueuePriorities[0];
   device->hip = ir_hip_create_device_priority(pdev->info.ordinal, graphics_priority);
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
   ir_exec_device_enable_bc(device->exec);
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &options, "ivk_noop_fs");
   device->noop_fs = ir_shader_create(device->exec, b.shader, NULL);
   if (!device->noop_fs || !ir_shader_compile(device->noop_fs, NULL)) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_exec;
   }
   const struct vk_pipeline_cache_create_info cache_info = {.force_enable = true};
   device->vk.mem_cache = vk_pipeline_cache_create(&device->vk, &cache_info, NULL);
   if (!device->vk.mem_cache) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_exec;
   }
   for (unsigned i = 0; i < pCreateInfo->queueCreateInfoCount; i++) {
      const VkDeviceQueueCreateInfo *info = &pCreateInfo->pQueueCreateInfos[i];
      struct ivk_queue *queue = &device->queues[info->queueFamilyIndex];
      result = vk_queue_init(&queue->vk, &device->vk, info, 0);
      if (result != VK_SUCCESS)
         goto fail_queue;
      device->has_queue[info->queueFamilyIndex] = true;
      queue->vk.driver_submit = ivk_queue_submit;
      result = vk_queue_enable_submit_thread(&queue->vk);
      if (result != VK_SUCCESS)
         goto fail_queue;
      queue->hip = info->queueFamilyIndex ? ir_hip_create_device_priority(pdev->info.ordinal, info->pQueuePriorities[0]) : device->hip;
      if (!queue->hip) {
         result = VK_ERROR_INITIALIZATION_FAILED;
         goto fail_queue;
      }
      if (info->queueFamilyIndex) {
         simple_mtx_lock(ir_hip_submission_mutex(queue->hip));
         bool ready = ir_hip_prepare_transfers(queue->hip);
         simple_mtx_unlock(ir_hip_submission_mutex(queue->hip));
         if (!ready) {
            result = VK_ERROR_INITIALIZATION_FAILED;
            goto fail_queue;
         }
         queue->exec = ir_exec_device_create(queue->hip);
         if (queue->exec)
            ir_exec_device_enable_bc(queue->exec);
      } else {
         queue->exec = device->exec;
      }
      queue->submission = queue->exec ? ir_submission_create(queue->exec) : NULL;
      queue->batch_max = ir_debug(IR_DEBUG_NO_BATCH) ? 0 : 8;
      if (!queue->submission) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto fail_queue;
      }
   }
   result = ivk_device_init_accel_struct_state(device);
   if (result != VK_SUCCESS)
      goto fail_queue;
   *pDevice = ivk_device_to_handle(device);
   return VK_SUCCESS;

fail_queue:
   ivk_device_finish_queues(device);
   vk_pipeline_cache_destroy(device->vk.mem_cache, NULL);
fail_exec:
   if (device->noop_fs)
      ir_shader_release(device->noop_fs);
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
   ivk_device_finish_queues(device);
   ivk_device_finish_accel_struct_state(device);
   vk_pipeline_cache_destroy(device->vk.mem_cache, NULL);
   ir_shader_release(device->noop_fs);
   ir_exec_device_destroy(device->exec);
   ir_hip_destroy(device->hip);
   vk_device_finish(&device->vk);
   vk_free(&device->vk.alloc, device);
}
