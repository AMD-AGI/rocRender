/* SPDX-License-Identifier: MIT */
#include "ivk_sync.h"
#include "util/os_time.h"
#include "util/libsync.h"

static struct ivk_sync *
ivk_sync_from_vk(struct vk_sync *sync)
{
   return container_of(sync, struct ivk_sync, vk);
}

static VkResult
ivk_sync_init(struct vk_device *device, struct vk_sync *vk_sync, uint64_t initial_value)
{
   struct ivk_sync *sync = ivk_sync_from_vk(vk_sync);
   if (mtx_init(&sync->mutex, mtx_plain) != thrd_success)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   if (u_cnd_monotonic_init(&sync->cond) != thrd_success) {
      mtx_destroy(&sync->mutex);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   sync->signaled = initial_value != 0;
   return VK_SUCCESS;
}

static void
ivk_sync_finish(struct vk_device *device, struct vk_sync *vk_sync)
{
   struct ivk_sync *sync = ivk_sync_from_vk(vk_sync);
   ir_hip_event_destroy(sync->event);
   u_cnd_monotonic_destroy(&sync->cond);
   mtx_destroy(&sync->mutex);
}

void
ivk_sync_set_event(struct ivk_sync *sync, struct ir_hip_event *event)
{
   if (event)
      ir_hip_event_reference(event);
   mtx_lock(&sync->mutex);
   struct ir_hip_event *old = sync->event;
   sync->event = event;
   sync->signaled = event == NULL;
   u_cnd_monotonic_broadcast(&sync->cond);
   mtx_unlock(&sync->mutex);
   ir_hip_event_destroy(old);
}

struct ir_hip_event *
ivk_sync_get_event(struct ivk_sync *sync)
{
   mtx_lock(&sync->mutex);
   struct ir_hip_event *event = sync->event;
   if (event)
      ir_hip_event_reference(event);
   mtx_unlock(&sync->mutex);
   return event;
}

static VkResult
ivk_sync_signal(struct vk_device *device, struct vk_sync *vk_sync, uint64_t value)
{
   ivk_sync_set_event(ivk_sync_from_vk(vk_sync), NULL);
   return VK_SUCCESS;
}

static VkResult
ivk_sync_reset(struct vk_device *device, struct vk_sync *vk_sync)
{
   struct ivk_sync *sync = ivk_sync_from_vk(vk_sync);
   mtx_lock(&sync->mutex);
   struct ir_hip_event *old = sync->event;
   sync->event = NULL;
   sync->signaled = false;
   mtx_unlock(&sync->mutex);
   ir_hip_event_destroy(old);
   return VK_SUCCESS;
}

static VkResult
ivk_sync_move(struct vk_device *device, struct vk_sync *dst_vk, struct vk_sync *src_vk)
{
   struct ivk_sync *dst = ivk_sync_from_vk(dst_vk);
   struct ivk_sync *src = ivk_sync_from_vk(src_vk);
   assert(dst != src);
   /* Runtime serializes moves with signal/reset; host waits use the mutex. */
   mtx_lock(&src->mutex);
   mtx_lock(&dst->mutex);
   struct ir_hip_event *old = dst->event;
   dst->event = src->event;
   dst->signaled = src->signaled;
   src->event = NULL;
   src->signaled = false;
   u_cnd_monotonic_broadcast(&dst->cond);
   mtx_unlock(&dst->mutex);
   mtx_unlock(&src->mutex);
   ir_hip_event_destroy(old);
   return VK_SUCCESS;
}

static VkResult
ivk_sync_wait(struct vk_device *vk_device, struct vk_sync *vk_sync, uint64_t value,
              enum vk_sync_wait_flags flags, uint64_t abs_timeout_ns)
{
   struct ivk_device *device = container_of(vk_device, struct ivk_device, vk);
   struct ivk_sync *sync = ivk_sync_from_vk(vk_sync);
   VkResult result = VK_SUCCESS;
   mtx_lock(&sync->mutex);
   while (!sync->signaled && !sync->event) {
      if (vk_device_is_lost(vk_device) || ir_hip_device_reset(device->hip)) {
         ivk_device_report_lost(device, "ivk_sync_wait", "wait for sync payload");
         result = VK_ERROR_DEVICE_LOST;
         goto done;
      }
      uint64_t now = os_time_get_nano();
      if (now >= abs_timeout_ns) {
         result = VK_TIMEOUT;
         goto done;
      }
      /* Wake periodically so device loss cannot strand an unsignaled fence. */
      uint64_t wake = MIN2(abs_timeout_ns, now + 1000000);
      struct timespec ts = {.tv_sec = wake / 1000000000, .tv_nsec = wake % 1000000000};
      int status = u_cnd_monotonic_timedwait(&sync->cond, &sync->mutex, &ts);
      if (status != thrd_success && status != thrd_timedout) {
         result = VK_ERROR_UNKNOWN;
         goto done;
      }
   }
   if (sync->event && !(flags & VK_SYNC_WAIT_PENDING)) {
      struct ir_hip_event *event = sync->event;
      ir_hip_event_reference(event);
      mtx_unlock(&sync->mutex);
      for (;;) {
         if (vk_device_is_lost(vk_device) || ir_hip_event_device_reset(event)) {
            ivk_device_report_lost(device, "ivk_sync_wait", "wait for HIP event");
            result = VK_ERROR_DEVICE_LOST;
            break;
         }
         uint64_t now = os_time_get_nano();
         uint64_t timeout = abs_timeout_ns > now ? MIN2(abs_timeout_ns - now, 1000000) : 0;
         if (ir_hip_event_wait(event, timeout)) {
            result = VK_SUCCESS;
            break;
         }
         if (ir_hip_event_device_reset(event)) {
            ivk_device_report_lost(device, "ivk_sync_wait", "HIP event wait failed");
            result = VK_ERROR_DEVICE_LOST;
            break;
         }
         if ((uint64_t)os_time_get_nano() >= abs_timeout_ns) {
            result = VK_TIMEOUT;
            break;
         }
      }
      ir_hip_event_destroy(event);
      return result;
   }
done:
   mtx_unlock(&sync->mutex);
   return result;
}

static VkResult
ivk_sync_import_sync_file(struct vk_device *device, struct vk_sync *sync, int fd)
{
   /* HIP cannot wait on sync_file directly. Import may block until its payload
    * signals; the resulting temporary binary payload is already signaled. */
   if (!sync_valid_fd(fd) || sync_wait(fd, -1) < 0)
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;
   return ivk_sync_signal(device, sync, 1);
}

static VkResult
ivk_sync_export_sync_file(struct vk_device *device, struct vk_sync *sync, int *fd)
{
   /* Like lavapipe, wait before export and return the spec's signaled -1 fd.
    * OPAQUE_FD is not supported: it requires permanent payload aliasing. */
   VkResult result = ivk_sync_wait(device, sync, 0, 0, UINT64_MAX);
   if (result == VK_SUCCESS)
      *fd = -1;
   return result;
}

const struct vk_sync_type ivk_sync_type = {
   .size = sizeof(struct ivk_sync),
   .features = VK_SYNC_FEATURE_BINARY | VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_GPU_MULTI_WAIT | VK_SYNC_FEATURE_CPU_WAIT |
               VK_SYNC_FEATURE_CPU_RESET | VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_WAIT_PENDING,
   .init = ivk_sync_init,
   .finish = ivk_sync_finish,
   .signal = ivk_sync_signal,
   .reset = ivk_sync_reset,
   .move = ivk_sync_move,
   .wait = ivk_sync_wait,
   .import_sync_file = ivk_sync_import_sync_file,
   .export_sync_file = ivk_sync_export_sync_file,
};
