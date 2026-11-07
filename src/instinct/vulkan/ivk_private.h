/* SPDX-License-Identifier: MIT */
#ifndef IVK_PRIVATE_H
#define IVK_PRIVATE_H

#include "ir_exec.h"
#include <stdatomic.h>
#include "vk_alloc.h"
#include "vk_acceleration_structure.h"
#include "vk_device.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "vk_queue.h"
#include "vk_sync_timeline.h"
#include "vulkan/wsi/wsi_common.h"

#define IVK_API_VERSION VK_MAKE_API_VERSION(0, 1, 4, VK_HEADER_VERSION)
#define IVK_RT_STAGES (VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR | VK_SHADER_STAGE_INTERSECTION_BIT_KHR | VK_SHADER_STAGE_CALLABLE_BIT_KHR)
#define IVK_MAX_SETS 8
#define IVK_MAX_PUSH_SIZE 256
#define IVK_MAX_DYNAMIC_BUFFERS 32

struct ivk_instance {
   struct vk_instance vk;
   uint8_t driver_uuid[VK_UUID_SIZE];
};

struct ivk_physical_device {
   struct vk_physical_device vk;
   struct ir_hip_device_info info;
   struct wsi_device wsi;
   struct vk_sync_timeline_type timeline_type;
   const struct vk_sync_type *sync_types[3];
};

#define IVK_BATCH_MAX 16
struct ivk_queue {
   struct vk_queue vk;
   struct ir_hip *hip;
   struct ir_exec_device *exec;
   struct ir_submission *submission;
   /* INSTINCT_DEBUG=hazards: previous submit's summary (NULL = unknown). */
   struct ivk_hazard *hazard_prev;
   uint64_t hazard_submits;
   /* Summaries of submits deferred for batching, all pairwise disjoint. */
   struct ivk_hazard *batch[IVK_BATCH_MAX];
   unsigned batch_count, batch_max;
};

struct ivk_device {
   struct vk_device vk;
   atomic_bool lost_reported;
   struct ir_hip *hip;
   struct ir_exec_device *exec;
   struct ir_shader *noop_fs;
   struct ivk_queue queues[2];
   bool has_queue[2];
   struct vk_meta_device as_meta;
   struct vk_acceleration_structure_build_args as_args;
   radix_sort_vk_t *radix_sort;
   simple_mtx_t as_mutex;
};

VK_DEFINE_HANDLE_CASTS(ivk_instance, vk.base, VkInstance,
                      VK_OBJECT_TYPE_INSTANCE)
VK_DEFINE_HANDLE_CASTS(ivk_physical_device, vk.base, VkPhysicalDevice,
                      VK_OBJECT_TYPE_PHYSICAL_DEVICE)
VK_DEFINE_HANDLE_CASTS(ivk_device, vk.base, VkDevice, VK_OBJECT_TYPE_DEVICE)
VK_DEFINE_HANDLE_CASTS(ivk_queue, vk.base, VkQueue, VK_OBJECT_TYPE_QUEUE)

void ivk_device_report_lost(struct ivk_device *device, const char *where, const char *reason);

VkResult ivk_enumerate_physical_devices(struct vk_instance *instance);
void ivk_physical_device_destroy(struct vk_physical_device *pdev);
extern const struct vk_sync_type ivk_sync_type;

#endif
