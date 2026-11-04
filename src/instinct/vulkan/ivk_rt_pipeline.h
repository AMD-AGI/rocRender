/* SPDX-License-Identifier: MIT */
#ifndef IVK_RT_PIPELINE_H
#define IVK_RT_PIPELINE_H
#include "ivk_private.h"
#include "vk_pipeline.h"
#include "util/mesa-blake3.h"
#include "util/u_queue.h"
struct ivk_ray_tracing_group_handle { uint32_t index, ahit, recursive; };
struct ivk_ray_tracing_group {
   struct ivk_ray_tracing_group_handle handle;
   uint32_t recursive_index, ahit_index, isec_index;
};
struct ivk_rt_stage {
   nir_shader *nir;
   nir_shader **resumes;
   uint32_t resume_count, pc, resume_base, stack_size, canonical;
   unsigned char hash[BLAKE3_OUT_LEN], lowered_hash[BLAKE3_OUT_LEN];
};
struct ivk_rt_pipeline {
   struct vk_pipeline vk;
   struct ivk_shader *shader;
   _Atomic(struct ivk_shader *) wave2_shader;
   struct util_queue_fence variant_fence;
   struct util_queue *variant_queue;
   struct ivk_device *device;
   VkAllocationCallbacks allocator;
   uint32_t simd_count;
   struct vk_pipeline_layout *layout;
   struct ivk_rt_stage *stages;
   struct ivk_ray_tracing_group *groups;
   uint32_t stage_count, group_count, recursion_depth;
   uint32_t current_resume_base;
};
struct ivk_cmd_buffer;
void ivk_record_rt_dispatch(struct ivk_cmd_buffer *cmd, struct ivk_shader *shader,
                            const VkTraceRaysIndirectCommand2KHR *trace, uint64_t indirect);
#endif
