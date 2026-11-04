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
/* Appended to the RT dispatch UBO after the indirect address. */
struct ivk_rt_ss_args {
   uint64_t partial, fix_list, fix_count;
   uint32_t S, pad;
   uint32_t capacity, pad2;
   uint64_t input_list, input_count;
};
struct ivk_rt_stage {
   nir_shader *nir, *ss_front;
   nir_shader **resumes;
   uint32_t resume_count, pc, resume_base, stack_size, canonical;
   unsigned char hash[BLAKE3_OUT_LEN], lowered_hash[BLAKE3_OUT_LEN];
};
struct ivk_rt_pipeline {
   struct vk_pipeline vk;
   _Atomic(struct ivk_shader *) wave2_shader;
   struct util_queue_fence variant_fence;
   struct util_queue *variant_queue;
   struct ivk_device *device;
   struct ivk_shader *shader, *ss_shader, *ss_fix_shader, *ss_reduce_shader, *ss_repair_shader, *ss_reduce_list_shader;
   bool ss_enabled;
   uint32_t ss_words, ss_carry_fields;
   struct ivk_shader *ss_wave2_shader;
   VkAllocationCallbacks allocator;
   uint32_t simd_count;
   struct vk_pipeline_layout *layout;
   struct ivk_rt_stage *stages;
   struct ivk_ray_tracing_group *groups;
   uint32_t stage_count, group_count, recursion_depth;
   uint32_t current_resume_base;
};
struct ivk_cmd_buffer;
void ivk_record_rt_dispatch(struct ivk_cmd_buffer *cmd, struct ivk_rt_pipeline *pipeline,
                            const VkTraceRaysIndirectCommand2KHR *trace, uint64_t indirect);
void ivk_rt_ss_release(struct ivk_rt_pipeline *pipeline);
/* Exact legacy fallback for pixels not repaired by the split variants. */
VkResult ivk_rt_compile_ss_fix(struct ivk_device *device, struct ivk_rt_pipeline *pipeline,
                              const VkAllocationCallbacks *alloc);
void ivk_rt_ss_instrument(nir_shader *nir, uint32_t fields);
bool ivk_rt_sample_split(struct ivk_rt_pipeline *pipeline, nir_shader *raygen, unsigned *words, nir_shader **reduce, nir_shader **repair);
#endif
