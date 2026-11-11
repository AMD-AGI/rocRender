/* SPDX-License-Identifier: MIT */
#ifndef IVK_RT_PIPELINE_H
#define IVK_RT_PIPELINE_H
#include "ivk_private.h"
#include "vk_pipeline.h"
#include "util/mesa-blake3.h"
#include "util/u_queue.h"
#include "util/simple_mtx.h"

/* NIR names of the RT megakernel variants; the compiler keys RT-specific
 * emission off the flags ivk_compile_core derives from them. */
#define IVK_RT_MEGAKERNEL_NAME "software ray tracing pipeline"
#define IVK_RT_MEGAKERNEL_WAVE2_NAME "software ray tracing pipeline wave2"
/* Register-capped to the target's IR_KERNEL_RT_LEAN budget. */
#define IVK_RT_MEGAKERNEL_LEAN_NAME "software ray tracing pipeline lean"

/* Tuning target for split-sample partials per SIMD, not an architecture limit. */
#define IVK_RT_SS_TARGET_WAVES 128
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
   /* Legacy launches: nonzero = persistent lanes fetch launch indices from this counter. */
   uint64_t work_counter;
   /* INSTINCT_DEBUG=rtstats: IVK_RT_STAT_COUNT uint32 counters, zero = off. */
   uint64_t stats;
   /* Legacy launches: nonzero = 1D grid of 64-lane 8x8 pixel tiles (launch depth 1). */
   uint32_t tiled, pad3;
};
enum ivk_rt_stat {
   IVK_RT_STAT_RAYS_OCCLUSION, IVK_RT_STAT_RAYS_CLOSEST, IVK_RT_STAT_ITERS, IVK_RT_STAT_BOX,
   IVK_RT_STAT_LEAF, IVK_RT_STAT_INSTANCE, IVK_RT_STAT_WAVE_ITERS, IVK_RT_STAT_LAUNCHES,
   IVK_RT_STAT_LOOP_LANES, IVK_RT_STAT_LOOP_WAVE_ITERS, IVK_RT_STAT_TRAV_CALLS, IVK_RT_STAT_TRAV_LANES,
   IVK_RT_STAT_INLINE_LANES,
   /* lane / wave iterations of in-place (occlusion) walks */
   IVK_RT_STAT_OCC_ITERS, IVK_RT_STAT_OCC_WAVE_ITERS,
   IVK_RT_STAT_COUNT
};
enum ivk_rt_variant_mode {
   IVK_RT_VARIANT_LEGACY,      /* whole launch grid, no sample splitting */
   IVK_RT_VARIANT_SPLIT,       /* launch x is split into S sample lanes per pixel */
   IVK_RT_VARIANT_FIX_LIST,    /* launch x indexes the fix list, bounded by fix_count */
   IVK_RT_VARIANT_REDUCE,      /* launch x is a linear pixel index for the reduce pass */
   IVK_RT_VARIANT_REPAIR,      /* fix list with S sample lanes per entry */
   IVK_RT_VARIANT_REDUCE_LIST, /* launch x indexes the input list for the reduce pass */
};
struct ivk_rt_stage {
   nir_shader *nir, *ss_front;
   nir_shader **resumes;
   bool ahit_memo_eligible, ahit_buffer_safe;
   uint32_t resume_count, pc, resume_base, stack_size, canonical;
   unsigned char hash[BLAKE3_OUT_LEN], lowered_hash[BLAKE3_OUT_LEN];
};
/* Keep old allocations alive: an earlier command buffer may reference them.
 * Queue families use different HIP streams and therefore separate scratch. */
struct ivk_rt_ss_cache {
   struct ivk_rt_ss_cache *next;
   void *partial, *control;
   uint32_t capacity, S, family;
};
#define IVK_RT_SPREAD_ROWS 4
struct ivk_rt_pipeline {
   struct vk_pipeline vk;
   _Atomic(struct ivk_shader *) wave2_shader;
   struct util_queue_fence variant_fence;
   struct util_queue *variant_queue;
   struct ivk_device *device;
   struct ivk_shader *shader, *ss_shader, *ss_fix_shader, *ss_reduce_shader, *ss_repair_shader, *ss_reduce_list_shader;
   bool ss_enabled;
   bool ahit_memo;
   /* Closest-hit-skipping traces may run in place (no library, call-free miss shaders). */
   bool inline_traces;
   /* Waves per SIMD the register-capped megakernel targets, 0 = uncapped. */
   uint32_t lean_waves;
   uint32_t ss_words, ss_carry_fields;
   struct ivk_shader *ss_wave2_shader;
   /* Capped megakernel with IVK_RT_SPREAD_ROWS-wave workgroups (one launch row per wave) for launches of at most
    * one wave per SIMD: a workgroup's waves take distinct SIMDs, so no wave shares its SIMD (NULL = not built). */
   struct ivk_shader *spread_shader;
   VkAllocationCallbacks allocator;
   uint32_t simd_count;
   struct vk_pipeline_layout *layout;
   struct ivk_rt_stage *stages;
   struct ivk_ray_tracing_group *groups;
   uint32_t stage_count, group_count, recursion_depth;
   uint32_t current_resume_base;
   simple_mtx_t ss_mutex;
   struct ivk_rt_ss_cache *ss_caches;
};
struct ivk_cmd_buffer;
void ivk_record_rt_dispatch(struct ivk_cmd_buffer *cmd, struct ivk_rt_pipeline *pipeline,
                            const VkTraceRaysIndirectCommand2KHR *trace, uint64_t indirect);
struct nir_builder;
struct nir_def *ivk_ss_arg(struct nir_builder *b, unsigned offset, unsigned bits);
void ivk_rt_ss_release(struct ivk_rt_pipeline *pipeline);
ir_address ivk_rt_ss_repair_count(const struct ivk_rt_ss_cache *entry);
struct ivk_rt_ss_cache *ivk_rt_ss_cache_get(struct ivk_cmd_buffer *cmd, struct ivk_rt_pipeline *pipeline,
                                            uint32_t capacity, uint32_t S);
/* Exact legacy fallback for pixels not repaired by the split variants. */
VkResult ivk_rt_compile_ss_fix(struct ivk_device *device, struct ivk_rt_pipeline *pipeline,
                              const VkAllocationCallbacks *alloc);
void ivk_rt_ss_instrument(nir_shader *nir, uint32_t fields);
bool ivk_rt_sample_split(struct ivk_rt_pipeline *pipeline, nir_shader *raygen, unsigned *words, nir_shader **reduce, nir_shader **repair);
#endif
