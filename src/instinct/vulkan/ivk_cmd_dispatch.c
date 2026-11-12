/* SPDX-License-Identifier: MIT */
#include "ivk_cmd_buffer.h"
#include "ivk_entrypoints.h"
#include "ivk_memory.h"
#include "ivk_shader.h"
#include "ivk_rt_pipeline.h"
#include "ivk_acceleration_structure.h"
#include "ir_target.h"
#include "ir_debug.h"
#include "ir_hip.h"
#include <string.h>
#include "vk_pipeline_layout.h"
#include "vk_descriptor_update_template.h"
#include "vk_util.h"

VKAPI_ATTR void VKAPI_CALL
ivk_CmdBindDescriptorSets2(VkCommandBuffer commandBuffer, const VkBindDescriptorSetsInfo *pInfo)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_pipeline_layout, layout, pInfo->layout);
   for (unsigned state = 0; state < ARRAY_SIZE(cmd->descriptors); state++) {
      VkShaderStageFlags mask = state == 2 ? IVK_RT_STAGES : state == 1 ? VK_SHADER_STAGE_COMPUTE_BIT : VK_SHADER_STAGE_ALL_GRAPHICS;
      if (!(pInfo->stageFlags & mask))
         continue;
      unsigned dynamic = 0;
      for (unsigned i = 0; i < pInfo->descriptorSetCount; i++) {
         VK_FROM_HANDLE(ivk_descriptor_set, set, pInfo->pDescriptorSets[i]);
         unsigned index = pInfo->firstSet + i;
         cmd->descriptors[state].sets[index] = set;
         cmd->descriptors[state].root.sets[index] = set ? set->address : 0;
         if (!set)
            continue;
         for (unsigned binding = 0; binding < set->layout->binding_count; binding++) {
            const struct ivk_descriptor_binding *b = &set->layout->bindings[binding];
            if (b->type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC &&
                b->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
               continue;
            for (unsigned element = 0; element < b->count; element++) {
               struct ir_shader_buffer desc;
               memcpy(&desc, (uint8_t *)set->host + b->offset + b->stride * element, sizeof(desc));
               uint32_t offset = pInfo->pDynamicOffsets[dynamic++];
               if (desc.address)
                  desc.address += offset;
               unsigned root_index = layout->dynamic_descriptor_offset[index] + b->dynamic_index + element;
               cmd->descriptors[state].root.dynamic_buffers[root_index] = desc;
            }
         }
      }
      assert(dynamic == pInfo->dynamicOffsetCount);
   }
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdPushConstants2(VkCommandBuffer commandBuffer, const VkPushConstantsInfo *pInfo)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   if (pInfo->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS)
      memcpy(cmd->descriptors[0].root.push + pInfo->offset, pInfo->pValues, pInfo->size);
   if (pInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
      memcpy(cmd->descriptors[1].root.push + pInfo->offset, pInfo->pValues, pInfo->size);
   if (pInfo->stageFlags & IVK_RT_STAGES)
      memcpy(cmd->descriptors[2].root.push + pInfo->offset, pInfo->pValues, pInfo->size);
}

static struct ivk_descriptor_set *
ivk_push_set(struct ivk_cmd_buffer *cmd, unsigned state, struct vk_pipeline_layout *pipeline,
              unsigned index)
{
   struct ivk_descriptor_set *push = &cmd->descriptors[state].push[index];
   struct ivk_descriptor_set_layout *layout =
      container_of(pipeline->set_layouts[index], struct ivk_descriptor_set_layout, vk);
   if (push->layout != layout) {
      void *host = vk_zalloc(&cmd->vk.pool->alloc, MAX2(layout->size, 16), 16, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!host) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return NULL;
      }
      if (push->layout)
         vk_descriptor_set_layout_unref(cmd->vk.base.device, &push->layout->vk);
      vk_free(&cmd->vk.pool->alloc, push->host);
      if (!push->layout)
         vk_object_base_init(cmd->vk.base.device, &push->base, VK_OBJECT_TYPE_DESCRIPTOR_SET);
      push->host = host;
      push->layout = layout;
      push->size = layout->size;
      vk_descriptor_set_layout_ref(&layout->vk);
      for (unsigned i = 0; i < layout->binding_count; i++) {
         const struct ivk_descriptor_binding *b = &layout->bindings[i];
         if (b->immutable_offset)
            for (unsigned j = 0; j < b->count; j++)
               memcpy((uint8_t *)host + b->offset + j * b->stride +
                      (b->type == VK_DESCRIPTOR_TYPE_SAMPLER ? 0 : sizeof(struct ir_texture)),
                      (uint8_t *)layout + b->immutable_offset + j * sizeof(struct ir_sampler), sizeof(struct ir_sampler));
      }
   }
   cmd->descriptors[state].sets[index] = push;
   cmd->descriptors[state].root.sets[index] = 0;
   return push;
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdPushDescriptorSet2KHR(VkCommandBuffer commandBuffer, const VkPushDescriptorSetInfo *pInfo)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_pipeline_layout, layout, pInfo->layout);
   for (unsigned state = 0; state < ARRAY_SIZE(cmd->descriptors); state++) {
      if (!(pInfo->stageFlags & (state == 2 ? IVK_RT_STAGES : state == 1 ? VK_SHADER_STAGE_COMPUTE_BIT : VK_SHADER_STAGE_ALL_GRAPHICS)))
         continue;
      struct ivk_descriptor_set *push = ivk_push_set(cmd, state, layout, pInfo->set);
      if (!push)
         return;
      for (unsigned i = 0; i < pInfo->descriptorWriteCount; i++) {
         VkWriteDescriptorSet write = pInfo->pDescriptorWrites[i];
         write.dstSet = ivk_descriptor_set_to_handle(push);
         ivk_UpdateDescriptorSets(ivk_device_to_handle(container_of(cmd->vk.base.device, struct ivk_device, vk)),
                                  1, &write, 0, NULL);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdPushDescriptorSetWithTemplate2KHR(VkCommandBuffer commandBuffer,
                                        const VkPushDescriptorSetWithTemplateInfo *pInfo)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_pipeline_layout, layout, pInfo->layout);
   VK_FROM_HANDLE(vk_descriptor_update_template, template, pInfo->descriptorUpdateTemplate);
   VkShaderStageFlags stages = vk_shader_stages_from_bind_point(template->bind_point);
   for (unsigned state = 0; state < ARRAY_SIZE(cmd->descriptors); state++) {
      if (!(stages & (state == 2 ? IVK_RT_STAGES : state == 1 ? VK_SHADER_STAGE_COMPUTE_BIT : VK_SHADER_STAGE_ALL_GRAPHICS)))
         continue;
      struct ivk_descriptor_set *push = ivk_push_set(cmd, state, layout, pInfo->set);
      if (!push)
         return;
      ivk_UpdateDescriptorSetWithTemplate(ivk_device_to_handle(container_of(cmd->vk.base.device, struct ivk_device, vk)),
                                          ivk_descriptor_set_to_handle(push), pInfo->descriptorUpdateTemplate, pInfo->pData);
   }
}

bool
ivk_upload_push_sets(struct ivk_cmd_buffer *cmd, unsigned bind, ir_offset offsets[IVK_MAX_SETS])
{
   bool has_push = false;
   for (unsigned i = 0; i < IVK_MAX_SETS; i++) {
      struct ivk_descriptor_set *push = &cmd->descriptors[bind].push[i];
      if (push->host && cmd->descriptors[bind].sets[i] == push) {
         offsets[i] = ir_command_stream_alloc(cmd->stream, push->host, push->size);
         has_push = true;
      }
   }
   return has_push;
}

ir_offset
ivk_upload_root(struct ivk_cmd_buffer *cmd, unsigned bind, const void *data, uint32_t size,
                const ir_offset push_offsets[IVK_MAX_SETS], ir_offset *ubo_offset)
{
   ir_offset root = ir_command_stream_alloc(cmd->stream, data, size);
   ir_offset late_offsets[IVK_MAX_SETS] = {0};
   if (!push_offsets) {
      ivk_upload_push_sets(cmd, bind, late_offsets);
      push_offsets = late_offsets;
   }
   struct ir_ubo_table ubos = {0};
   ubos.sizes[0] = size;
   *ubo_offset = ir_command_stream_alloc(cmd->stream, &ubos, sizeof(ubos));
   ir_command_stream_relocate(cmd->stream, *ubo_offset, root);
   for (unsigned i = 0; i < IVK_MAX_SETS; i++)
      if (push_offsets[i])
         ir_command_stream_relocate(cmd->stream, root + offsetof(struct ir_descriptor_root, sets) +
                                    i * sizeof(((struct ir_descriptor_root *)0)->sets[0]), push_offsets[i]);
   return root;
}

static void
ivk_record_dispatch(struct ivk_cmd_buffer *cmd, const uint32_t base[3],
                     const uint32_t grid[3], ir_address indirect, const uint32_t *limit)
{
   struct ivk_shader *shader = container_of(cmd->shaders[MESA_SHADER_COMPUTE], struct ivk_shader, vk);
   ir_offset push_offsets[IVK_MAX_SETS] = {0};
   bool has_push = ivk_upload_push_sets(cmd, 1, push_offsets);
   if (has_push || !cmd->compute_root ||
       memcmp(&cmd->compute_snapshot, &cmd->descriptors[1].root, sizeof(cmd->compute_snapshot))) {
      cmd->compute_snapshot = cmd->descriptors[1].root;
      cmd->compute_root = ivk_upload_root(cmd, 1, &cmd->compute_snapshot, sizeof(cmd->compute_snapshot),
                                          push_offsets, &cmd->compute_ubos);
   }
   ir_offset root = cmd->compute_root, ubo_offset = cmd->compute_ubos;
   if (limit) {
      struct { struct ir_descriptor_root root; uint32_t limit[3]; } bounded = {
         .root = cmd->descriptors[1].root,
      };
      memcpy(bounded.limit, limit, sizeof(bounded.limit));
      const ir_offset no_push[IVK_MAX_SETS] = {0};
      root = ivk_upload_root(cmd, 1, &bounded, sizeof(bounded), no_push, &ubo_offset);
   }
   struct ir_compute_resources resources = {0};
   memcpy(resources.grid_base, base, sizeof(resources.grid_base));
   resources.indirect_grid = (struct ir_shader_buffer){.address = indirect, .size = indirect ? 12 : 0};
   if (!cmd->compute_resources ||
       memcmp(&resources, &cmd->resource_snapshot, sizeof(resources))) {
      cmd->resource_snapshot = resources;
      cmd->compute_resources = ir_command_stream_alloc(cmd->stream, &resources, sizeof(resources));
   }
   ir_offset resource_offset = cmd->compute_resources;
   struct ir_cmd dispatch = {
      .type = IR_CMD_DISPATCH,
      .cs = {.shader = shader->core, .ubos = ubo_offset, .resources = resource_offset, .native = true,
             .descriptor_table = {.arena_offset = root, .size = sizeof(struct ir_descriptor_root)}},
   };
   memcpy(dispatch.cs.block, shader->block, sizeof(shader->block));
   memcpy(dispatch.cs.grid, grid, sizeof(dispatch.cs.grid));
   memcpy(dispatch.cs.arguments.block, shader->block, sizeof(shader->block));
   memcpy(dispatch.cs.arguments.grid, grid, sizeof(dispatch.cs.arguments.grid));
   memcpy(dispatch.cs.arguments.base, base, sizeof(dispatch.cs.arguments.base));
   dispatch.cs.arguments.indirect_address = indirect;
   if (!cmd->meta_dispatch && (cmd->statistics_counter || cmd->inherited_statistics)) {
      ir_command_stream_mark_statistics(cmd->stream);
      struct ir_cmd add = {.type = IR_CMD_QUERY, .query = {
         .op = IR_QUERY_ADD_DISPATCH,
         .counter = cmd->statistics_counter ? cmd->statistics_counter + 80 : UINT64_MAX,
         .result = indirect, .count = shader->block[0] * shader->block[1] * shader->block[2],
         .dispatch_grid = {grid[0], grid[1], grid[2]},
      }};
      ivk_cmd_record(cmd, &add);
   }
   ivk_cmd_record(cmd, &dispatch);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdDispatchBase(VkCommandBuffer commandBuffer, uint32_t baseX, uint32_t baseY, uint32_t baseZ,
                    uint32_t countX, uint32_t countY, uint32_t countZ)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   if (!countX || !countY || !countZ)
      return;
   const uint32_t base[] = {baseX, baseY, baseZ}, grid[] = {countX, countY, countZ};
   ivk_record_dispatch(cmd, base, grid, 0, NULL);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdDispatchIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_buffer, indirect, buffer);
   const uint32_t base[] = {0, 0, 0}, grid[] = {4096, 1, 1};
   ivk_record_dispatch(cmd, base, grid, indirect->vk.device_address + offset, NULL);
}

void
ivk_dispatch_unaligned(struct ivk_cmd_buffer *cmd, uint32_t x, uint32_t y, uint32_t z)
{
   if (!x || !y || !z)
      return;
   struct ivk_shader *shader = container_of(cmd->shaders[MESA_SHADER_COMPUTE], struct ivk_shader, vk);
   const uint32_t base[3] = {0}, limit[3] = {x, y, z};
   const uint32_t grid[3] = {DIV_ROUND_UP(x, shader->block[0]), DIV_ROUND_UP(y, shader->block[1]), DIV_ROUND_UP(z, shader->block[2])};
   bool saved = cmd->meta_dispatch;
   cmd->meta_dispatch = true;
   ivk_record_dispatch(cmd, base, grid, 0, limit);
   cmd->meta_dispatch = saved;
}


static void
ivk_record_rt_launch(struct ivk_cmd_buffer *cmd, struct ivk_shader *shader,
                     const VkTraceRaysIndirectCommand2KHR *trace, uint64_t indirect,
                     const struct ivk_rt_ss_args *ss, uint64_t count, uint32_t S,
                     uint32_t pixels)
{
   struct ivk_rt_dispatch_data {
      struct ir_descriptor_root root;
      VkTraceRaysIndirectCommand2KHR trace;
      uint64_t indirect;
      struct ivk_rt_ss_args ss;
   } data = {
      .root = cmd->descriptors[2].root, .trace = *trace, .indirect = indirect,
   };
   static_assert(offsetof(struct ivk_rt_dispatch_data, ss) ==
                 sizeof(struct ir_descriptor_root) + sizeof(VkTraceRaysIndirectCommand2KHR) + sizeof(uint64_t),
                 "sample split dispatch ABI");
   if (ss)
      data.ss = *ss;
   /* Every variant may read the arguments: legacy launches read work_counter
    * (zero = one launch index per lane). */
   uint32_t data_size = sizeof(data);
   ir_offset ubo_offset;
   ir_offset root = ivk_upload_root(cmd, 2, &data, data_size, NULL, &ubo_offset);
   struct ir_compute_resources resources = {
      .indirect_grid = {.address = count, .size = count ? 12 : 0},
      .indirect_x_divisor = count ? shader->block[0] / S : 0,
   };
   ir_offset resource_offset = ir_command_stream_alloc(cmd->stream, &resources, sizeof(resources));
   struct ir_cmd dispatch = {
      .type = IR_CMD_DISPATCH,
      .cs = {.shader = shader->core, .ubos = ubo_offset, .resources = resource_offset, .native = true,
             .descriptor_table = {.arena_offset = root, .size = data_size}},
   };
   memcpy(dispatch.cs.block, shader->block, sizeof(shader->block));
   dispatch.cs.grid[0] = count ? 4096 : pixels ? ((uint64_t)pixels + shader->block[0] - 1) / shader->block[0] :
                         ((uint64_t)trace->width * S + shader->block[0] - 1) / shader->block[0];
   dispatch.cs.grid[1] = count || pixels ? 1 : DIV_ROUND_UP(trace->height, shader->block[1]);
   dispatch.cs.grid[2] = count || pixels ? 1 : trace->depth;
   dispatch.cs.arguments.indirect_address = count;
   memcpy(dispatch.cs.arguments.block, dispatch.cs.block, sizeof(dispatch.cs.block));
   memcpy(dispatch.cs.arguments.grid, dispatch.cs.grid, sizeof(dispatch.cs.grid));
   ivk_cmd_record(cmd, &dispatch);
}

#define IVK_RT_WORK_SLOTS 4096
#define IVK_RT_WORK_STRIDE 128 /* one counter per cache line */
/* Persistent lanes: launch only the lanes the device can keep resident; each lane
 * takes launch indices from a per-trace counter until all P are taken. Pixels are
 * independent and Vulkan does not order invocations, so results are unchanged,
 * but a lane whose pixel finishes early starts another instead of idling, and
 * no SIMD waits for the slowest wave of a fixed grid. The counter slot is
 * reset by a recorded copy each time the command buffer executes; command
 * buffers that may execute simultaneously keep one index per lane. */
static void
ivk_record_rt_legacy(struct ivk_cmd_buffer *cmd, struct ivk_device *device, struct ivk_shader *shader,
                     const VkTraceRaysIndirectCommand2KHR *trace, uint64_t indirect, uint64_t P,
                     uint32_t simd_count, uint32_t waves)
{
   struct ivk_rt_ss_args args = {0};
   if (ir_debug(IR_DEBUG_RT_STATS)) {
      simple_mtx_lock(&device->as_mutex);
      if (!device->rt_stats) {
         void *dev = NULL;
         device->rt_stats = ir_hip_alloc_coherent(device->hip, IVK_RT_STAT_COUNT * sizeof(uint64_t), &dev);
         if (device->rt_stats) {
            memset(device->rt_stats, 0, IVK_RT_STAT_COUNT * sizeof(uint64_t));
            device->rt_stats_device = (uintptr_t)dev;
         }
      }
      simple_mtx_unlock(&device->as_mutex);
      args.stats = device->rt_stats_device;
      static unsigned records;
      if (++records % 25 == 0)
         ivk_rt_stats_print(device);
   }
   /* Persistent lanes fill the waves per SIMD the kernel can keep resident. */
   uint64_t lane_cap = (uint64_t)MAX2(waves, 2) * simd_count * ir_hip_target(device->hip)->wave_size;
   unsigned exp_k = getenv("INSTINCT_EXP_RT_PIXELS_PER_LANE") ? atoi(getenv("INSTINCT_EXP_RT_PIXELS_PER_LANE")) : 0; /* EXPERIMENT */
   if (exp_k)
      lane_cap = MAX2(ir_hip_target(device->hip)->wave_size, ALIGN_POT(DIV_ROUND_UP(P, exp_k), ir_hip_target(device->hip)->wave_size)) * 2;
   if (indirect || !P || !simd_count || P <= lane_cap / 2 || ir_debug(IR_DEBUG_NO_RT_PERSIST) ||
       cmd->simultaneous_use ||
       shader->block[0] != ir_hip_target(device->hip)->wave_size) {
      uint64_t tiles = (uint64_t)DIV_ROUND_UP(trace->width, 8) * DIV_ROUND_UP(trace->height, 8);
      if (!indirect && trace->depth == 1 && shader->block[0] == ir_hip_target(device->hip)->wave_size && tiles * 64 <= UINT32_MAX &&
          getenv("INSTINCT_EXP_RT_TILE")) { /* EXPERIMENT */
         args.tiled = 1;
         ivk_record_rt_launch(cmd, shader, trace, 0, &args, 0, 1, (uint32_t)(tiles * 64));
         return;
      }
      ivk_record_rt_launch(cmd, shader, trace, indirect, &args, indirect, 1, 0);
      return;
   }
   if (!device->rt_work_ring) {
      simple_mtx_lock(&device->as_mutex);
      if (!device->rt_work_ring)
         device->rt_work_ring = ir_hip_alloc(device->hip, (uint64_t)IVK_RT_WORK_SLOTS * IVK_RT_WORK_STRIDE);
      simple_mtx_unlock(&device->as_mutex);
      if (!device->rt_work_ring) {
         ivk_record_rt_launch(cmd, shader, trace, indirect, &args, indirect, 1, 0);
         return;
      }
   }
   unsigned slot = atomic_fetch_add(&device->rt_work_next, 1) % IVK_RT_WORK_SLOTS;
   ir_address counter = (uintptr_t)device->rt_work_ring + (uint64_t)slot * IVK_RT_WORK_STRIDE;
   const uint32_t zero = 0;
   ir_offset offset = ir_command_stream_alloc(cmd->stream, &zero, sizeof(zero));
   struct ir_cmd copy = {.type = IR_CMD_COPY, .copy = {.src_offset = offset, .dst = counter, .size = sizeof(zero)}};
   if (!ivk_cmd_record(cmd, &copy))
      return;
   args.work_counter = counter;
   ivk_record_rt_launch(cmd, shader, trace, 0, &args, 0, 1, (uint32_t)MIN2(P, exp_k ? lane_cap / 2 : lane_cap));
}

void
ivk_record_rt_dispatch(struct ivk_cmd_buffer *cmd, struct ivk_rt_pipeline *pipeline,
                       const VkTraceRaysIndirectCommand2KHR *trace, uint64_t indirect)
{
   if (!indirect && (!trace->width || !trace->height || !trace->depth))
      return;
   uint64_t P = (uint64_t)trace->width * trace->height;
   bool fits = indirect || (P <= (1u << 30) && P * trace->depth <= (1u << 30));
   P = !indirect && fits ? P * trace->depth : 0;
   struct ivk_device *device = container_of(cmd->vk.base.device, struct ivk_device, vk);
   struct ivk_physical_device *physical = container_of(device->vk.physical, struct ivk_physical_device, vk);
   uint32_t simd_count = physical->info.simd_count;
   uint32_t S = 1;
   /* The separate reducer uses a host-known flattened pixel grid. Keep
    * indirect traces entirely legacy until that path is implemented. */
   bool eligible = !indirect && simd_count && pipeline->ss_shader &&
                   pipeline->ss_words && pipeline->ss_reduce_shader && pipeline->ss_repair_shader &&
                   pipeline->ss_reduce_list_shader && pipeline->ss_fix_shader && fits;
   if (eligible) {
      /* Measurements favor S=32 until there is enough path work per SIMD;
       * beyond that, extra partials cost more than the balance gains. */
      const struct ir_target *target = ir_hip_target(device->hip);
      uint64_t target_lanes = (uint64_t)IVK_RT_SS_TARGET_WAVES * simd_count * target->wave_size;
      S = P * 16 < target_lanes ? 32 : 16;
      /* Bound the per-pipeline allocation on both small and large devices. */
      uint64_t partial_limit = MIN2(4ull << 30, physical->info.memory_size / 32);
      while (S > 1 && (uint64_t)pipeline->ss_words * S * P * 4 > partial_limit)
         S /= 2;
   }
   bool split = eligible && S > 1;
   if (split && (pipeline->ss_shader->block[0] != ir_hip_target(device->hip)->wave_size ||
       ((uint64_t)trace->width * S + ir_hip_target(device->hip)->wave_size - 1) / ir_hip_target(device->hip)->wave_size > 65535 ||
       trace->height > 65535 || trace->depth > 65535))
      split = false;
   /* Use the split kernel's effective W*S*H*D launch, not application P. */
   uint64_t effective = P * (split ? S : 1);
   bool wave2 = !indirect && simd_count && effective >= (uint64_t)2 * simd_count * ir_hip_target(device->hip)->wave_size;
   struct ivk_shader *legacy = pipeline->shader;
   if (!split && wave2) {
      struct ivk_shader *variant = atomic_load_explicit(&pipeline->wave2_shader, memory_order_acquire);
      if (variant)
         legacy = variant;
   }
   if (!split) {
      /* At most one wave per SIMD (no persistent lanes) on a GPU no other process uses: the spread variant keeps
       * every wave on its own SIMD. Other tenants fill the free slots, and multi-wave groups then wait for room. */
      if (legacy == pipeline->shader && pipeline->spread_shader && !indirect && trace->depth == 1 &&
          P <= (uint64_t)simd_count * ir_hip_target(device->hip)->wave_size && !ir_debug(IR_DEBUG_NO_RT_SPREAD) &&
          !getenv("INSTINCT_EXP_RT_TILE") && !getenv("INSTINCT_EXP_RT_PIXELS_PER_LANE") &&
          ir_hip_device_tenants(device->hip) == 1)
         legacy = pipeline->spread_shader;
      ivk_record_rt_legacy(cmd, device, legacy, trace, indirect, P, simd_count,
                           legacy == pipeline->shader || legacy == pipeline->spread_shader ? pipeline->lean_waves : 2);
      return;
   }
   struct ivk_rt_ss_cache *entry = ivk_rt_ss_cache_get(cmd, pipeline, P, S);
   if (!entry) {
      ivk_record_rt_launch(cmd, legacy, trace, indirect, NULL, indirect, 1, 0);
      return;
   }
   ir_address repair_count = ivk_rt_ss_repair_count(entry);
   ir_address fix_count = repair_count + 12;
   /* Reset both independent counts in the recorded stream on every trace,
    * independent of allocation age and command-buffer execution order. */
   const uint32_t reset[6] = {0, 1, 1, 0, 1, 1};
   ir_offset offset = ir_command_stream_alloc(cmd->stream, reset, sizeof(reset));
   struct ir_cmd copy = {.type = IR_CMD_COPY,
      .copy = {.src_offset = offset, .dst = repair_count, .size = sizeof(reset)}};
   if (!ivk_cmd_record(cmd, &copy))
      return;
   struct ivk_rt_ss_args args = {
      .partial = (uintptr_t)entry->partial,
      .fix_list = (uintptr_t)entry->control,
      .fix_count = repair_count, .S = S, .capacity = entry->capacity,
      .input_list = (uintptr_t)entry->control, .input_count = repair_count,
   };
   ivk_record_rt_launch(cmd, wave2 ? pipeline->ss_wave2_shader : pipeline->ss_shader,
                        trace, 0, &args, 0, S, 0);
   ivk_record_rt_launch(cmd, pipeline->ss_reduce_shader, trace, 0, &args, 0, 1, P);
   /* Keep reduce1's input list/count immutable until repair and reduce2 have
    * consumed it. Reduce2 emits leftovers into the other list, so completed
    * pixels never execute their application post-loop side effects twice. */
   ivk_record_rt_launch(cmd, pipeline->ss_repair_shader, trace, 0,
                        &args, repair_count, S, 0);
   args.fix_list = (uintptr_t)entry->control + (uint64_t)entry->capacity * 4;
   args.fix_count = fix_count;
   ivk_record_rt_launch(cmd, pipeline->ss_reduce_list_shader, trace, 0,
                        &args, repair_count, 1, 0);
   ivk_record_rt_launch(cmd, pipeline->ss_fix_shader, trace, 0, &args, fix_count, 1, 0);
}
