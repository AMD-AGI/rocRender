/* SPDX-License-Identifier: MIT */
#include "ivk_cmd_buffer.h"
#include "ivk_entrypoints.h"
#include "ivk_memory.h"
#include "ivk_shader.h"
#include "vk_pipeline_layout.h"

VKAPI_ATTR void VKAPI_CALL
ivk_CmdBindDescriptorSets2(VkCommandBuffer commandBuffer, const VkBindDescriptorSetsInfo *pInfo)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_pipeline_layout, layout, pInfo->layout);
   for (unsigned state = 0; state < 2; state++) {
      VkShaderStageFlags mask = state ? VK_SHADER_STAGE_COMPUTE_BIT : VK_SHADER_STAGE_ALL_GRAPHICS;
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
}

static void
ivk_record_dispatch(struct ivk_cmd_buffer *cmd, const uint32_t base[3],
                     const uint32_t grid[3], ir_address indirect)
{
   struct ivk_shader *shader = container_of(cmd->shaders[MESA_SHADER_COMPUTE], struct ivk_shader, vk);
   struct ir_ubo_table ubos = {0};
   ir_offset root = ir_command_stream_alloc(cmd->stream, &cmd->descriptors[1].root,
                                           sizeof(cmd->descriptors[1].root));
   ubos.sizes[0] = sizeof(struct ir_descriptor_root);
   ir_offset ubo_offset = ir_command_stream_alloc(cmd->stream, &ubos, sizeof(ubos));
   ir_command_stream_relocate(cmd->stream, ubo_offset, root);
   struct ir_shader_resources resources = {0};
   memcpy(resources.grid_base, base, sizeof(resources.grid_base));
   resources.indirect_grid = (struct ir_shader_buffer){.address = indirect, .size = indirect ? 12 : 0};
   ir_offset resource_offset = ir_command_stream_resources(cmd->stream, IR_STAGE_COMPUTE,
                                                           &resources, shader->core->generic);
   struct ir_cmd dispatch = {
      .type = IR_CMD_DISPATCH,
      .cs = {.shader = shader->core, .ubos = ubo_offset, .resources = resource_offset,
             .descriptor_table = {.arena_offset = root, .size = sizeof(struct ir_descriptor_root)}},
   };
   memcpy(dispatch.cs.block, shader->block, sizeof(shader->block));
   memcpy(dispatch.cs.grid, grid, sizeof(dispatch.cs.grid));
   memcpy(dispatch.cs.arguments.block, shader->block, sizeof(shader->block));
   memcpy(dispatch.cs.arguments.grid, grid, sizeof(dispatch.cs.arguments.grid));
   memcpy(dispatch.cs.arguments.base, base, sizeof(dispatch.cs.arguments.base));
   dispatch.cs.arguments.indirect_address = indirect;
   if (!ir_command_stream_record(cmd->stream, &dispatch))
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdDispatchBase(VkCommandBuffer commandBuffer, uint32_t baseX, uint32_t baseY, uint32_t baseZ,
                    uint32_t countX, uint32_t countY, uint32_t countZ)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   if (!countX || !countY || !countZ)
      return;
   const uint32_t base[] = {baseX, baseY, baseZ}, grid[] = {countX, countY, countZ};
   ivk_record_dispatch(cmd, base, grid, 0);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdDispatchIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_buffer, indirect, buffer);
   const uint32_t base[] = {0, 0, 0}, grid[] = {4096, 1, 1};
   ivk_record_dispatch(cmd, base, grid, indirect->vk.device_address + offset);
}
