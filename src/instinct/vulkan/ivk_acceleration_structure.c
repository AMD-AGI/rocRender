/* SPDX-License-Identifier: MIT */
#include "ivk_acceleration_structure.h"
#include "ivk_private.h"
#include "ivk_cmd_buffer.h"
#include "ivk_shader.h"
#include "ivk_entrypoints.h"
#include "radix_sort/radix_sort_u64.h"
#include "util/u_math.h"

static const uint32_t encode_spv[] = {
#include "ivk_bvh_encode.spv.h"
};

static void
ivk_get_build_config(VkDevice device, struct vk_acceleration_structure_build_state *state)
{
   /* Keep PLOC for quality builds. Unlike Morton-key LBVH, PLOC has no
    * hard depth bound; the encoder must enforce the traversal stack limit. */
   if (state->config.internal_type != VK_INTERNAL_BUILD_TYPE_PLOC)
      state->config.internal_type = VK_INTERNAL_BUILD_TYPE_LBVH;
}

static VkDeviceSize
ivk_get_as_size(VkDevice device, const struct vk_acceleration_structure_build_state *state)
{
   uint32_t leaf_size;
   switch (vk_get_as_geometry_type(state->build_info)) {
   case VK_GEOMETRY_TYPE_TRIANGLES_KHR: leaf_size = sizeof(struct ivk_bvh_triangle_node); break;
   case VK_GEOMETRY_TYPE_AABBS_KHR: leaf_size = sizeof(struct ivk_bvh_aabb_node); break;
   default: leaf_size = sizeof(struct ivk_bvh_instance_node); break;
   }
   uint64_t nodes = (uint64_t)(MAX2(state->leaf_node_count, 2) - 1) * sizeof(struct ivk_bvh_box_node) +
                    (uint64_t)state->leaf_node_count * leaf_size;
   return sizeof(struct ivk_bvh_header) + util_align_npot(nodes, IVK_BVH_NODE_PREFETCH_SIZE);
}

/* Per internal node: depth, leaf count, parent and gathered slot.
 * Per leaf: encoded child ID and its already-expanded bounds. */
static VkDeviceSize
ivk_get_encode_scratch_size(VkDevice device, const struct vk_acceleration_structure_build_state *state)
{
   return (uint64_t)(MAX2(state->leaf_node_count, 2) - 1) * 16 +
          (uint64_t)state->leaf_node_count * 28;
}

static void
ivk_write_buffer_cp(VkCommandBuffer buffer, VkDeviceAddress address, void *data, uint32_t size)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, buffer);
   struct ir_cmd copy = {.type = IR_CMD_COPY,
      .copy = {.dst = address, .size = size,
               .src_offset = ir_command_stream_alloc(cmd->stream, data, size)}};
   if (!copy.copy.src_offset || !ir_command_stream_record(cmd->stream, &copy))
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
}

static void
ivk_flush_buffer_write_cp(VkCommandBuffer buffer)
{
   /* Neutral stream commands execute in order on the selected HIP stream. */
}

static void
ivk_cmd_fill_buffer_addr(VkCommandBuffer buffer, VkDeviceAddress address, VkDeviceSize size, uint32_t value)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, buffer);
   struct ir_cmd fill = {.type = IR_CMD_FILL, .fill = {.dst = address, .size = size, .value = value}};
   if (!ir_command_stream_record(cmd->stream, &fill))
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
}

static void
ivk_cmd_dispatch_unaligned(VkCommandBuffer buffer, uint32_t x, uint32_t y, uint32_t z)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, buffer);
   ivk_dispatch_unaligned(cmd, x, y, z);
}

static void
ivk_encode(VkCommandBuffer buffer, struct vk_device *device, struct vk_meta_device *meta,
           const struct vk_acceleration_structure_build_args *args,
           struct vk_acceleration_structure_build_state *states, uint32_t count,
           bool flushed_cp, bool flushed_compute)
{
   VkPipeline pipeline;
   VkPipelineLayout layout;
   struct encode_args {
      uint64_t src, dst, header, scratch;
      uint32_t leaf_count, geometry_type, size, phase;
   } push;
   VkResult result = vk_get_bvh_build_pipeline_spv(device, meta, VK_META_OBJECT_KEY_DRIVER_OFFSET,
      encode_spv, sizeof(encode_spv), sizeof(push), args, 0, &pipeline, false);
   if (result == VK_SUCCESS)
      result = vk_get_bvh_build_pipeline_layout(device, meta, sizeof(push), &layout);
   if (result != VK_SUCCESS) {
      VK_FROM_HANDLE(ivk_cmd_buffer, cmd, buffer);
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }
   device->dispatch_table.CmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   for (uint32_t i = 0; i < count; i++) {
      struct vk_acceleration_structure_build_state *state = states + i;
      VK_FROM_HANDLE(vk_acceleration_structure, dst, state->build_info->dstAccelerationStructure);
      push.src = state->build_info->scratchData.deviceAddress + state->scratch.ir_offset;
      push.dst = vk_acceleration_structure_get_va(dst);
      push.header = state->build_info->scratchData.deviceAddress + state->scratch.header_offset;
      push.scratch = push.header + sizeof(struct vk_ir_header);
      push.phase = 0;
      push.leaf_count = state->leaf_node_count;
      push.geometry_type = vk_get_as_geometry_type(state->build_info);
      push.size = ivk_get_as_size(vk_device_to_handle(device), state);
      device->dispatch_table.CmdPushConstants(buffer, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
      ivk_CmdDispatchBase(buffer, 0, 0, 0, DIV_ROUND_UP(MAX2(push.leaf_count, 1), 64), 1, 1);
      /* Native commands execute in order on the HIP stream. The guard sees
       * all encoded nodes, and completes before any subsequent AS use. */
      push.phase = 1;
      device->dispatch_table.CmdPushConstants(buffer, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
      ivk_CmdDispatchBase(buffer, 0, 0, 0, 1, 1, 1);
   }
}

static const struct vk_acceleration_structure_build_ops ivk_as_ops = {
   .get_build_config = ivk_get_build_config,
   .get_as_size = ivk_get_as_size,
   .get_encode_scratch_size = ivk_get_encode_scratch_size,
   .encode = ivk_encode,
};

static VkResult
ivk_init_radix_sort(struct ivk_device *device)
{
   simple_mtx_lock(&device->as_mutex);
   if (!device->radix_sort) {
      struct radix_sort_vk_target_config config = {
         .keyval_dwords = 2,
         .init = {.workgroup_size_log2 = 6},
         .fill = {.workgroup_size_log2 = 6, .block_rows = 4},
         .histogram = {.workgroup_size_log2 = 7, .subgroup_size_log2 = 6, .block_rows = 16},
         .prefix = {.workgroup_size_log2 = 8, .subgroup_size_log2 = 6},
         .scatter = {.workgroup_size_log2 = 7, .subgroup_size_log2 = 6, .block_rows = 8},
         .nonsequential_dispatch = true,
      };
      device->radix_sort = vk_create_radix_sort_u64(ivk_device_to_handle(device), &device->vk.alloc,
                                                   VK_NULL_HANDLE, config);
      device->as_args.radix_sort_64 = device->radix_sort;
   }
   VkResult result = device->radix_sort ? VK_SUCCESS : VK_ERROR_UNKNOWN;
   simple_mtx_unlock(&device->as_mutex);
   return result;
}

VkResult
ivk_device_init_accel_struct_state(struct ivk_device *device)
{
   VkResult result = vk_meta_device_init(&device->vk, &device->as_meta);
   if (result != VK_SUCCESS)
      return result;
   simple_mtx_init(&device->as_mutex, mtx_plain);
   device->as_args.subgroup_size = 64;
   device->vk.as_build_ops = &ivk_as_ops;
   device->vk.write_buffer_cp = ivk_write_buffer_cp;
   device->vk.flush_buffer_write_cp = ivk_flush_buffer_write_cp;
   device->vk.cmd_fill_buffer_addr = ivk_cmd_fill_buffer_addr;
   device->vk.cmd_dispatch_unaligned = ivk_cmd_dispatch_unaligned;
   return VK_SUCCESS;
}

void
ivk_device_finish_accel_struct_state(struct ivk_device *device)
{
   if (device->radix_sort)
      radix_sort_vk_destroy(device->radix_sort, ivk_device_to_handle(device), &device->vk.alloc);
   simple_mtx_destroy(&device->as_mutex);
   vk_meta_device_finish(&device->vk, &device->as_meta);
}

/* Mesa's common scratch layout uses 32-bit byte offsets. Calculate the
 * corresponding LBVH requirement in 64 bits before entering that runtime. */
static uint64_t
ivk_as_scratch_size(struct ivk_device *device,
                    const VkAccelerationStructureBuildGeometryInfoKHR *info, uint64_t leaves)
{
   if (leaves > (1u << 29) - 1)
      return UINT64_MAX;
   uint32_t leaf_size;
   switch (vk_get_as_geometry_type(info)) {
   case VK_GEOMETRY_TYPE_TRIANGLES_KHR: leaf_size = sizeof(struct vk_ir_triangle_node); break;
   case VK_GEOMETRY_TYPE_AABBS_KHR: leaf_size = sizeof(struct vk_ir_aabb_node); break;
   default: leaf_size = sizeof(struct vk_ir_instance_node); break;
   }
   radix_sort_vk_memory_requirements_t requirements;
   radix_sort_vk_get_memory_requirements(device->radix_sort, leaves, &requirements);
   uint64_t internal = MAX2(leaves, 2) - 1;
   return sizeof(struct vk_ir_header) + 2 * requirements.keyvals_size +
      MAX3(requirements.internal_size, internal * sizeof(struct lbvh_node_info),
           internal * 16 + leaves * 28) +
      leaves * leaf_size + internal * sizeof(struct vk_ir_box_node);
}

VKAPI_ATTR void VKAPI_CALL
ivk_GetAccelerationStructureBuildSizesKHR(VkDevice handle, VkAccelerationStructureBuildTypeKHR type,
   const VkAccelerationStructureBuildGeometryInfoKHR *info, const uint32_t *counts,
   VkAccelerationStructureBuildSizesInfoKHR *sizes)
{
   VK_FROM_HANDLE(ivk_device, device, handle);
   if (ivk_init_radix_sort(device) != VK_SUCCESS) {
      sizes->accelerationStructureSize = sizes->buildScratchSize = sizes->updateScratchSize = 0;
      return;
   }
   uint64_t leaves = 0;
   for (uint32_t i = 0; i < info->geometryCount; i++) leaves += counts[i];
   uint64_t scratch = ivk_as_scratch_size(device, info, leaves);
   if (scratch > UINT32_MAX) {
      struct vk_acceleration_structure_build_state state = {.build_info = info, .leaf_node_count = MIN2(leaves, UINT32_MAX)};
      sizes->accelerationStructureSize = ivk_get_as_size(handle, &state);
      sizes->buildScratchSize = sizes->updateScratchSize = scratch;
      return;
   }
   vk_get_as_build_sizes(handle, type, info, counts, sizes, &device->as_args);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdBuildAccelerationStructuresKHR(VkCommandBuffer buffer, uint32_t count,
   const VkAccelerationStructureBuildGeometryInfoKHR *infos,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ranges)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, buffer);
   struct ivk_device *device = container_of(cmd->vk.base.device, struct ivk_device, vk);
   VkResult result = ivk_init_radix_sort(device);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }
   for (uint32_t i = 0; i < count; i++) {
      uint64_t leaves = 0;
      for (uint32_t j = 0; j < infos[i].geometryCount; j++) leaves += ranges[i][j].primitiveCount;
      if (ivk_as_scratch_size(device, infos + i, leaves) > UINT32_MAX) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
   }
   struct vk_shader *shader = cmd->shaders[MESA_SHADER_COMPUTE];
   struct ir_descriptor_root root = cmd->descriptors[1].root;
   vk_cmd_build_acceleration_structures(buffer, &device->vk, &device->as_meta, count, infos, ranges, &device->as_args);
   cmd->shaders[MESA_SHADER_COMPUTE] = shader;
   cmd->descriptors[1].root = root;
}

static const uint32_t copy_spv[] = {
#include "ivk_bvh_copy.spv.h"
};

static const uint8_t ivk_as_compat[VK_UUID_SIZE] = {'I','n','s','t','i','n','c','t','B','V','H',1,0,0,0,0};

static void
ivk_copy_as(VkCommandBuffer buffer, uint64_t src, uint64_t dst, uint32_t mode)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, buffer);
   struct ivk_device *device = container_of(cmd->vk.base.device, struct ivk_device, vk);
   struct ivk_instance *instance = container_of(device->vk.physical->instance, struct ivk_instance, vk);
   struct { uint64_t src, dst; uint32_t mode, unused; uint8_t uuid[16], compat[16]; } push = {
      .src = src, .dst = dst, .mode = mode,
   };
   memcpy(push.uuid, instance->driver_uuid, 16);
   memcpy(push.compat, ivk_as_compat, 16);
   VkPipeline pipeline;
   VkPipelineLayout layout;
   VkResult result = vk_get_bvh_build_pipeline_spv(&device->vk, &device->as_meta,
      VK_META_OBJECT_KEY_DRIVER_OFFSET + 1, copy_spv, sizeof(copy_spv), sizeof(push), &device->as_args, 0, &pipeline, false);
   if (result == VK_SUCCESS)
      result = vk_get_bvh_build_pipeline_layout(&device->vk, &device->as_meta, sizeof(push), &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }
   struct vk_shader *shader = cmd->shaders[MESA_SHADER_COMPUTE];
   struct ir_descriptor_root root = cmd->descriptors[1].root;
   device->vk.dispatch_table.CmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   device->vk.dispatch_table.CmdPushConstants(buffer, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
   ivk_CmdDispatchBase(buffer, 0, 0, 0, 64, 1, 1);
   cmd->shaders[MESA_SHADER_COMPUTE] = shader;
   cmd->descriptors[1].root = root;
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdCopyAccelerationStructureKHR(VkCommandBuffer buffer, const VkCopyAccelerationStructureInfoKHR *info)
{
   VK_FROM_HANDLE(vk_acceleration_structure, src, info->src);
   VK_FROM_HANDLE(vk_acceleration_structure, dst, info->dst);
   ivk_copy_as(buffer, vk_acceleration_structure_get_va(src), vk_acceleration_structure_get_va(dst), 0);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdCopyAccelerationStructureToMemoryKHR(VkCommandBuffer buffer, const VkCopyAccelerationStructureToMemoryInfoKHR *info)
{
   VK_FROM_HANDLE(vk_acceleration_structure, src, info->src);
   ivk_copy_as(buffer, vk_acceleration_structure_get_va(src), info->dst.deviceAddress, 1);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdCopyMemoryToAccelerationStructureKHR(VkCommandBuffer buffer, const VkCopyMemoryToAccelerationStructureInfoKHR *info)
{
   VK_FROM_HANDLE(vk_acceleration_structure, dst, info->dst);
   ivk_copy_as(buffer, info->src.deviceAddress, vk_acceleration_structure_get_va(dst), 2);
}

VKAPI_ATTR void VKAPI_CALL
ivk_GetDeviceAccelerationStructureCompatibilityKHR(VkDevice handle,
   const VkAccelerationStructureVersionInfoKHR *version, VkAccelerationStructureCompatibilityKHR *compatibility)
{
   VK_FROM_HANDLE(ivk_device, device, handle);
   struct ivk_instance *instance = container_of(device->vk.physical->instance, struct ivk_instance, vk);
   bool compatible = !memcmp(version->pVersionData, instance->driver_uuid, 16) &&
                     !memcmp(version->pVersionData + 16, ivk_as_compat, 16);
   *compatibility = compatible ? VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR :
                                 VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR;
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdWriteAccelerationStructuresPropertiesKHR(VkCommandBuffer buffer, uint32_t count,
   const VkAccelerationStructureKHR *handles, VkQueryType type, VkQueryPool pool, uint32_t first)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, buffer);
   for (uint32_t i = 0; i < count; i++) {
      VK_FROM_HANDLE(vk_acceleration_structure, as, handles[i]);
      uint64_t offset = type == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR ?
         offsetof(struct ivk_bvh_header, compacted_size) : offsetof(struct ivk_bvh_header, serialization_size);
      ivk_write_as_query(cmd, pool, first + i, vk_acceleration_structure_get_va(as) + offset);
   }
}
