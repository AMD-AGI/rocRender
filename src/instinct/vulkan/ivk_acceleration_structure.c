/* SPDX-License-Identifier: MIT */
#include "ivk_acceleration_structure.h"
#include "ivk_private.h"
#include "ivk_rt_pipeline.h"
#include <inttypes.h>
#include <stdio.h>
#include "ir_debug.h"
#include "ir_target.h"
#include "ivk_cmd_buffer.h"
#include "ivk_shader.h"
#include "ivk_entrypoints.h"
#include "radix_sort/radix_sort_u64.h"
#include "util/u_math.h"

static const uint32_t encode_spv[] = {
#include "ivk_bvh_encode.spv.h"
};

static const uint32_t split_leaf_spv[] = {
#include "ivk_bvh_split_leaf.spv.h"
};
static const uint32_t split_spv[] = {
#include "ivk_bvh_split.spv.h"
};

static bool
ivk_split_eligible(const VkAccelerationStructureBuildGeometryInfoKHR *info, uint64_t primitives)
{
   if (info->type != VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR ||
       info->mode != VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR ||
       (info->flags & (VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR |
                      VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR)) ||
       primitives < IVK_SBVH_MIN_PRIMITIVES)
      return false;
   for (uint32_t i = 0; i < info->geometryCount; i++) {
      const VkAccelerationStructureGeometryKHR *geom = info->pGeometries ? info->pGeometries + i : info->ppGeometries[i];
      if (geom->geometryType != VK_GEOMETRY_TYPE_TRIANGLES_KHR ||
          !(geom->flags & VK_GEOMETRY_OPAQUE_BIT_KHR) ||
          (geom->flags & VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR))
         return false;
   }
   return true;
}

/* Largest triangle count of a 4-wide leaf (INSTINCT_BVH4_LEAF=1..4 for
 * experiments). */
static uint32_t
ivk_bvh4_leaf_max(void)
{
   static int value = -1;
   if (value < 0) {
      const char *env = getenv("INSTINCT_BVH4_LEAF");
      int v = env ? atoi(env) : IVK_BVH4_MAX_LEAF_TRIANGLES;
      value = CLAMP(v, 1, IVK_BVH4_MAX_LEAF_TRIANGLES);
   }
   return value;
}

/* Every non-root 4-wide node has at least min(4, leaf_max + 1) children
 * (it covers more leaves than a leaf may hold, and slots are filled while a
 * binary child remains); AABB and instance leaves hold one primitive. */
static uint64_t
ivk_bvh4_max_nodes(uint64_t leaves, bool triangles)
{
   uint32_t children = triangles ? MIN2(4, ivk_bvh4_leaf_max() + 1) : 2;
   return (MAX2(leaves, 2) - 1) / (children - 1) + 2;
}

static uint64_t
ivk_bvh4_nodes_offset(uint64_t leaves, uint32_t leaf_size)
{
   return ALIGN_POT(IVK_BVH4_LEAF_OFFSET + leaves * leaf_size, sizeof(struct ivk_bvh4_node));
}

static uint64_t
ivk_node_size(uint64_t leaves, uint32_t leaf_size)
{
   if (ivk_bvh4()) {
      bool triangles = leaf_size == sizeof(struct ivk_bvh_triangle_node);
      /* the last node is followed by one node of padding: 128-byte node
       * loads at any leaf record stay inside */
      return ivk_bvh4_nodes_offset(leaves, leaf_size) +
         ivk_bvh4_max_nodes(leaves, triangles) * sizeof(struct ivk_bvh4_node);
   }
   uint64_t nodes = (MAX2(leaves, 2) - 1) * sizeof(struct ivk_bvh_box_node) + leaves * leaf_size;
   return sizeof(struct ivk_bvh_header) + util_align_npot(nodes, IVK_BVH_NODE_PREFETCH_SIZE);
}

static void
ivk_get_build_config(VkDevice device, struct vk_acceleration_structure_build_state *state)
{
   /* Honor the application's build preference. Common code selects PLOC for
    * every top-level build with more than a few instances, even when the
    * application asks for build speed or will update the structure. Those
    * builds use LBVH; trace-quality and default builds keep PLOC. Unlike
    * Morton-key LBVH, PLOC has no hard depth bound; the encoder enforces the
    * traversal stack limit for both. */
   if (state->config.internal_type != VK_INTERNAL_BUILD_TYPE_PLOC ||
       (state->build_info->flags & (VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR |
                                    VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR)))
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
   uint64_t leaves = state->leaf_node_count;
   if (ivk_split_eligible(state->build_info, leaves))
      leaves *= IVK_SBVH_BUDGET;
   return ivk_node_size(leaves, leaf_size);
}

/* Encode scratch: per internal node depth, leaf count, parent and gathered
 * slot; per leaf its encoded child ID and already-expanded bounds; repair
 * counters, then bvhstats accumulators. 4-wide only: the binary tree, the
 * collapse bookkeeping (1 KiB of level counters, 16 bytes per node) and the
 * temporary nodes. */
struct ivk_encode_scratch {
   uint64_t bin, map, temp, size;
};

static struct ivk_encode_scratch
ivk_encode_scratch_layout(uint64_t leaves, bool triangles)
{
   struct ivk_encode_scratch l = {0};
   uint64_t internal = MAX2(leaves, 2) - 1;
   l.size = internal * 20 + leaves * 28 + 12 + IVK_BVH_STATS_SCRATCH;
   if (!ivk_bvh4())
      return l;
   uint64_t nodes = ivk_bvh4_max_nodes(leaves, triangles);
   l.bin = ALIGN_POT(l.size, 16);
   l.map = ALIGN_POT(l.bin + sizeof(struct ivk_bvh_header) + internal * sizeof(struct ivk_bvh_box_node), 16);
   l.temp = l.map + 1024 + nodes * 16;
   l.size = l.temp + nodes * sizeof(struct ivk_bvh4_node);
   return l;
}

static VkDeviceSize
ivk_get_encode_scratch_size(VkDevice device, const struct vk_acceleration_structure_build_state *state)
{
   uint64_t leaves = state->leaf_node_count;
   if (ivk_split_eligible(state->build_info, leaves))
      leaves *= IVK_SBVH_BUDGET;
   return ivk_encode_scratch_layout(leaves, vk_get_as_geometry_type(state->build_info) ==
                                    VK_GEOMETRY_TYPE_TRIANGLES_KHR).size;
}

static void
ivk_write_buffer_cp(VkCommandBuffer buffer, VkDeviceAddress address, void *data, uint32_t size)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, buffer);
   struct ir_cmd copy = {.type = IR_CMD_COPY,
      .copy = {.dst = address, .size = size,
               .src_offset = ir_command_stream_alloc(cmd->stream, data, size)}};
   ivk_cmd_record(cmd, &copy);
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
   ivk_cmd_record(cmd, &fill);
}

static void
ivk_cmd_dispatch_unaligned(VkCommandBuffer buffer, uint32_t x, uint32_t y, uint32_t z)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, buffer);
   ivk_dispatch_unaligned(cmd, x, y, z);
}

/* Print INSTINCT_DEBUG=bvhstats records the device has written (all of
 * them at teardown). Applications may exit without destroying the device,
 * so records are also printed whenever a later build is recorded; a record
 * is printed again if its command buffer executes again. Caller holds
 * as_mutex or owns the device. */
static void
ivk_bvh_stats_print(struct ivk_device *device, bool all)
{
   if (device->bvh_stats_count - device->bvh_stats_printed > IVK_BVH_STATS_RECORDS)
      device->bvh_stats_printed = device->bvh_stats_count - IVK_BVH_STATS_RECORDS;
   bool contiguous = true;
   for (uint32_t i = device->bvh_stats_printed; i < device->bvh_stats_count; i++) {
      struct ivk_bvh_stats *r = (struct ivk_bvh_stats *)device->bvh_stats + i % IVK_BVH_STATS_RECORDS;
      if (r->written == 1) {
         static const char *types[] = {"triangles", "aabbs", "instances"};
         double sah_internal = (r->sah_internal[0] + ((uint64_t)r->sah_internal[1] << 32)) / IVK_BVH_STATS_SAH_SCALE;
         double sah_leaf = (r->sah_leaf[0] + ((uint64_t)r->sah_leaf[1] << 32)) / IVK_BVH_STATS_SAH_SCALE;
         fprintf(stderr, "IVK_BVH_STATS build=%u type=%s leaves=%u internal=%u ir_depth=%u%s repaired=%u"
                 " sah_internal=%.3f sah_leaf=%.3f hash=%08x%08x\n",
                 i, types[MIN2(r->geometry_type, 2)], r->leaf_count, r->internal_count, r->ir_depth,
                 r->ir_depth > IVK_MAX_BLAS_DEPTH ? "+" : "", r->repaired, sah_internal, sah_leaf,
                 r->hash[1], r->hash[0]);
         r->written = 2;
      } else if (r->written == 0 && all) {
         fprintf(stderr, "IVK_BVH_STATS build=%u not executed\n", i);
      }
      contiguous = contiguous && r->written == 2;
      if (contiguous)
         device->bvh_stats_printed = i + 1;
   }
}

/* Address of the next INSTINCT_DEBUG=bvhstats record, or 0. A re-executed
 * command buffer overwrites its records. */
static uint64_t
ivk_bvh_stats_record(struct ivk_device *device)
{
   if (!ir_debug(IR_DEBUG_BVH_STATS))
      return 0;
   uint64_t record = 0;
   simple_mtx_lock(&device->as_mutex);
   if (!device->bvh_stats) {
      void *dev = NULL;
      size_t size = IVK_BVH_STATS_RECORDS * sizeof(struct ivk_bvh_stats);
      device->bvh_stats = ir_hip_alloc_coherent(device->hip, size, &dev);
      if (device->bvh_stats) {
         memset(device->bvh_stats, 0, size);
         device->bvh_stats_device = (uintptr_t)dev;
      }
   }
   if (device->bvh_stats) {
      ivk_bvh_stats_print(device, false);
      record = device->bvh_stats_device +
               (device->bvh_stats_count++ % IVK_BVH_STATS_RECORDS) * sizeof(struct ivk_bvh_stats);
   }
   simple_mtx_unlock(&device->as_mutex);
   return record;
}

/* Collapse the repaired binary tree into the 4-wide layout (phases 16-21 of
 * ivk_bvh_encode.comp; push points at its arguments). Small trees take one
 * single-workgroup dispatch; larger ones one dispatch per level and pass:
 * each level's collapse ids are allocated by the previous dispatch. */
#define IVK_BVH4_SMALL_NODES 4096

/* Push constants of ivk_bvh_encode.comp. */
struct ivk_encode_args {
   uint64_t src, dst, header, scratch;
   uint32_t leaf_count, geometry_type, size, phase, split_primitives, canonical;
   uint64_t triangles, proxies, total, stats;
   uint64_t bin, map, temp;
   uint32_t bvh4, level, leaf_max, nodes_offset;
};

static void
ivk_encode_bvh4(VkCommandBuffer buffer, struct vk_device *device, VkPipelineLayout layout,
                struct ivk_encode_args *push)
{
   const uint32_t size = sizeof(*push);
   uint32_t saved = push->phase;
   bool triangles = push->split_primitives || push->geometry_type == VK_GEOMETRY_TYPE_TRIANGLES_KHR;
   uint64_t max_nodes = ivk_bvh4_max_nodes(push->leaf_count, triangles);
#define IVK_BVH4_DISPATCH(groups) do { \
      device->dispatch_table.CmdPushConstants(buffer, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, size, push); \
      ivk_CmdDispatchBase(buffer, 0, 0, 0, (groups), 1, 1); } while (0)
   if (max_nodes <= IVK_BVH4_SMALL_NODES) {
      push->phase = 21;
      IVK_BVH4_DISPATCH(1);
   } else {
      push->phase = 16;
      IVK_BVH4_DISPATCH(1);
      for (uint32_t pass = 17; pass <= 20; pass++) {
         if (pass == 18)
            continue;
         push->phase = pass;
         for (uint32_t i = 0; i < IVK_BVH4_MAX_LEVELS; i++) {
            push->level = pass == 19 ? IVK_BVH4_MAX_LEVELS - 1 - i : i;
            /* level l holds at most 4^l nodes */
            uint64_t nodes = push->level < 16 ? MIN2(max_nodes, UINT64_C(1) << (2 * push->level)) : max_nodes;
            IVK_BVH4_DISPATCH(DIV_ROUND_UP(nodes, 64));
         }
      }
      push->phase = 18;
      IVK_BVH4_DISPATCH(1);
   }
#undef IVK_BVH4_DISPATCH
   push->phase = saved;
}

static void
ivk_encode(VkCommandBuffer buffer, struct vk_device *device, struct vk_meta_device *meta,
           const struct vk_acceleration_structure_build_args *args,
           struct vk_acceleration_structure_build_state *states, uint32_t count,
           bool flushed_cp, bool flushed_compute)
{
   VkPipeline pipeline;
   VkPipelineLayout layout;
   struct ivk_encode_args push = {0};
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
      push.canonical = !ir_debug(IR_DEBUG_NO_BVH_CANONICAL);
      push.stats = ivk_bvh_stats_record(container_of(device, struct ivk_device, vk));
      push.leaf_count = state->leaf_node_count;
      push.geometry_type = vk_get_as_geometry_type(state->build_info);
      VK_FROM_HANDLE(ivk_cmd_buffer, cmd, buffer);
      push.split_primitives = cmd->as_split_primitives;
      push.triangles = cmd->as_split_triangles;
      push.proxies = cmd->as_split_proxies;
      push.total = cmd->as_split_total;
      push.size = push.split_primitives ? ivk_node_size(push.leaf_count, sizeof(struct ivk_bvh_triangle_node)) :
         ivk_get_as_size(vk_device_to_handle(device), state);
      if (ivk_bvh4()) {
         bool triangles = push.split_primitives || push.geometry_type == VK_GEOMETRY_TYPE_TRIANGLES_KHR;
         uint32_t leaf_size = triangles ? sizeof(struct ivk_bvh_triangle_node) :
            push.geometry_type == VK_GEOMETRY_TYPE_AABBS_KHR ? sizeof(struct ivk_bvh_aabb_node) :
            sizeof(struct ivk_bvh_instance_node);
         struct ivk_encode_scratch layout4 = ivk_encode_scratch_layout(push.leaf_count, triangles);
         push.bvh4 = 1;
         push.bin = push.scratch + layout4.bin;
         push.map = push.scratch + layout4.map;
         push.temp = push.scratch + layout4.temp;
         push.leaf_max = triangles ? ivk_bvh4_leaf_max() : 1;
         push.nodes_offset = ivk_bvh4_nodes_offset(push.leaf_count, leaf_size);
      }
      /* Phases 7-9 number the IR nodes canonically (encode is otherwise
       * deterministic given the topology); phase 0 encodes with it. */
      for (uint32_t i = push.canonical ? 0 : 3; i < 4; i++) {
         push.phase = i < 3 ? 7 + i : 0;
         device->dispatch_table.CmdPushConstants(buffer, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
         ivk_CmdDispatchBase(buffer, 0, 0, 0, DIV_ROUND_UP(MAX2(push.leaf_count, 1), 64), 1, 1);
      }
      /* Native commands execute in order on the HIP stream. The parallel
       * depth check needs every parent link published by phase 0: a workgroup
       * barrier cannot replace this dispatch-wide dependency. The serial
       * restructuring fallback completes before any subsequent AS use. */
      for (push.phase = 1; push.phase <= (push.stats ? 11 : 6); push.phase++) {
         if (push.phase >= 7 && push.phase <= 9)
            continue;
         if (push.phase == 10 && push.bvh4)
            ivk_encode_bvh4(buffer, device, layout, &push);
         device->dispatch_table.CmdPushConstants(buffer, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
         ivk_CmdDispatchBase(buffer, 0, 0, 0, DIV_ROUND_UP(MAX2(push.leaf_count, 1), 64), 1, 1);
      }
      if (push.bvh4 && !push.stats)
         ivk_encode_bvh4(buffer, device, layout, &push);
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
         .histogram = {.workgroup_size_log2 = 7, .subgroup_size_log2 = util_logbase2(ir_hip_target(device->hip)->wave_size), .block_rows = 16},
         .prefix = {.workgroup_size_log2 = 8, .subgroup_size_log2 = util_logbase2(ir_hip_target(device->hip)->wave_size)},
         .scatter = {.workgroup_size_log2 = 7, .subgroup_size_log2 = util_logbase2(ir_hip_target(device->hip)->wave_size), .block_rows = 8},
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
   device->as_args.subgroup_size = ir_hip_target(device->hip)->wave_size;
   device->vk.as_build_ops = &ivk_as_ops;
   device->vk.write_buffer_cp = ivk_write_buffer_cp;
   device->vk.flush_buffer_write_cp = ivk_flush_buffer_write_cp;
   device->vk.cmd_fill_buffer_addr = ivk_cmd_fill_buffer_addr;
   device->vk.cmd_dispatch_unaligned = ivk_cmd_dispatch_unaligned;
   return VK_SUCCESS;
}

/* INSTINCT_DEBUG=rtstats report (device teardown, and every 25th RT dispatch
 * recording since processes may exit without teardown). */
void
ivk_rt_stats_print(struct ivk_device *device)
{
   if (!device->rt_stats)
      return;
   const uint64_t *s = device->rt_stats;
   uint64_t occlusion = s[IVK_RT_STAT_RAYS_OCCLUSION];
   uint64_t rays = occlusion + s[IVK_RT_STAT_RAYS_CLOSEST];
   fprintf(stderr, "IVK_RT_STATS launches=%" PRIu64 " rays=%" PRIu64 " (occlusion %" PRIu64 ", closest %" PRIu64 ")"
           " iters/ray=%.1f box/ray=%.1f leaf/ray=%.1f instance/ray=%.2f traversal_simd=%.1f%% loop_simd=%.1f%%\n",
           s[IVK_RT_STAT_LAUNCHES], rays, occlusion, s[IVK_RT_STAT_RAYS_CLOSEST],
           rays ? (double)s[IVK_RT_STAT_ITERS] / rays : 0, rays ? (double)s[IVK_RT_STAT_BOX] / rays : 0,
           rays ? (double)s[IVK_RT_STAT_LEAF] / rays : 0, rays ? (double)s[IVK_RT_STAT_INSTANCE] / rays : 0,
           s[IVK_RT_STAT_WAVE_ITERS] ? 100.0 * s[IVK_RT_STAT_ITERS] / (64.0 * s[IVK_RT_STAT_WAVE_ITERS]) : 0,
           s[IVK_RT_STAT_LOOP_WAVE_ITERS] ? 100.0 * s[IVK_RT_STAT_LOOP_LANES] / (64.0 * s[IVK_RT_STAT_LOOP_WAVE_ITERS]) : 0);
   if (s[IVK_RT_STAT_TRAV_CALLS])
      fprintf(stderr, "IVK_RT_STATS traversal calls=%" PRIu64 " lanes/call=%.1f inline_lanes=%" PRIu64
              " wave_iters/call=%.1f lane_iters/entering_lane=%.1f\n",
              s[IVK_RT_STAT_TRAV_CALLS], (double)s[IVK_RT_STAT_TRAV_LANES] / s[IVK_RT_STAT_TRAV_CALLS],
              s[IVK_RT_STAT_INLINE_LANES], (double)s[IVK_RT_STAT_WAVE_ITERS] / s[IVK_RT_STAT_TRAV_CALLS],
              s[IVK_RT_STAT_TRAV_LANES] ? (double)s[IVK_RT_STAT_ITERS] / s[IVK_RT_STAT_TRAV_LANES] : 0);
   if (s[IVK_RT_STAT_OCC_WAVE_ITERS])
      fprintf(stderr, "IVK_RT_STATS occlusion walks: lane_iters=%" PRIu64 " wave_iters=%" PRIu64 " simd=%.1f%%\n",
              s[IVK_RT_STAT_OCC_ITERS], s[IVK_RT_STAT_OCC_WAVE_ITERS],
              100.0 * s[IVK_RT_STAT_OCC_ITERS] / (64.0 * s[IVK_RT_STAT_OCC_WAVE_ITERS]));
}

void
ivk_device_finish_accel_struct_state(struct ivk_device *device)
{
   if (device->radix_sort)
      radix_sort_vk_destroy(device->radix_sort, ivk_device_to_handle(device), &device->vk.alloc);
   if (device->rt_work_ring)
      ir_hip_free(device->hip, device->rt_work_ring);
   if (device->rt_stats) {
      ivk_rt_stats_print(device);
      ir_hip_free_pinned(device->hip, device->rt_stats);
   }
   if (device->bvh_stats) {
      ivk_bvh_stats_print(device, true);
      ir_hip_free_pinned(device->hip, device->bvh_stats);
   }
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
   uint64_t encode = ivk_encode_scratch_layout(leaves, vk_get_as_geometry_type(info) ==
                                               VK_GEOMETRY_TYPE_TRIANGLES_KHR).size;
   return sizeof(struct vk_ir_header) + 2 * requirements.keyvals_size +
      MAX3(requirements.internal_size, internal * sizeof(struct lbvh_node_info), encode) +
      leaves * leaf_size + internal * sizeof(struct vk_ir_box_node);
}

/* Keep the pre-pass after a conservative common-runtime reservation. The
 * common runtime's offsets are 32-bit; all arithmetic here is 64-bit first. */
struct ivk_split_scratch {
   uint64_t triangles, desired, prefix, proxies, scan, size;
};

static struct ivk_split_scratch
ivk_split_scratch_layout(struct ivk_device *device,
                         const VkAccelerationStructureBuildGeometryInfoKHR *info, uint64_t n)
{
   VkAccelerationStructureGeometryKHR geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_AABBS_KHR,
      .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
   };
   VkAccelerationStructureBuildGeometryInfoKHR proxy = *info;
   proxy.geometryCount = 1;
   proxy.pGeometries = &geom;
   proxy.ppGeometries = NULL;
   uint64_t offset = ivk_as_scratch_size(device, &proxy, n * IVK_SBVH_BUDGET);
   struct ivk_split_scratch layout = {0};
   if (offset == UINT64_MAX) {
      layout.size = offset;
      return layout;
   }
   offset = ALIGN_POT(offset, 8);
   layout.triangles = offset;
   offset += n * sizeof(struct vk_ir_triangle_node);
   layout.desired = offset;
   offset += n * sizeof(uint32_t);
   layout.prefix = offset;
   offset += n * sizeof(uint32_t);
   offset = ALIGN_POT(offset, 8);
   layout.proxies = offset;
   offset += n * IVK_SBVH_BUDGET * sizeof(struct ivk_sbvh_proxy);
   layout.scan = offset;
   /* Input sums and output prefixes for every recursive scan level. */
   do {
      n = DIV_ROUND_UP(n, IVK_SBVH_SCAN_SIZE);
      offset += 2 * n * sizeof(uint32_t);
   } while (n > 1);
   layout.size = offset;
   return layout;
}

struct ivk_split_args {
   uint64_t src, dst, sums, triangles, desired, prefix, proxies, total;
   uint32_t count, primitive_count, reference_count, stage;
};

static void
ivk_split_dispatch(VkCommandBuffer buffer, struct ivk_device *device, VkPipelineLayout layout,
                   struct ivk_split_args *push, uint32_t threads)
{
   device->vk.dispatch_table.CmdPushConstants(buffer, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(*push), push);
   ivk_CmdDispatchBase(buffer, 0, 0, 0, DIV_ROUND_UP(MAX2(threads, 1), 64), 1, 1);
   /* Stream dispatches are ordered, but also express the shader dependency to
    * the common meta implementation. */
   device->vk.dispatch_table.CmdPipelineBarrier(buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
      &(VkMemoryBarrier){.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT}, 0, NULL, 0, NULL);
}

static void
ivk_split_scan(VkCommandBuffer buffer, struct ivk_device *device, VkPipelineLayout layout,
               struct ivk_split_args *push, uint64_t src, uint64_t dst, uint64_t scratch, uint32_t count)
{
   uint32_t blocks = DIV_ROUND_UP(count, IVK_SBVH_SCAN_SIZE);
   push->src = src;
   push->dst = dst;
   push->sums = scratch;
   push->count = count;
   push->stage = 0;
   ivk_split_dispatch(buffer, device, layout, push, blocks);
   if (blocks > 1) {
      uint64_t parent = scratch + blocks * sizeof(uint32_t);
      ivk_split_scan(buffer, device, layout, push, scratch, parent,
                     parent + blocks * sizeof(uint32_t), blocks);
      push->src = parent;
      push->dst = dst;
      push->count = count;
      push->stage = 1;
      ivk_split_dispatch(buffer, device, layout, push, count);
   } else {
      push->total = scratch;
   }
}

static VkResult
ivk_split_prepare(VkCommandBuffer buffer, struct ivk_device *device,
                   const VkAccelerationStructureBuildGeometryInfoKHR *info,
                   const VkAccelerationStructureBuildRangeInfoKHR *ranges, uint32_t n,
                   struct ivk_split_scratch scratch)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, buffer);
   VkPipeline leaf_pipeline, pipeline;
   VkPipelineLayout leaf_layout, layout;
   VkResult result = vk_get_bvh_build_pipeline_spv(&device->vk, &device->as_meta,
      VK_META_OBJECT_KEY_DRIVER_OFFSET + 2, split_leaf_spv, sizeof(split_leaf_spv),
      sizeof(struct leaf_args), &device->as_args, 0, &leaf_pipeline, false);
   if (result == VK_SUCCESS)
      result = vk_get_bvh_build_pipeline_layout(&device->vk, &device->as_meta, sizeof(struct leaf_args), &leaf_layout);
   if (result == VK_SUCCESS)
      result = vk_get_bvh_build_pipeline_spv(&device->vk, &device->as_meta,
         VK_META_OBJECT_KEY_DRIVER_OFFSET + 3, split_spv, sizeof(split_spv),
         sizeof(struct ivk_split_args), &device->as_args, 0, &pipeline, false);
   if (result == VK_SUCCESS)
      result = vk_get_bvh_build_pipeline_layout(&device->vk, &device->as_meta, sizeof(struct ivk_split_args), &layout);
   if (result != VK_SUCCESS)
      return result;
   uint64_t base = info->scratchData.deviceAddress;
   cmd->as_split_triangles = base + scratch.triangles;
   cmd->as_split_proxies = base + scratch.proxies;
   cmd->as_split_primitives = n;
   struct leaf_args leaf = {.bvh = cmd->as_split_triangles, .ids = base + scratch.desired};
   device->vk.dispatch_table.CmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, leaf_pipeline);
   uint32_t first = 0;
   for (uint32_t i = 0; i < info->geometryCount; i++) {
      const VkAccelerationStructureGeometryKHR *geom = info->pGeometries ? info->pGeometries + i : info->ppGeometries[i];
      leaf.geom_data = vk_fill_geometry_data(info->type, first, i, geom, ranges + i);
      leaf.header = ranges[i].primitiveCount;
      device->vk.dispatch_table.CmdPushConstants(buffer, leaf_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(leaf), &leaf);
      if (ranges[i].primitiveCount)
         ivk_CmdDispatchBase(buffer, 0, 0, 0, DIV_ROUND_UP(ranges[i].primitiveCount, 64), 1, 1);
      first += ranges[i].primitiveCount;
   }
   device->vk.dispatch_table.CmdPipelineBarrier(buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
      &(VkMemoryBarrier){.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT}, 0, NULL, 0, NULL);
   device->vk.dispatch_table.CmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   struct ivk_split_args push = {
      .triangles = cmd->as_split_triangles, .desired = base + scratch.desired,
      .prefix = base + scratch.prefix, .proxies = cmd->as_split_proxies,
      .primitive_count = n, .reference_count = n * IVK_SBVH_BUDGET,
   };
   ivk_split_scan(buffer, device, layout, &push, push.desired, push.prefix, base + scratch.scan, n);
   push.count = n;
   push.stage = 2;
   ivk_split_dispatch(buffer, device, layout, &push, n);
   ivk_split_scan(buffer, device, layout, &push, push.desired, push.prefix, base + scratch.scan, n);
   cmd->as_split_total = push.total;
   push.stage = 3;
   ivk_split_dispatch(buffer, device, layout, &push, push.reference_count);
   push.stage = 4;
   ivk_split_dispatch(buffer, device, layout, &push, n);
   return VK_SUCCESS;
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
   if (ivk_split_eligible(info, leaves)) {
      struct ivk_split_scratch split = ivk_split_scratch_layout(device, info, leaves);
      sizes->accelerationStructureSize = ivk_node_size(leaves * IVK_SBVH_BUDGET, sizeof(struct ivk_bvh_triangle_node));
      sizes->buildScratchSize = sizes->updateScratchSize = split.size;
      return;
   }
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
   struct vk_shader *shader = cmd->shaders[MESA_SHADER_COMPUTE];
   struct ir_descriptor_root root = cmd->descriptors[1].root;
   bool saved_meta = cmd->meta_dispatch;
   cmd->meta_dispatch = true;
   uint32_t unsplit_first = 0;
   for (uint32_t i = 0; i < count; i++) {
      uint64_t leaves = 0;
      for (uint32_t j = 0; j < infos[i].geometryCount; j++) leaves += ranges[i][j].primitiveCount;
      bool split = ivk_split_eligible(infos + i, leaves);
      struct ivk_split_scratch scratch = {0};
      uint64_t size;
      if (split) {
         scratch = ivk_split_scratch_layout(device, infos + i, leaves);
         size = scratch.size;
      } else {
         size = ivk_as_scratch_size(device, infos + i, leaves);
      }
      if (size > UINT32_MAX) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         break;
      }
      if (!split)
         continue;
      cmd->as_split_primitives = 0;
      if (i > unsplit_first)
         vk_cmd_build_acceleration_structures(buffer, &device->vk, &device->as_meta,
            i - unsplit_first, infos + unsplit_first, ranges + unsplit_first, &device->as_args);
      unsplit_first = i + 1;
      if (split) {
         result = ivk_split_prepare(buffer, device, infos + i, ranges[i], leaves, scratch);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmd->vk, result);
            break;
         }
         VkAccelerationStructureGeometryKHR geom = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
            .geometryType = VK_GEOMETRY_TYPE_AABBS_KHR,
            .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
            .geometry.aabbs = {
               .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR,
               .data.deviceAddress = cmd->as_split_proxies,
               .stride = sizeof(struct ivk_sbvh_proxy),
            },
         };
         VkAccelerationStructureBuildGeometryInfoKHR proxy = infos[i];
         proxy.geometryCount = 1;
         proxy.pGeometries = &geom;
         proxy.ppGeometries = NULL;
         VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = leaves * IVK_SBVH_BUDGET};
         const VkAccelerationStructureBuildRangeInfoKHR *range_ptr = &range;
         vk_cmd_build_acceleration_structures(buffer, &device->vk, &device->as_meta, 1, &proxy, &range_ptr, &device->as_args);
      }
   }
   cmd->as_split_primitives = 0;
   if (!vk_command_buffer_has_error(&cmd->vk) && count > unsplit_first)
      vk_cmd_build_acceleration_structures(buffer, &device->vk, &device->as_meta,
         count - unsplit_first, infos + unsplit_first, ranges + unsplit_first, &device->as_args);
   cmd->meta_dispatch = saved_meta;
   cmd->shaders[MESA_SHADER_COMPUTE] = shader;
   cmd->descriptors[1].root = root;
}

static const uint32_t copy_spv[] = {
#include "ivk_bvh_copy.spv.h"
};

/* byte 11: node format (1 binary, 2 4-wide) */
static uint8_t ivk_as_compat[VK_UUID_SIZE] = {'I','n','s','t','i','n','c','t','B','V','H',1,0,0,0,0};

static const uint8_t *
ivk_as_compat_uuid(void)
{
   ivk_as_compat[11] = ivk_bvh4() ? 2 : 1;
   return ivk_as_compat;
}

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
   memcpy(push.compat, ivk_as_compat_uuid(), 16);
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
   bool saved_meta = cmd->meta_dispatch;
   cmd->meta_dispatch = true;
   device->vk.dispatch_table.CmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   device->vk.dispatch_table.CmdPushConstants(buffer, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
   ivk_CmdDispatchBase(buffer, 0, 0, 0, 64, 1, 1);
   cmd->meta_dispatch = saved_meta;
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
                     !memcmp(version->pVersionData + 16, ivk_as_compat_uuid(), 16);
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
