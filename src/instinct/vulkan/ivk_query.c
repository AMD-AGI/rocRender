/* SPDX-License-Identifier: MIT */
#include "ivk_cmd_buffer.h"
#include "ivk_memory.h"
#include "ivk_entrypoints.h"
#include "vk_query_pool.h"
#include "util/os_time.h"
#include <stdatomic.h>

struct ivk_query_pool {
   struct vk_query_pool vk;
   _Atomic uint64_t *host;
   ir_address address;
   uint32_t record_bytes, statistics_mask;
};
VK_DEFINE_NONDISP_HANDLE_CASTS(ivk_query_pool, vk.base, VkQueryPool, VK_OBJECT_TYPE_QUERY_POOL)

VKAPI_ATTR VkResult VKAPI_CALL
ivk_CreateQueryPool(VkDevice _device, const VkQueryPoolCreateInfo *pInfo,
                    const VkAllocationCallbacks *pAllocator, VkQueryPool *pPool)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   *pPool = VK_NULL_HANDLE;
   if (pInfo->queryType != VK_QUERY_TYPE_TIMESTAMP && pInfo->queryType != VK_QUERY_TYPE_OCCLUSION &&
       pInfo->queryType != VK_QUERY_TYPE_PIPELINE_STATISTICS &&
       pInfo->queryType != VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT &&
       pInfo->queryType != VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT &&
       pInfo->queryType != VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR &&
       pInfo->queryType != VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR)
      return VK_ERROR_FEATURE_NOT_PRESENT;
   struct ivk_query_pool *pool = vk_query_pool_create(&device->vk, pInfo, pAllocator, sizeof(*pool));
   if (!pool)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   pool->record_bytes = pInfo->queryType == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT ? 24 : 16;
   if (pInfo->queryType == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
      pool->statistics_mask = pInfo->pipelineStatistics;
      pool->record_bytes = (util_bitcount(pool->statistics_mask) + 1) * 8;
   }
   void *address = NULL;
   pool->host = ir_hip_alloc_coherent(device->hip, (uint64_t)pInfo->queryCount * pool->record_bytes, &address);
   if (!pool->host) {
      vk_query_pool_destroy(&device->vk, pAllocator, &pool->vk);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }
   memset(pool->host, 0, (uint64_t)pInfo->queryCount * pool->record_bytes);
   pool->address = (uintptr_t)address;
   *pPool = ivk_query_pool_to_handle(pool);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ivk_DestroyQueryPool(VkDevice _device, VkQueryPool _pool, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   VK_FROM_HANDLE(ivk_query_pool, pool, _pool);
   if (!pool)
      return;
   ir_hip_free_pinned_complete(device->hip, pool->host);
   vk_query_pool_destroy(&device->vk, pAllocator, &pool->vk);
}

VKAPI_ATTR void VKAPI_CALL
ivk_ResetQueryPool(VkDevice device, VkQueryPool _pool, uint32_t first, uint32_t count)
{
   VK_FROM_HANDLE(ivk_query_pool, pool, _pool);
   for (unsigned i = first; i < first + count; i++) {
      unsigned words = pool->record_bytes / 8;
      for (unsigned w = 0; w < words; w++)
         atomic_store_explicit(&pool->host[i * words + w], 0,
                               w == words - 1 ? memory_order_release : memory_order_relaxed);
   }
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdResetQueryPool(VkCommandBuffer commandBuffer, VkQueryPool _pool, uint32_t first, uint32_t count)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_query_pool, pool, _pool);
   struct ir_cmd reset = {.type = IR_CMD_FILL,
                         .fill = {.dst = pool->address + first * (uint64_t)pool->record_bytes, .size = count * (uint64_t)pool->record_bytes}};
   if (!ir_command_stream_record(cmd->stream, &reset))
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
}

/* Recorded addresses stay valid across slab growth and command-buffer replay.
 * The single graphics queue orders submissions using these device counters. */
static ir_address
ivk_query_alloc_counter(struct ivk_cmd_buffer *cmd, unsigned count)
{
   uint64_t bytes = count * 16ull;
   struct ivk_query_slab *slab = cmd->query_slabs;
   while (slab && bytes > slab->size - slab->used)
      slab = slab->next;
   if (!slab) {
      slab = vk_zalloc(&cmd->vk.pool->alloc, sizeof(*slab), 8,
                       VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!slab) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return 0;
      }
      struct ivk_device *device = container_of(cmd->vk.base.device, struct ivk_device, vk);
      slab->size = MAX2(bytes, 4096);
      slab->device = ir_hip_alloc(device->hip, slab->size);
      if (!slab->device) {
         vk_free(&cmd->vk.pool->alloc, slab);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return 0;
      }
      slab->next = cmd->query_slabs;
      cmd->query_slabs = slab;
   }
   ir_address address = (uintptr_t)slab->device + slab->used;
   slab->used += bytes;
   return address;
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdBeginQuery(VkCommandBuffer commandBuffer, VkQueryPool _pool, uint32_t index,
                  VkQueryControlFlags flags)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_query_pool, pool, _pool);
   if (pool->vk.query_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT ||
       pool->vk.query_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT) {
      ivk_CmdBeginQueryIndexedEXT(commandBuffer, _pool, index, flags, 0);
      return;
   }
   unsigned count = MAX2(util_bitcount(cmd->rendering.view_mask), 1);
   if (pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
      /* Eleven fixed bit-order counters; pack only enabled bits at end. */
      cmd->statistics_counter = ivk_query_alloc_counter(cmd, count * 6);
      if (!cmd->statistics_counter) return;
      struct ir_cmd reset = {.type = IR_CMD_FILL, .fill = {
         .dst = cmd->statistics_counter, .size = count * 88ull,
      }};
      if (!ir_command_stream_record(cmd->stream, &reset))
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   cmd->occlusion_counter = ivk_query_alloc_counter(cmd, count);
   if (!cmd->occlusion_counter)
      return;
   struct ir_cmd begin = {.type = IR_CMD_QUERY, .query = {
      .op = IR_QUERY_BEGIN,
      .type = flags & VK_QUERY_CONTROL_PRECISE_BIT ? IR_QUERY_OCCLUSION_PRECISE : IR_QUERY_OCCLUSION_BOOLEAN,
      .counter = cmd->occlusion_counter, .count = count,
   }};
   if (!ir_command_stream_record(cmd->stream, &begin))
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdEndQuery(VkCommandBuffer commandBuffer, VkQueryPool _pool, uint32_t index)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_query_pool, pool, _pool);
   if (pool->vk.query_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT ||
       pool->vk.query_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT) {
      ivk_CmdEndQueryIndexedEXT(commandBuffer, _pool, index, 0);
      return;
   }
   if (pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
      unsigned views = MAX2(util_bitcount(cmd->rendering.view_mask), 1);
      for (unsigned view = 0; view < views; view++) {
         ir_address dst = pool->address + (index + view) * (uint64_t)pool->record_bytes;
         unsigned value = 0;
         u_foreach_bit(bit, pool->statistics_mask) {
            struct ir_cmd copy = {.type = IR_CMD_COPY, .copy = {
               .src = cmd->statistics_counter + view * 88ull + bit * 8ull,
               .dst = dst + value++ * 8ull, .size = 8,
            }};
            if (!ir_command_stream_record(cmd->stream, &copy))
               vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
         struct ir_cmd end = {.type = IR_CMD_QUERY, .query = {
            .op = IR_QUERY_END, .counter = dst,
            .availability = dst + pool->record_bytes - 8,
         }};
         if (!ir_command_stream_record(cmd->stream, &end))
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      cmd->statistics_counter = 0;
      return;
   }
   struct ir_cmd end = {.type = IR_CMD_QUERY, .query = {
      .op = IR_QUERY_END, .type = IR_QUERY_OCCLUSION_PRECISE,
      .counter = pool->address + index * 16ull,
   }};
   unsigned count = MAX2(util_bitcount(cmd->rendering.view_mask), 1);
   for (unsigned i = 0; i < count; i++) {
      end.query.counter = pool->address + (index + i) * 16ull;
      struct ir_cmd copy = {.type = IR_CMD_COPY, .copy = {
         .src = cmd->occlusion_counter + i * 16ull,
         .dst = end.query.counter, .size = 8,
      }};
      /* Publish the result before the pool's availability word. */
      if (!ir_command_stream_record(cmd->stream, &copy) ||
          !ir_command_stream_record(cmd->stream, &end))
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   cmd->occlusion_counter = 0;
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdWriteTimestamp2(VkCommandBuffer commandBuffer, VkPipelineStageFlags2 stage, VkQueryPool _pool, uint32_t index)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_query_pool, pool, _pool);
   struct ir_cmd timestamp = {.type = IR_CMD_TIMESTAMP,
                             .query = {.type = IR_QUERY_TIMESTAMP, .counter = pool->address + index * 16ull}};
   unsigned count = MAX2(util_bitcount(cmd->rendering.view_mask), 1);
   for (unsigned i = 0; i < count; i++) {
      timestamp.query.counter = pool->address + (index + i) * 16ull;
      if (i) {
         struct ir_cmd zero = {.type = IR_CMD_QUERY, .query = {
            .op = IR_QUERY_BEGIN, .counter = timestamp.query.counter, .count = 1,
         }};
         struct ir_cmd available = {.type = IR_CMD_QUERY, .query = {
            .op = IR_QUERY_END, .counter = timestamp.query.counter,
         }};
         if (!ir_command_stream_record(cmd->stream, &zero) ||
             !ir_command_stream_record(cmd->stream, &available))
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      } else if (!ir_command_stream_record(cmd->stream, &timestamp))
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
}

static unsigned
ivk_query_flags(VkQueryResultFlags flags)
{
   return ((flags & VK_QUERY_RESULT_64_BIT) ? IR_QUERY_RESULT_64_BIT : 0) |
          ((flags & VK_QUERY_RESULT_PARTIAL_BIT) ? IR_QUERY_RESULT_PARTIAL_BIT : 0) |
          ((flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) ? IR_QUERY_RESULT_WITH_AVAILABILITY_BIT : 0) |
          ((flags & VK_QUERY_RESULT_WAIT_BIT) ? IR_QUERY_RESULT_WAIT_BIT : 0);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdCopyQueryPoolResults(VkCommandBuffer commandBuffer, VkQueryPool _pool, uint32_t first, uint32_t count,
                            VkBuffer _buffer, VkDeviceSize offset, VkDeviceSize stride, VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_query_pool, pool, _pool);
   VK_FROM_HANDLE(ivk_buffer, buffer, _buffer);
   struct ir_cmd copy = {.type = IR_CMD_QUERY, .query = {
      .op = IR_QUERY_COPY_RESULTS, .type = IR_QUERY_TIMESTAMP, .counter = pool->address + first * (uint64_t)pool->record_bytes,
      .source_stride = pool->record_bytes,
      .value_count = pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS ? util_bitcount(pool->statistics_mask) : 0,
      .second_offset = pool->vk.query_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT ? 8 : 0,
      .availability_offset = pool->record_bytes - 8,
      .result = buffer->vk.device_address + offset, .count = count, .stride = stride,
      .result_flags = ivk_query_flags(flags),
   }};
   if (!ir_command_stream_record(cmd->stream, &copy))
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_GetQueryPoolResults(VkDevice _device, VkQueryPool _pool, uint32_t first, uint32_t count,
                        size_t dataSize, void *pData, VkDeviceSize stride, VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   VK_FROM_HANDLE(ivk_query_pool, pool, _pool);
   VkResult result = VK_SUCCESS;
   unsigned bytes = flags & VK_QUERY_RESULT_64_BIT ? 8 : 4;
   for (unsigned i = 0; i < count; i++) {
      unsigned values = pool->record_bytes / 8 - 1;
      _Atomic uint64_t *query = &pool->host[(first + i) * (pool->record_bytes / 8)];
      uint64_t available = atomic_load_explicit(query + values, memory_order_acquire);
      while (!available && (flags & VK_QUERY_RESULT_WAIT_BIT)) {
         if (ir_hip_poll_reset(device->hip)) {
            ivk_device_report_lost(device, "ivk_GetQueryPoolResults", "wait for query availability");
            return VK_ERROR_DEVICE_LOST;
         }
         os_time_sleep(50);
         available = atomic_load_explicit(query + values, memory_order_acquire);
      }
      uint64_t offset = i * stride;
      if (offset > dataSize || bytes * values > dataSize - offset)
         break;
      if (available || (flags & VK_QUERY_RESULT_PARTIAL_BIT)) {
         for (unsigned v = 0; v < values; v++) {
            uint64_t value = atomic_load_explicit(query + v, memory_order_relaxed);
            memcpy((uint8_t *)pData + offset + v * bytes, &value, bytes);
         }
      } else {
         result = VK_NOT_READY;
      }
      if ((flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) && bytes * (values + 1) <= dataSize - offset)
         memcpy((uint8_t *)pData + offset + bytes * values, &available, bytes);
   }
   if (ir_hip_device_reset(device->hip)) {
      ivk_device_report_lost(device, "ivk_GetQueryPoolResults", "query result device reset");
      return VK_ERROR_DEVICE_LOST;
   }
   return result;
}

void
ivk_write_as_query(struct ivk_cmd_buffer *cmd, VkQueryPool handle, uint32_t index,
                   uint64_t source)
{
   VK_FROM_HANDLE(ivk_query_pool, pool, handle);
   struct ir_cmd copy = {.type = IR_CMD_COPY, .copy = {.src = source, .dst = pool->address + index * 16ull, .size = 4}};
   uint64_t one = 1;
   struct ir_cmd available = {.type = IR_CMD_COPY, .copy = {.dst = pool->address + index * 16ull + 8, .size = 8,
      .src_offset = ir_command_stream_alloc(cmd->stream, &one, sizeof(one))}};
   if (!ir_command_stream_record(cmd->stream, &copy) || !ir_command_stream_record(cmd->stream, &available))
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdBeginQueryIndexedEXT(VkCommandBuffer commandBuffer, VkQueryPool _pool,
                           uint32_t query, VkQueryControlFlags flags, uint32_t index)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_query_pool, pool, _pool);
   if (pool->vk.query_type == VK_QUERY_TYPE_OCCLUSION) {
      ivk_CmdBeginQuery(commandBuffer, _pool, query, flags);
      return;
   }
   if (pool->vk.query_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT &&
       !ivk_cmd_buffer_ensure_xfb_counters(cmd))
      return;
   ir_address address = pool->address + query * (uint64_t)pool->record_bytes;
   struct ir_cmd reset = {.type = IR_CMD_FILL, .fill = {.dst = address, .size = pool->record_bytes}};
   if (!ir_command_stream_record(cmd->stream, &reset))
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   if (pool->vk.query_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT) {
      cmd->xfb_written[index] = address;
      cmd->xfb_needed[index] = address + 8;
   } else {
      /* The existing setup counter ABI is a four-wide stream block. Each
       * indexed query owns one lane; ending it copies that lane to its pool. */
      reset.fill.dst = cmd->xfb_counters + 32 + index * 8;
      reset.fill.size = 8;
      if (!ir_command_stream_record(cmd->stream, &reset))
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      cmd->generated_queries[index] = address;
   }
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdEndQueryIndexedEXT(VkCommandBuffer commandBuffer, VkQueryPool _pool,
                         uint32_t query, uint32_t index)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_query_pool, pool, _pool);
   if (pool->vk.query_type == VK_QUERY_TYPE_OCCLUSION) {
      ivk_CmdEndQuery(commandBuffer, _pool, query);
      return;
   }
   if (pool->vk.query_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT) {
      struct ir_cmd copy = {.type = IR_CMD_COPY, .copy = {
         .src = cmd->xfb_counters + 32 + index * 8,
         .dst = pool->address + query * (uint64_t)pool->record_bytes, .size = 8}};
      if (!ir_command_stream_record(cmd->stream, &copy))
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   struct ir_cmd end = {.type = IR_CMD_QUERY, .query = {
      .op = IR_QUERY_END, .counter = pool->address + query * (uint64_t)pool->record_bytes,
      .availability = pool->address + (query + 1) * (uint64_t)pool->record_bytes - 8,
   }};
   if (!ir_command_stream_record(cmd->stream, &end))
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   if (pool->vk.query_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT) {
      cmd->xfb_written[index] = cmd->xfb_needed[index] = 0;
   } else {
      cmd->generated_queries[index] = 0;
   }
}
