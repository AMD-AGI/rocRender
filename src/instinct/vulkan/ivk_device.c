/* SPDX-License-Identifier: MIT */
#define MESA_LOG_TAG "instinct"
#include "ivk_private.h"
#include "util/log.h"
#include "ivk_entrypoints.h"
#include "ivk_sync.h"
#include "ivk_cmd_buffer.h"
#include "ivk_shader.h"
#include "ir_debug.h"
#include <inttypes.h>
#include <stdio.h>
#include "ivk_acceleration_structure.h"
#include "vk_pipeline_cache.h"
#include "vk_common_entrypoints.h"
#include "nir_builder.h"
#include "vulkan/wsi/wsi_common_entrypoints.h"

void
ivk_device_report_lost(struct ivk_device *device, const char *where, const char *reason)
{
   if (atomic_exchange_explicit(&device->lost_reported, true, memory_order_relaxed))
      return;
   struct ir_hip *hip = device->hip;
   for (unsigned i = 0; i < ARRAY_SIZE(device->queues); i++) {
      if (device->has_queue[i]) {
         for (unsigned l = 1; l < device->queues[i].lanes; l++)
            if (ir_hip_device_reset(device->queues[i].lane_hip[l])) {
               hip = device->queues[i].lane_hip[l];
               goto report;
            }
      }
      if (device->has_queue[i] && ir_hip_device_reset(device->queues[i].hip)) {
         hip = device->queues[i].hip;
         break;
      }
   }
report:
   if (ir_hip_device_reset(hip))
      mesa_loge("device lost: %s (%s; HIP device reset, HIP status %d)",
                where, reason, ir_hip_device_reset_status(hip));
   else
      mesa_loge("device lost: %s (%s)", where, reason);
}

static void
ivk_submission_unlock(void *hip)
{
   simple_mtx_unlock(ir_hip_submission_mutex(hip));
}

static void
ivk_submission_lock(void *hip)
{
   simple_mtx_lock(ir_hip_submission_mutex(hip));
}

/* Logs whether this submit's memory accesses are provably disjoint from the
 * previous submit's on the same queue. Diagnostics only; sync is not considered. */
static void
ivk_queue_log_hazards(struct ivk_queue *queue, const struct vk_queue_submit *submit)
{
   struct ivk_hazard_builder builder = {0};
   for (unsigned i = 0; i < submit->command_buffer_count; i++) {
      struct ivk_cmd_buffer *cmd = container_of(submit->command_buffers[i], struct ivk_cmd_buffer, vk);
      if (!cmd->summary)
         ivk_hazard_builder_set_unknown(&builder, cmd->hazard.unknown ? cmd->hazard.unknown : "recording error");
      ivk_hazard_builder_merge(&builder, cmd->summary);
   }
   struct ivk_hazard *summary = ivk_hazard_builder_seal(&builder);
   char unknown[96];
   snprintf(unknown, sizeof(unknown), "unknown: %s", builder.unknown ? builder.unknown : "");
   const char *verdict = !summary ? unknown : !queue->hazard_prev ? "previous unknown" :
                         ivk_hazard_disjoint(summary, queue->hazard_prev) ? "disjoint" : "conflict";
   mesa_logi("hazard: submit %"PRIu64" cbs=%u waits=%u signals=%u W=%u R=%u -> %s",
             queue->hazard_submits++, submit->command_buffer_count, submit->wait_count,
             submit->signal_count, summary ? summary->n_w : 0, summary ? summary->n_r : 0, verdict);
   ivk_hazard_unref(queue->hazard_prev);
   queue->hazard_prev = summary;
   ivk_hazard_builder_finish(&builder);
}

static void
ivk_queue_batch_clear(struct ivk_queue *queue)
{
   for (unsigned i = 0; i < queue->batch_count; i++)
      ivk_hazard_unref(queue->batch[i]);
   queue->batch_count = 0;
}

/* A submit may be deferred only while more submits are queued behind it (so
 * deferred work never waits for the application), when it has no waits or
 * signals (so nothing observable covers it), and when its summary is known and
 * disjoint from every deferred one (so batched emission may reorder them).
 * Returns the submit's summary with a reference, or NULL to execute now. */
static struct ivk_hazard *
ivk_queue_batch_candidate(struct ivk_queue *queue, const struct vk_queue_submit *submit,
                          const char **why)
{
   *why = !queue->batch_max ? "nobatch" : submit->wait_count || submit->signal_count ? "sync" :
          !submit->command_buffer_count || vk_queue_submit_has_bind(submit) ||
          submit->perf_pass_index ? "no draws" : NULL;
   if (*why)
      return NULL;
   mtx_lock(&queue->vk.submit.mutex);
   bool queued = queue->vk.submit.submits.next->next != &queue->vk.submit.submits;
   mtx_unlock(&queue->vk.submit.mutex);
   if (!queued) {
      *why = "queue empty";
      return NULL;
   }
   *why = "unknown summary";
   struct ivk_hazard_builder builder = {0};
   for (unsigned i = 0; i < submit->command_buffer_count; i++) {
      struct ivk_cmd_buffer *cmd = container_of(submit->command_buffers[i], struct ivk_cmd_buffer, vk);
      ivk_hazard_builder_merge(&builder, cmd->summary);
   }
   struct ivk_hazard *summary = ivk_hazard_builder_seal(&builder);
   ivk_hazard_builder_finish(&builder);
   return summary;
}

/* Lane invariant: before preparing ANY submit on lane a, all earlier work
 * on every other lane is either proven disjoint or covered by an event wait
 * on a. History includes ALL emitted batches, not just the latest batch, and
 * survives rotations until every destination has joined its generation.
 * Unknown/sync submits join all lanes on lane 0 and are remembered as unknown:
 * subsequent work must follow their completion (no lane1_follow special case).
 * covered is the dependency snapshot actually covered by the recorded event;
 * seen includes waits queued after that event, which cannot yet be propagated.
 * Bounded history exhaustion forces joins; no potentially live range is lost.
 * Each executor owns a separate frame ring and arena, recycled by its own fence.
 */
static struct ir_hip *
ivk_lane_hip(struct ivk_queue *queue, unsigned l)
{
   return l ? queue->lane_hip[l] : queue->hip;
}

static struct ir_submission *
ivk_lane_submission(struct ivk_queue *queue, unsigned l)
{
   return l ? queue->lane_submission[l] : queue->submission;
}

static bool ivk_lane_join(struct ivk_queue *queue, unsigned to, unsigned from);

static bool
ivk_lane_open(struct ivk_queue *queue)
{
   unsigned l = queue->lanes;
   if (l >= queue->lane_limit)
      return false;
   queue->lane_hip[l] = ir_hip_create_device_priority(queue->lane_ordinal, queue->lane_priority);
   if (!queue->lane_hip[l])
      return false;
   simple_mtx_lock(ir_hip_submission_mutex(queue->lane_hip[l]));
   bool ready = ir_hip_prepare_transfers(queue->lane_hip[l]);
   simple_mtx_unlock(ir_hip_submission_mutex(queue->lane_hip[l]));
   if (ready)
      queue->lane_exec[l] = ir_exec_device_create(queue->lane_hip[l]);
   if (queue->lane_exec[l]) {
      ir_exec_device_enable_bc(queue->lane_exec[l]);
      queue->lane_submission[l] = ir_submission_create(queue->lane_exec[l]);
   }
   if (!queue->lane_submission[l]) {
      ir_exec_device_destroy(queue->lane_exec[l]);
      ir_hip_destroy(queue->lane_hip[l]);
      queue->lane_exec[l] = NULL;
      queue->lane_hip[l] = NULL;
      queue->lane_limit = queue->lanes;
      return false;
   }
   if (!ir_debug(IR_DEBUG_NO_LANE_RING_CAP))
      ir_submission_set_frame_limit(queue->lane_submission[l], 2 * queue->batch_max + 2);
   queue->lanes++;
   /* History retired before this destination existed cannot prove disjointness
    * for it. Join every existing source once before admitting its first work;
    * later submissions use the normal per-destination history tracker. */
   for (unsigned from = 0; from < l; from++)
      if (!ivk_lane_join(queue, l, from)) {
         vk_queue_set_lost(&queue->vk, "initial lane join failed");
         return false;
      }
   return true;
}


static bool
ivk_lane_join(struct ivk_queue *queue, unsigned to, unsigned from)
{
   if (to == from || queue->seen[to][from] == queue->generation[from])
      return true;
   struct ir_hip *source = ivk_lane_hip(queue, from);
   simple_mtx_lock(ir_hip_submission_mutex(source));
   struct ir_hip_event *event = ir_submission_event(ivk_lane_submission(queue, from));
   ir_hip_event_reference(event);
   simple_mtx_unlock(ir_hip_submission_mutex(source));
   struct ir_hip *target = ivk_lane_hip(queue, to);
   simple_mtx_lock(ir_hip_submission_mutex(target));
   /* A completed source requires no queued wait. Propagate exactly the
    * dependency snapshot of this event, not later unrecorded stream waits. */
   bool completed = event && !ir_hip_device_reset(source) && ir_hip_event_ready(event);
   bool ok = event && (completed || ir_hip_event_queue_wait(target, event));
   simple_mtx_unlock(ir_hip_submission_mutex(target));
   ir_hip_event_destroy(event);
   if (ok) {
      for (unsigned l = 0; l < queue->lanes; l++)
         queue->seen[to][l] = MAX2(queue->seen[to][l], queue->covered[from][l]);
      if (!completed) {
         queue->lane_joins++;
         if (ir_debug(IR_DEBUG_HAZARDS))
            mesa_logi("lanes: join %u <- %u generation=%"PRIu64, to, from, queue->generation[from]);
      }
   }
   return ok;
}

static void
ivk_lanes_retire(struct ivk_queue *queue, unsigned from)
{
   /* The latest event covers every older emission on this FIFO stream.
    * Observing completion retires its entire history even if no other lane
    * has joined it. Never infer completion from a missing/failed event. */
   if (queue->inflight_count[from]) {
      struct ir_hip *hip = ivk_lane_hip(queue, from);
      simple_mtx_lock(ir_hip_submission_mutex(hip));
      struct ir_hip_event *event = ir_submission_event(ivk_lane_submission(queue, from));
      bool completed = event && !ir_hip_device_reset(hip) && ir_hip_event_ready(event);
      simple_mtx_unlock(ir_hip_submission_mutex(hip));
      if (completed) {
         if (ir_debug(IR_DEBUG_HAZARDS))
            mesa_logi("lanes: completed lane=%u generation=%"PRIu64, from, queue->generation[from]);
         for (unsigned to = 0; to < queue->lanes; to++)
            queue->seen[to][from] = queue->generation[from];
      }
   }
   unsigned keep = 0;
   for (unsigned i = 0; i < queue->inflight_count[from]; i++) {
      bool ordered = true;
      for (unsigned to = 0; to < queue->lanes; to++)
         ordered &= to == from || queue->seen[to][from] >= queue->inflight_generation[from][i];
      if (ordered) {
         ivk_hazard_unref(queue->inflight[from][i]);
      } else {
         queue->inflight[from][keep] = queue->inflight[from][i];
         queue->inflight_generation[from][keep++] = queue->inflight_generation[from][i];
      }
   }
   queue->inflight_count[from] = keep;
}

static void
ivk_queue_other_clear(struct ivk_queue *queue)
{
   for (unsigned l = 0; l < queue->lanes; l++) {
      for (unsigned i = 0; i < queue->inflight_count[l]; i++)
         ivk_hazard_unref(queue->inflight[l][i]);
      queue->inflight_count[l] = 0;
   }
}

/* Called only after a successful emission recorded a completion event. */
static bool
ivk_lanes_remember(struct ivk_queue *queue, unsigned a, bool unknown)
{
   queue->generation[a]++;
   queue->seen[a][a] = queue->generation[a];
   memcpy(queue->covered[a], queue->seen[a], sizeof(queue->covered[a]));
   ivk_lanes_retire(queue, a);
   unsigned count = unknown ? 1 : queue->batch_count;
   if (queue->inflight_count[a] + count > ARRAY_SIZE(queue->inflight[a])) {
      for (unsigned l = 0; l < queue->lanes; l++)
         if (!ivk_lane_join(queue, l, a))
            return false;
      ivk_lanes_retire(queue, a);
   }
   for (unsigned i = 0; i < count; i++) {
      unsigned n = queue->inflight_count[a]++;
      queue->inflight[a][n] = unknown ? NULL : ivk_hazard_ref(queue->batch[i]);
      queue->inflight_generation[a][n] = queue->generation[a];
   }
   queue->lane_submits[a] += unknown ? 1 : queue->batch_count;
   if (ir_debug(IR_DEBUG_HAZARDS))
      mesa_logi("lanes: emitted lane=%u submits=%u generation=%"PRIu64,
                a, count, queue->generation[a]);
   ivk_queue_batch_clear(queue);
   return true;
}

static bool
ivk_lanes_flush(struct ivk_queue *queue, bool rotate)
{
   unsigned a = queue->active;
   struct ir_hip *hip = ivk_lane_hip(queue, a);
   simple_mtx_lock(ir_hip_submission_mutex(hip));
   bool deferred = ir_submission_deferred(ivk_lane_submission(queue, a));
   /* Observe the prior batch BEFORE emitting this one. Two real deferred
    * emissions overlap only if its checkpoint is still pending; submit queue
    * depth, hypothetical future summaries and launch grids are not proxies. */
   bool overlap = queue->lanes_adaptive && !queue->lanes_activated && deferred &&
                  queue->adaptive_batch_event && !ir_hip_device_reset(hip) &&
                  !ir_hip_event_ready(queue->adaptive_batch_event);
   /* Activation requires independent emitted batches; dependencies on older
    * lane-zero work are conservatively included until completion retires it. */
   for (unsigned i = 0; overlap && i < queue->batch_count; i++)
      for (unsigned j = 0; overlap && j < queue->inflight_count[a]; j++)
         overlap = ivk_hazard_disjoint(queue->batch[i], queue->inflight[a][j]);
   bool ok = ir_submission_flush(ivk_lane_submission(queue, a));
   simple_mtx_unlock(ir_hip_submission_mutex(hip));
   if (ok && deferred) {
      queue->lane_batches[a]++;
      if (queue->lanes_adaptive && !queue->lanes_activated) {
         ir_hip_event_destroy(queue->adaptive_batch_event);
         queue->adaptive_batch_event = ir_submission_event(ivk_lane_submission(queue, a));
         ir_hip_event_reference(queue->adaptive_batch_event);
         queue->lanes_activated = overlap;
      }
      ok = ivk_lanes_remember(queue, a, false);
      if (ok && rotate) {
         bool use_other = !queue->lanes_adaptive || queue->lanes_activated;
         if (use_other && queue->lanes_adaptive && queue->lanes < queue->lane_limit)
            ivk_lane_open(queue);
         queue->active = use_other ? (a + 1) % queue->lanes : 0;
         if (ir_debug(IR_DEBUG_HAZARDS))
            mesa_logi("lanes: lanes=%u adaptive=%u activated=%u",
                      queue->lanes, queue->lanes_adaptive, queue->lanes_activated);
      }
   } else if (ok) {
      ivk_queue_batch_clear(queue);
   }
   return ok;
}

static bool
ivk_queue_submit_lanes(struct ivk_queue *queue, struct vk_queue_submit *submit,
                       struct ir_command_stream **streams, struct ir_hip_event **waits,
                       uint32_t wait_count, struct ir_hip_event **signal)
{
   const char *why;
   struct ivk_hazard *summary = ivk_queue_batch_candidate(queue, submit, &why);
   bool ok = true;
   if (summary) {
      unsigned a = queue->active;
      bool disjoint = true;
      for (unsigned i = 0; disjoint && i < queue->batch_count; i++)
         disjoint = ivk_hazard_disjoint(summary, queue->batch[i]);
      if (!disjoint)
         ok = ivk_lanes_flush(queue, false);
      for (unsigned l = 0; ok && l < queue->lanes; l++) {
         if (l == a)
            continue;
         ivk_lanes_retire(queue, l);
         bool safe = true;
         for (unsigned i = 0; safe && i < queue->inflight_count[l]; i++) {
            if (queue->seen[a][l] < queue->inflight_generation[l][i])
               safe = ivk_hazard_disjoint(summary, queue->inflight[l][i]);
         }
         /* Pending work was disjoint and may finish before this wait. */
         if (!safe) {
            if (ir_debug(IR_DEBUG_HAZARDS))
               mesa_logi("lanes: conflict %u <- %u", a, l);
            ok = ivk_lanes_flush(queue, false) && ivk_lane_join(queue, a, l);
         }
      }
      struct ir_hip *hip = ivk_lane_hip(queue, a);
      const struct ir_submit_lock lock = {ivk_submission_unlock, ivk_submission_lock, hip};
      simple_mtx_lock(ir_hip_submission_mutex(hip));
      ok = ok && ir_submission_defer(ivk_lane_submission(queue, a), streams,
                                     submit->command_buffer_count, &lock);
      bool deferred = ir_submission_deferred(ivk_lane_submission(queue, a));
      if (ok && !deferred) {
         /* An empty sealed command buffer can defer no frames at all. Record
          * a checkpoint even then, so covered never advertises queued waits
          * through an older event. Self-flushing frames use the same rule. */
         struct ir_hip_event *checkpoint = NULL;
         ok = ir_submission_submit_unlocking(ivk_lane_submission(queue, a), NULL,
                                              0, false, NULL, 0, &checkpoint, &lock);
      }
      simple_mtx_unlock(ir_hip_submission_mutex(hip));
      if (ok) {
         if (a)
            atomic_store_explicit(&queue->other_lane_dirty, true, memory_order_release);
         queue->batch[queue->batch_count++] = summary;
         summary = NULL;
         if (!deferred) {
            queue->lane_batches[a]++;
            ok = ivk_lanes_remember(queue, a, false);
         } else if (queue->batch_count == queue->batch_max) {
            ok = ivk_lanes_flush(queue, true);
         }
      }
      ivk_hazard_unref(summary);
      return ok;
   }
   /* Waits, signals (including fences/idle), empty submits, sparse binds,
    * queries/events and unknown transfer streams execute behind ALL lanes.
    * The signal event exported through ivk_sync therefore covers all lanes.
    * Queue family 1 remains single-stream and obeys the same external events. */
   ok = ivk_lanes_flush(queue, false);
   for (unsigned l = 1; ok && l < queue->lanes; l++)
      ok = ivk_lane_join(queue, 0, l);
   queue->active = 0;
   const struct ir_submit_lock lock = {ivk_submission_unlock, ivk_submission_lock, queue->hip};
   simple_mtx_lock(ir_hip_submission_mutex(queue->hip));
   ok = ok && ir_submission_submit_unlocking(queue->submission, streams,
                                             submit->command_buffer_count, false, waits,
                                             wait_count, signal, &lock);
   simple_mtx_unlock(ir_hip_submission_mutex(queue->hip));
   ok = ok && ivk_lanes_remember(queue, 0, true);
   /* Queue the reverse dependency now, before later lane-zero batches can
    * extend its event. Deferring this wait until lane-one admission would
    * unnecessarily order disjoint batches and hide two-batches-back hazards. */
   for (unsigned l = 1; ok && l < queue->lanes; l++)
      ok = ivk_lane_join(queue, l, 0);
   return ok;
}

/* Free only needs to cover streams other than the allocation owner's stream.
 * Non-batching workloads never dirty this flag and take the exact baseline
 * free path. The queue lock serializes admission with this event snapshot;
 * only the HIP mutex is dropped during the host wait. This is not QueueIdle
 * or DeviceIdle and does not wait for unrelated work on queue family 1. */
bool
ivk_device_wait_other_lanes(struct ivk_device *device)
{
   struct ivk_queue *queue = &device->queues[0];
   if (!device->has_queue[0] || queue->lanes <= 1 ||
       !atomic_load_explicit(&queue->other_lane_dirty, memory_order_acquire))
      return true;
   vk_queue_lock(&queue->vk);
   bool ok = !queue->active || ivk_lanes_flush(queue, false);
   for (unsigned l = 1; ok && l < queue->lanes; l++) {
      simple_mtx_lock(ir_hip_submission_mutex(queue->lane_hip[l]));
      struct ir_hip_event *event = ir_submission_event(queue->lane_submission[l]);
      ir_hip_event_reference(event);
      simple_mtx_unlock(ir_hip_submission_mutex(queue->lane_hip[l]));
      ok = !event || ir_hip_event_wait(event, UINT64_MAX);
      ir_hip_event_destroy(event);
   }
   if (ok)
      atomic_store_explicit(&queue->other_lane_dirty, false, memory_order_release);
   vk_queue_unlock(&queue->vk);
   return ok;
}

static VkResult
ivk_queue_submit(struct vk_queue *vk_queue, struct vk_queue_submit *submit)
{
   struct ivk_queue *queue = container_of(vk_queue, struct ivk_queue, vk);
   struct ir_command_stream **streams = calloc(submit->command_buffer_count, sizeof(*streams));
   if (submit->command_buffer_count && !streams)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   for (unsigned i = 0; i < submit->command_buffer_count; i++) {
      struct ivk_cmd_buffer *cmd = container_of(submit->command_buffers[i], struct ivk_cmd_buffer, vk);
      streams[i] = cmd->stream;
   }
   if (ir_debug(IR_DEBUG_HAZARDS) && submit->command_buffer_count)
      ivk_queue_log_hazards(queue, submit);

   struct ir_hip_event **waits = calloc(submit->wait_count, sizeof(*waits));
   if (submit->wait_count && !waits) {
      free(streams);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   for (unsigned i = 0; i < submit->wait_count; i++)
      waits[i] = ivk_sync_get_event(container_of(submit->waits[i].sync, struct ivk_sync, vk));
   uint32_t wait_count = 0;
   for (unsigned i = 0; i < submit->wait_count; i++)
      if (waits[i])
         waits[wait_count++] = waits[i];

   struct ir_hip_event *signal = NULL;
   /* Before any actual batch has been deferred, use the baseline submission
    * path even when adaptive lanes are available. Its candidate check below
    * is the only entry to lane tracking; unknown/sync/single-frame submissions
    * do not build histories or increment generations. */
   if (queue->lane_limit > 1 && (!queue->lanes_adaptive ||
       queue->lanes_activated || queue->adaptive_batch_event || queue->batch_count)) {
      bool ok = ivk_queue_submit_lanes(queue, submit, streams, waits, wait_count, &signal);
      for (unsigned i = 0; i < wait_count; i++)
         ir_hip_event_destroy(waits[i]);
      free(waits);
      free(streams);
      if (!ok) {
         bool reset = ir_hip_device_reset(queue->hip);
         bool oom = ir_submission_out_of_memory(queue->submission);
         for (unsigned l = 1; l < queue->lanes; l++) {
            reset |= ir_hip_device_reset(queue->lane_hip[l]);
            oom |= ir_submission_out_of_memory(queue->lane_submission[l]);
         }
         if (!reset && oom)
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
         ivk_device_report_lost(container_of(vk_queue->base.device, struct ivk_device, vk),
                                "ivk_queue_submit", "HIP lanes submission failed");
         return vk_queue_set_lost(vk_queue, "HIP lanes submission failed");
      }
      for (unsigned i = 0; i < submit->signal_count; i++)
         ivk_sync_set_event(container_of(submit->signals[i].sync, struct ivk_sync, vk), signal);
      return VK_SUCCESS;
   }
   simple_mtx_lock(ir_hip_submission_mutex(queue->hip));
   /* Recycle waits for GPU completion of a reused frame slot; the submission
    * drops the mutex around just those waits (also when a submit has more
    * command buffers than ring slots) so reap/reset never queue behind them. */
   const struct ir_submit_lock lock = {ivk_submission_unlock, ivk_submission_lock, queue->hip};
   const char *why;
   struct ivk_hazard *summary = ivk_queue_batch_candidate(queue, submit, &why);
   if (summary && queue->lane_limit > 1 && queue->lanes_adaptive) {
      ivk_hazard_unref(summary);
      simple_mtx_unlock(ir_hip_submission_mutex(queue->hip));
      bool ok = ivk_queue_submit_lanes(queue, submit, streams, waits, wait_count, &signal);
      for (unsigned i = 0; i < wait_count; i++)
         ir_hip_event_destroy(waits[i]);
      free(waits);
      free(streams);
      if (!ok)
         return vk_queue_set_lost(vk_queue, "adaptive batch submission failed");
      for (unsigned i = 0; i < submit->signal_count; i++)
         ivk_sync_set_event(container_of(submit->signals[i].sync, struct ivk_sync, vk), signal);
      return VK_SUCCESS;
   }
   bool disjoint = summary && queue->batch_count < queue->batch_max;
   for (unsigned i = 0; disjoint && i < queue->batch_count; i++)
      disjoint = ivk_hazard_disjoint(summary, queue->batch[i]);
   bool success = true;
   if (ir_debug(IR_DEBUG_HAZARDS))
      mesa_logi("batch: submit %s%s (deferred %u)", !summary ? "runs: " : disjoint ? "defers" : "flushes first",
                !summary ? why : "", queue->batch_count);
   if (summary && !disjoint) {
      success = ir_submission_flush(queue->submission);
      ivk_queue_batch_clear(queue);
   }
   if (summary && success) {
      success = ir_submission_defer(queue->submission, streams, submit->command_buffer_count, &lock);
      /* Defer flushes by itself when a frame cannot be batched. */
      if (!ir_submission_deferred(queue->submission)) {
         ivk_queue_batch_clear(queue);
      } else {
         queue->batch[queue->batch_count++] = summary;
         summary = NULL;
      }
      if (success && queue->batch_count == queue->batch_max) {
         success = ir_submission_flush(queue->submission);
         ivk_queue_batch_clear(queue);
      }
      ivk_hazard_unref(summary);
   } else {
      ivk_queue_batch_clear(queue);
      ivk_hazard_unref(summary);
      if (success)
         success = ir_submission_submit_unlocking(queue->submission, streams,
                                                  submit->command_buffer_count, false, waits,
                                                  wait_count, &signal, &lock);
   }
   simple_mtx_unlock(ir_hip_submission_mutex(queue->hip));
   for (unsigned i = 0; i < wait_count; i++)
      ir_hip_event_destroy(waits[i]);
   free(waits);
   free(streams);
   /* Immediate submits return OOM; common Mesa threaded queues turn late
    * failures after acceptance into device loss. Do not report a HIP reset. */
   if (!success && !ir_hip_device_reset(queue->hip) &&
       ir_submission_out_of_memory(queue->submission))
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   if (!success) {
      ivk_device_report_lost(container_of(vk_queue->base.device, struct ivk_device, vk),
                             "ivk_queue_submit", "HIP submission failed");
      return vk_queue_set_lost(vk_queue, "HIP submission failed");
   }
   for (unsigned i = 0; i < submit->signal_count; i++)
      ivk_sync_set_event(container_of(submit->signals[i].sync, struct ivk_sync, vk), signal);
   return VK_SUCCESS;
}

static void
ivk_device_finish_queues(struct ivk_device *device)
{
   for (unsigned i = 0; i < ARRAY_SIZE(device->queues); i++) {
      struct ivk_queue *queue = &device->queues[i];
      if (!device->has_queue[i])
         continue;
      vk_queue_finish(&queue->vk);
      ivk_hazard_unref(queue->hazard_prev);
      queue->hazard_prev = NULL;
      ivk_queue_batch_clear(queue);
      ivk_queue_other_clear(queue);
      if (queue->lanes > 1) {
         for (unsigned l = 0; l < queue->lanes; l++)
            mesa_logi("lanes: total lane=%u batches=%"PRIu64" submits=%"PRIu64,
                      l, queue->lane_batches[l], queue->lane_submits[l]);
         mesa_logi("lanes: joins=%"PRIu64" memory drains=%"PRIuFAST64,
                   queue->lane_joins,
                   atomic_load_explicit(&device->lanes_memory_drains, memory_order_relaxed));
      }
      ir_hip_event_destroy(queue->adaptive_batch_event);
      queue->adaptive_batch_event = NULL;
      /* Include partially created lanes on initialization failure. */
      for (unsigned l = 1; l < IVK_LANES_MAX; l++) {
         ir_submission_destroy(queue->lane_submission[l]);
         ir_exec_device_destroy(queue->lane_exec[l]);
         ir_hip_destroy(queue->lane_hip[l]);
         queue->lane_submission[l] = NULL;
         queue->lane_exec[l] = NULL;
         queue->lane_hip[l] = NULL;
      }
      ir_submission_destroy(queue->submission);
      if (i) {
         ir_exec_device_destroy(queue->exec);
         ir_hip_destroy(queue->hip);
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_CreateDevice(VkPhysicalDevice physicalDevice, const VkDeviceCreateInfo *pCreateInfo,
                 const VkAllocationCallbacks *pAllocator, VkDevice *pDevice)
{
   VK_FROM_HANDLE(ivk_physical_device, pdev, physicalDevice);
   struct ivk_device *device = vk_zalloc2(&pdev->vk.instance->alloc, pAllocator,
                                         sizeof(*device), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!device)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   atomic_init(&device->lost_reported, false);
   atomic_init(&device->lanes_memory_drains, 0);
   struct vk_device_dispatch_table dispatch;
   vk_device_dispatch_table_from_entrypoints(&dispatch, &ivk_device_entrypoints, true);
   vk_device_dispatch_table_from_entrypoints(&dispatch, &wsi_device_entrypoints, false);
   vk_device_dispatch_table_from_entrypoints(&dispatch, &vk_common_device_entrypoints, false);
   VkResult result = vk_device_init(&device->vk, &pdev->vk, &dispatch, pCreateInfo, pAllocator);
   if (result != VK_SUCCESS)
      goto fail_alloc;
   device->vk.shader_ops = &ivk_device_shader_ops;
   device->vk.command_buffer_ops = &ivk_cmd_buffer_ops;
   device->vk.command_dispatch_table = &device->vk.dispatch_table;
   vk_device_enable_threaded_submit(&device->vk);
   for (unsigned i = 0; i < pCreateInfo->queueCreateInfoCount; i++) {
      const VkDeviceQueueGlobalPriorityCreateInfo *global = vk_find_struct_const(
         pCreateInfo->pQueueCreateInfos[i].pNext, DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO);
      if (global && global->globalPriority != VK_QUEUE_GLOBAL_PRIORITY_MEDIUM) {
         result = VK_ERROR_INITIALIZATION_FAILED;
         goto fail_vk;
      }
   }
   float graphics_priority = 0.0f;
   for (unsigned i = 0; i < pCreateInfo->queueCreateInfoCount; i++)
      if (pCreateInfo->pQueueCreateInfos[i].queueFamilyIndex == 0)
         graphics_priority = pCreateInfo->pQueueCreateInfos[i].pQueuePriorities[0];
   device->hip = ir_hip_create_device_priority(pdev->info.ordinal, graphics_priority);
   if (!device->hip) {
      result = vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED, "HIP device creation failed");
      goto fail_vk;
   }
   simple_mtx_lock(ir_hip_submission_mutex(device->hip));
   bool transfers = ir_hip_prepare_transfers(device->hip);
   simple_mtx_unlock(ir_hip_submission_mutex(device->hip));
   if (!transfers) {
      result = VK_ERROR_INITIALIZATION_FAILED;
      goto fail_hip;
   }
   device->exec = ir_exec_device_create(device->hip);
   if (!device->exec) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_hip;
   }
   ir_exec_device_enable_bc(device->exec);
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &options, "ivk_noop_fs");
   device->noop_fs = ir_shader_create(device->exec, b.shader, NULL);
   if (!device->noop_fs || !ir_shader_compile(device->noop_fs, NULL)) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_exec;
   }
   const struct vk_pipeline_cache_create_info cache_info = {.force_enable = true};
   device->vk.mem_cache = vk_pipeline_cache_create(&device->vk, &cache_info, NULL);
   if (!device->vk.mem_cache) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_exec;
   }
   for (unsigned i = 0; i < pCreateInfo->queueCreateInfoCount; i++) {
      const VkDeviceQueueCreateInfo *info = &pCreateInfo->pQueueCreateInfos[i];
      struct ivk_queue *queue = &device->queues[info->queueFamilyIndex];
      result = vk_queue_init(&queue->vk, &device->vk, info, 0);
      if (result != VK_SUCCESS)
         goto fail_queue;
      device->has_queue[info->queueFamilyIndex] = true;
      queue->vk.driver_submit = ivk_queue_submit;
      result = vk_queue_enable_submit_thread(&queue->vk);
      if (result != VK_SUCCESS)
         goto fail_queue;
      queue->hip = info->queueFamilyIndex ? ir_hip_create_device_priority(pdev->info.ordinal, info->pQueuePriorities[0]) : device->hip;
      if (!queue->hip) {
         result = VK_ERROR_INITIALIZATION_FAILED;
         goto fail_queue;
      }
      if (info->queueFamilyIndex) {
         simple_mtx_lock(ir_hip_submission_mutex(queue->hip));
         bool ready = ir_hip_prepare_transfers(queue->hip);
         simple_mtx_unlock(ir_hip_submission_mutex(queue->hip));
         if (!ready) {
            result = VK_ERROR_INITIALIZATION_FAILED;
            goto fail_queue;
         }
         queue->exec = ir_exec_device_create(queue->hip);
         if (queue->exec)
            ir_exec_device_enable_bc(queue->exec);
      } else {
         queue->exec = device->exec;
      }
      queue->submission = queue->exec ? ir_submission_create(queue->exec) : NULL;
      atomic_init(&queue->other_lane_dirty, false);
      queue->batch_max = ir_debug(IR_DEBUG_NO_BATCH) ? 0 : 8;
      queue->lanes = queue->lane_limit = 1;
      queue->lane_ordinal = pdev->info.ordinal;
      queue->lane_priority = info->pQueuePriorities[0];
      if (!info->queueFamilyIndex && queue->batch_max && !ir_debug(IR_DEBUG_NO_LANES)) {
         unsigned fixed = ir_debug(IR_DEBUG_LANES_2) ? 2 : ir_debug(IR_DEBUG_LANES_3) ? 3 :
                          ir_debug(IR_DEBUG_LANES_4) ? 4 : 0;
         queue->lane_limit = fixed ? IVK_LANES_MAX : 2;
         /* Respect HIP's queue limit when the runtime exposes it through its
          * existing setting; absent a query/setting, four is a resource ceiling,
          * never a requested/default number of active lanes. */
         const char *setting = getenv("GPU_MAX_HW_QUEUES");
         if (setting && *setting) {
            char *end;
            unsigned long count = strtoul(setting, &end, 10);
            if (!*end && count >= 1)
               queue->lane_limit = MIN2(count, IVK_LANES_MAX);
         }
         queue->lanes_adaptive = !fixed;
         if (fixed) {
            queue->lane_limit = MIN2(queue->lane_limit, fixed);
            while (queue->lanes < queue->lane_limit && ivk_lane_open(queue)) {}
         }
         if (queue->submission && !ir_debug(IR_DEBUG_NO_LANE_RING_CAP))
            ir_submission_set_frame_limit(queue->submission, 2 * queue->batch_max + 2);
      }
      if (!queue->submission) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto fail_queue;
      }
   }
   result = ivk_device_init_accel_struct_state(device);
   if (result != VK_SUCCESS)
      goto fail_queue;
   *pDevice = ivk_device_to_handle(device);
   return VK_SUCCESS;

fail_queue:
   ivk_device_finish_queues(device);
   vk_pipeline_cache_destroy(device->vk.mem_cache, NULL);
fail_exec:
   if (device->noop_fs)
      ir_shader_release(device->noop_fs);
   ir_exec_device_destroy(device->exec);
fail_hip:
   ir_hip_destroy(device->hip);
fail_vk:
   vk_device_finish(&device->vk);
fail_alloc:
   vk_free2(&pdev->vk.instance->alloc, pAllocator, device);
   return result;
}

VKAPI_ATTR void VKAPI_CALL
ivk_DestroyDevice(VkDevice _device, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   if (!device)
      return;
   ivk_device_finish_queues(device);
   ivk_device_finish_accel_struct_state(device);
   vk_pipeline_cache_destroy(device->vk.mem_cache, NULL);
   ir_shader_release(device->noop_fs);
   ir_exec_device_destroy(device->exec);
   ir_hip_destroy(device->hip);
   vk_device_finish(&device->vk);
   vk_free(&device->vk.alloc, device);
}
