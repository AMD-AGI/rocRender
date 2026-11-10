/* SPDX-License-Identifier: MIT */
#ifndef IR_DEBUG_H
#define IR_DEBUG_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum ir_debug_flags {
   IR_DEBUG_COMPILE = 1u << 0,  /* compile/module logs */
   IR_DEBUG_RT      = 1u << 1,  /* RT stack/LDS/sample-split report */
   IR_DEBUG_NIR     = 1u << 2,  /* print RT megakernel NIR */
   IR_DEBUG_NO_VB   = 1u << 3,  /* disable visibility-buffer rasterization */
   IR_DEBUG_NO_VB_DEPTHLESS = 1u << 4, /* retain legacy depth-less draws */
   IR_DEBUG_NO_COMPACT_BINS = 1u << 5, /* retain capacity-sized static bins */
   IR_DEBUG_HAZARDS = 1u << 6, /* log per-submit Vulkan hazard summary verdicts */
   IR_DEBUG_NO_BATCH = 1u << 7, /* emit every Vulkan submit immediately */
   IR_DEBUG_NO_DRAW_CULL = 1u << 8, /* disable conservative draw-level frustum culling */
   IR_DEBUG_DRAW_CULL_STATS = 1u << 9, /* print per-draw cull proof/result on the device */
   IR_DEBUG_NO_PREPASS = 1u << 10, /* disable the setup-group rejection pre-pass */
   IR_DEBUG_PREPASS_VERIFY = 1u << 11, /* run skipped groups anyway and count wrong skips */
   IR_DEBUG_NO_POST_VB = 1u << 19, /* retain full single-primitive VB pipeline */
   IR_DEBUG_NO_CHUNK_VB = 1u << 12, /* retain uniform batched candidate slices */
   IR_DEBUG_BATCH_LANES = 1u << 13, /* compatibility: multi-lane batching is the default */
   IR_DEBUG_NO_LANES = 1u << 14, /* disable cross-lane Vulkan batching */
   IR_DEBUG_LANES_2 = 1u << 15, /* use two Vulkan HIP lanes */
   IR_DEBUG_LANES_3 = 1u << 16, /* use three Vulkan HIP lanes */
   IR_DEBUG_LANES_4 = 1u << 18, /* fixed four-lane comparison override */
   IR_DEBUG_DEPTH_VERIFY = 1u << 25, /* compare atomic depth bytes to ordered raster */
   IR_DEBUG_NO_DEPTH_ATOMIC = 1u << 24, /* retain ordered compact depth raster */
   IR_DEBUG_DEPTH_STATS = 1u << 23, /* census the first large depth-only epoch */
   IR_DEBUG_NO_BIN_LIVE = 1u << 22, /* retain wide-record compaction scans */
   IR_DEBUG_NO_COMPACT_REPLAY = 1u << 21, /* retain full tile replay grid */
   IR_DEBUG_VB_REPLAY_STATS = 1u << 20, /* device per-epoch fallback census */
   IR_DEBUG_NO_LANE_RING_CAP = 1u << 17, /* A/B legacy multi-lane ring growth */
   IR_DEBUG_NO_RT_LDS = 1u << 29, /* uncapped RT kernels budget LDS for full thread occupancy (no LDS stack) */
   IR_DEBUG_NO_RT_INLINE = 1u << 28, /* occlusion traces (SkipClosestHit) remain continuations */
   IR_DEBUG_RT_STATS = 1u << 27, /* per-device RT ray/traversal counters, printed at device teardown */
   IR_DEBUG_NO_RT_PERSIST = 1u << 26, /* one RT launch index per lane (no persistent lanes) */
   IR_DEBUG_NO_COHERENT_SYNC = 1u << 30, /* keep cached global accesses in device-scope-synchronizing compute */
   IR_DEBUG_NO_RT_LATENCY = 1u << 31, /* RT traversal: per-node ray setup, per-candidate SBT/descriptor loads */
};

/* Bits 31-63 are 64-bit flags (C enumerators are int-sized):
 * #define IR_DEBUG_X (UINT64_C(1) << n). */
#define IR_DEBUG_NO_RT_LEAN  (UINT64_C(1) << 36) /* in-place traces keep the general traversal (no lean any-hit walk) */
#define IR_DEBUG_RT_COOP     (UINT64_C(1) << 37) /* EXPERIMENT: wave-cooperative lean any-hit walk (stack-entry stealing) */
#define IR_DEBUG_RT_ORDERED  (UINT64_C(1) << 38) /* lean any-hit walk keeps near-first child order */

uint64_t ir_debug_flags(void);

static inline bool
ir_debug(uint64_t f)
{
   return ir_debug_flags() & f;
}

#ifdef __cplusplus
}
#endif
#endif
