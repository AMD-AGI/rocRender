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
#define IR_DEBUG_NO_RT_CAP   (UINT64_C(1) << 32) /* uncapped RT megakernel (no IR_KERNEL_RT_LEAN budget) */
#define IR_DEBUG_NO_RT_DEFER (UINT64_C(1) << 33) /* capped RT kernel runs any-hit/intersection shaders inside the node loop */
#define IR_DEBUG_NO_RT_OUTLINE (UINT64_C(1) << 34) /* HIP emitter: keep RT megakernel regions inline (no outlined functions) */
#define IR_DEBUG_NO_AHIT_MEMO (UINT64_C(1) << 43) /* retain per-candidate evaluation of pure instance/geometry any-hit shaders */
#define IR_DEBUG_REGION_LDS_TABLE (UINT64_C(1) << 60) /* outlined RT regions address LDS through the dynamic LDS table */
#define IR_DEBUG_REGION_SCALAR_ARGS (UINT64_C(1) << 61) /* outlined RT regions take scalar VGPR arguments and output pointers (former ABI) */
#define IR_DEBUG_REGION_EAGER_INPUTS (UINT64_C(1) << 62) /* outlined RT regions copy all inputs at entry */
#define IR_DEBUG_RT_BRANCHY_LOADS (UINT64_C(1) << 63) /* RT stages keep one branch per bounded load component */
#define IR_DEBUG_NO_LOOP_LATCH (UINT64_C(1) << 56) /* HIP emitter: RT megakernel loop back edges jump straight to the header */
#define IR_DEBUG_RT_SORTED_ANYHIT (UINT64_C(1) << 57) /* 4-wide any-hit walks sort children by entry distance */
#define IR_DEBUG_RT_TRI_SIGN (UINT64_C(1) << 58) /* triangle test also rejects a negative t/det by its sign product */
#define IR_DEBUG_RT_TLAS_RECIP (UINT64_C(1) << 59) /* RT traversal recomputes reciprocals: 1/dir of the world ray at every return to the TLAS, 1/dir[kz] in the triangle setup */
#define IR_DEBUG_RT_LDS_CHECKED (UINT64_C(1) << 55) /* RT traversal pop reads its LDS ring slot with the generic shared-memory checks */
#define IR_DEBUG_PRED_PHIS   (UINT64_C(1) << 35) /* HIP emitter: resolve phis in the merge block by predecessor id */
#define IR_DEBUG_NO_BVH_CANONICAL (UINT64_C(1) << 48) /* encode BVH nodes in IR allocation order */
#define IR_DEBUG_BVH_STATS (UINT64_C(1) << 49) /* per-build BVH quality/content records, printed at device teardown */
#define IR_DEBUG_NO_BVH4     (UINT64_C(1) << 52) /* binary (2-wide) acceleration structures instead of 4-wide nodes */
#define IR_DEBUG_NO_RT_SPREAD (UINT64_C(1) << 54) /* capped RT launches of <= 1 wave/SIMD keep one-wave workgroups */
#define IR_DEBUG_RT_WAVELOG  (UINT64_C(1) << 53) /* RT megakernel: record every wave's placement and timing (diagnostic) */
#define IR_DEBUG_DMABUF_EXPORT (UINT64_C(1) << 50) /* opt-in: exportable memory is hipMalloc + dma-buf (no hipMemMap, one HW queue fewer per process) */

/* Raster kill switches: one per mechanism in INSTINCT_RASTER_DEBUG (their own
 * bit space, IR_RDEBUG_*); each INSTINCT_DEBUG raster group bit below sets
 * every switch of its group. */
#define IR_DEBUG_RASTER_VERTEX  (UINT64_C(1) << 44) /* every vertex/setup raster switch */
#define IR_DEBUG_RASTER_DEPTH   (UINT64_C(1) << 45) /* every atomic-depth raster switch */
#define IR_DEBUG_RASTER_BATCH   (UINT64_C(1) << 46) /* every cull/compaction/scratch raster switch */
#define IR_DEBUG_RASTER_UNIFORM (UINT64_C(1) << 47) /* every uniform-load raster switch */
#define IR_RDEBUG_ALL_VERTEX_INPUTS (UINT64_C(1) << 0) /* pull every bound attribute, read or not */
#define IR_RDEBUG_DEPTH_BINS (UINT64_C(1) << 1) /* build tile bins for atomic depth epochs too */
#define IR_RDEBUG_DEPTH_ATOMIC_ITEMS (UINT64_C(1) << 2) /* atomic depth: one binary search per work item */
#define IR_RDEBUG_DEPTH_CAS (UINT64_C(1) << 3) /* atomic depth: always read + CAS, no single-atomic min/max */
#define IR_RDEBUG_NO_CULL_REUSE (UINT64_C(1) << 4) /* recompute draw-cull bounds in every epoch of a frame */
#define IR_RDEBUG_CULL_RECORDS (UINT64_C(1) << 5) /* culled triangles always get empty primitive records */
#define IR_RDEBUG_NO_VB_COMPACT_LARGE (UINT64_C(1) << 6) /* VB epochs over the scratch budget keep uncompacted bins */
#define IR_RDEBUG_DEPTH_RETURN (UINT64_C(1) << 7) /* atomic depth always waits for returned values (no NaN scan) */
#define IR_RDEBUG_NO_DEPTH_INLINE (UINT64_C(1) << 8) /* setup never rasterizes small atomic-depth triangles itself */
#define IR_RDEBUG_BRANCHY_UBO (UINT64_C(1) << 9) /* bounded UBO loads keep one branch per component */
#define IR_RDEBUG_NO_VERTEX_TRIANGLES (UINT64_C(1) << 10) /* triangle lists keep per-index vertex groups and classify */
#define IR_RDEBUG_NO_SHARED_SCRATCH (UINT64_C(1) << 11) /* every frame owns its epoch scratch */
#define IR_RDEBUG_NO_SETUP_LIST (UINT64_C(1) << 12) /* setup visits whole kept groups, not listed survivors */
#define IR_RDEBUG_BYTE_ALIGNED_UNIFORM (UINT64_C(1) << 13) /* uniform loads never use proven alignment (no scalar loads) */
#define IR_RDEBUG_VERTEX_GROUP (IR_RDEBUG_ALL_VERTEX_INPUTS | IR_RDEBUG_NO_VERTEX_TRIANGLES | IR_RDEBUG_NO_SETUP_LIST)
#define IR_RDEBUG_DEPTH_GROUP (IR_RDEBUG_DEPTH_BINS | IR_RDEBUG_DEPTH_ATOMIC_ITEMS | IR_RDEBUG_DEPTH_CAS | IR_RDEBUG_CULL_RECORDS | IR_RDEBUG_DEPTH_RETURN | IR_RDEBUG_NO_DEPTH_INLINE)
#define IR_RDEBUG_BATCH_GROUP (IR_RDEBUG_NO_CULL_REUSE | IR_RDEBUG_NO_VB_COMPACT_LARGE | IR_RDEBUG_NO_SHARED_SCRATCH)
#define IR_RDEBUG_UNIFORM_GROUP (IR_RDEBUG_BRANCHY_UBO | IR_RDEBUG_BYTE_ALIGNED_UNIFORM)

/* RT experiments have a separate 64-bit namespace; INSTINCT_DEBUG is full. */
uint64_t ir_rt_debug_flags(void);

static inline bool
ir_rt_debug(uint64_t f)
{
   return ir_rt_debug_flags() & f;
}

uint64_t ir_raster_debug_flags(void);

static inline bool
ir_rdebug(uint64_t f)
{
   return ir_raster_debug_flags() & f;
}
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
