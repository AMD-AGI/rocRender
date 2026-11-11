/* SPDX-License-Identifier: MIT */
#include "ir_debug.h"
#include "util/u_debug.h"
#include "util/os_misc.h"
#include <ctype.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>

static const struct debug_named_value ir_debug_options[] = {
   {"compile", IR_DEBUG_COMPILE, "Log compiler and module activity"},
   {"depthverify", IR_DEBUG_DEPTH_VERIFY, "Compare first 26 atomic depth epochs to ordered raster bytes"},
   {"nodepthatomic", IR_DEBUG_NO_DEPTH_ATOMIC, "Retain ordered compact depth raster"},
   {"depthstats", IR_DEBUG_DEPTH_STATS, "Census the first large depth-only epoch (synchronous)"},
   {"rt", IR_DEBUG_RT, "Report RT stack, LDS and sample-split decisions"},
   {"nortlds", IR_DEBUG_NO_RT_LDS, "Budget the uncapped RT kernel LDS stack for full thread occupancy"},
   {"nortcap", IR_DEBUG_NO_RT_CAP, "Do not register-cap the RT megakernel to the target's lean budget"},
   {"nortdefer", IR_DEBUG_NO_RT_DEFER, "Capped RT megakernel: run any-hit/intersection shaders inside the traversal node loop"},
   {"noahitmemo", IR_DEBUG_NO_AHIT_MEMO, "Evaluate pure instance/geometry any-hit shaders for every candidate instead of memoizing their decision"},
   {"nortoutline", IR_DEBUG_NO_RT_OUTLINE, "HIP emitter: keep RT megakernel regions (traversal node loops, capped-kernel stages) inline"},
   {"regionldstable", IR_DEBUG_REGION_LDS_TABLE, "Outlined RT regions address LDS through the dynamic LDS offset table at every access"},
   {"regionscalarargs", IR_DEBUG_REGION_SCALAR_ARGS, "Outlined RT regions take scalar VGPR arguments and output pointers (former ABI: no struct, no SGPR roots)"},
   {"regioneagerinputs", IR_DEBUG_REGION_EAGER_INPUTS, "Outlined RT regions copy every input out of their io struct at entry"},
   {"rtbranchyloads", IR_DEBUG_RT_BRANCHY_LOADS, "RT stages keep one branch and memory round trip per bounded load component"},
   {"nolooplatch", IR_DEBUG_NO_LOOP_LATCH, "HIP emitter: RT megakernel loop back edges jump to the header, not through one non-empty latch block"},
   {"rtsortedanyhit", IR_DEBUG_RT_SORTED_ANYHIT, "4-wide any-hit (occlusion) walks sort hit children by entry distance instead of only moving them to the front"},
   {"rttrisign", IR_DEBUG_RT_TRI_SIGN, "Triangle test also rejects a negative t/det by sign(det)*t (redundant with tmin < t)"},
   {"rttlasrecip", IR_DEBUG_RT_TLAS_RECIP, "RT traversal recomputes 1/dir of the world ray at every return to the TLAS and 1/dir[kz] for the triangle setup instead of reusing them"},
   {"rtldschecked", IR_DEBUG_RT_LDS_CHECKED, "RT traversal pop reads its LDS ring slot through the generic bounds/alignment-checked shared access"},
   {"predphis", IR_DEBUG_PRED_PHIS, "HIP emitter: resolve phis in the merge block by predecessor id instead of edge copies"},
   {"nortinline", IR_DEBUG_NO_RT_INLINE, "Keep closest-hit-skipping traces as continuations instead of inline traversal"},
   {"rtstats", IR_DEBUG_RT_STATS, "Count RT rays, traversal steps and SIMD lane use; print at device teardown"},
   {"nocoherentsync", IR_DEBUG_NO_COHERENT_SYNC, "Keep cached global accesses in compute shaders with device-scope barriers"},
   {"nortpersist", IR_DEBUG_NO_RT_PERSIST, "Launch one RT lane per launch index instead of persistent lanes"},
   {"nortlatency", IR_DEBUG_NO_RT_LATENCY, "RT traversal recomputes per-ray setup at every node and reloads SBT fields and descriptors per candidate"},
   {"nortlean", IR_DEBUG_NO_RT_LEAN, "In-place traces keep the general traversal instead of the lean any-hit walk"},
   {"rtcoop", IR_DEBUG_RT_COOP, "Experiment: wave-cooperative lean any-hit walk (idle lanes steal BLAS stack entries)"},
   {"rtordered", IR_DEBUG_RT_ORDERED, "Lean any-hit walk keeps near-first child order"},
   {"bvhstats", IR_DEBUG_BVH_STATS, "Record SAH cost, depth and a content hash of every BVH build; print at device teardown"},
   {"nobvhcanonical", IR_DEBUG_NO_BVH_CANONICAL, "Number encoded BVH nodes in the builder's (scheduling-dependent) allocation order"},
   {"nortspread", IR_DEBUG_NO_RT_SPREAD, "Capped RT launches of at most one wave per SIMD keep one-wave workgroups (no multi-wave spread workgroups)"},
   {"rtwavelog", IR_DEBUG_RT_WAVELOG, "Diagnostic: RT megakernel waves printf XCC/SE/CU/SIMD, start/end realtime and shader clocks"},
   {"dmabufexport", IR_DEBUG_DMABUF_EXPORT, "Opt-in: exportable memory is hipMalloc storage exported as a dma-buf instead of HIP VMM (avoids HIP's null-stream HW queue: 2 instead of 3 per process)"},
   {"nobvh4", IR_DEBUG_NO_BVH4, "Build binary acceleration structures (56-byte box nodes) instead of 4-wide 128-byte nodes"},
   {"nir", IR_DEBUG_NIR, "Print the RT megakernel NIR"},
   {"novb", IR_DEBUG_NO_VB, "Disable visibility-buffer rasterization"},
   {"novbdepthless", IR_DEBUG_NO_VB_DEPTHLESS, "Disable depth-less visibility-buffer draws"},
   {"nobinlive", IR_DEBUG_NO_BIN_LIVE, "Retain wide primitive record scans in bin compaction"},
   {"nocompactbins", IR_DEBUG_NO_COMPACT_BINS, "Disable stable post-setup bin compaction"},
   {"hazards", IR_DEBUG_HAZARDS, "Log whether each Vulkan submit is memory-disjoint from the previous one"},
   {"batchlanes", IR_DEBUG_BATCH_LANES, "Compatibility: multi-lane Vulkan batching is enabled by default"},
   {"nolanes", IR_DEBUG_NO_LANES, "Disable multi-lane Vulkan batching"},
   {"lanes1", IR_DEBUG_NO_LANES, "Use one Vulkan HIP lane (alias for nolanes)"},
   {"lanes2", IR_DEBUG_LANES_2, "Use two Vulkan HIP lanes"},
   {"lanes3", IR_DEBUG_LANES_3, "Use three Vulkan HIP lanes"},
   {"lanes4", IR_DEBUG_LANES_4, "Use four Vulkan HIP lanes"},
   {"nolanesringcap", IR_DEBUG_NO_LANE_RING_CAP, "Disable multi-lane frame-ring cap for comparison"},
   {"nobatch", IR_DEBUG_NO_BATCH, "Disable batching of queued memory-disjoint Vulkan submits"},
   {"nodrawcull", IR_DEBUG_NO_DRAW_CULL, "Disable conservative draw-level frustum culling"},
   {"drawcullstats", IR_DEBUG_DRAW_CULL_STATS, "Print each proven draw's vertex count and cull result"},
   {"noprepass", IR_DEBUG_NO_PREPASS, "Disable the setup-group rejection pre-pass of large draws"},
   {"prepassverify", IR_DEBUG_PREPASS_VERIFY, "Skip nothing; after setup, print counts of groups the pre-pass would have skipped wrongly"},
   {"nochunkvb", IR_DEBUG_NO_CHUNK_VB, "Disable bounded batched visibility work items"},
   {"nopostvb", IR_DEBUG_NO_POST_VB, "Disable device-proven full-target primitive shortcut"},
   {"vbreplaystats", IR_DEBUG_VB_REPLAY_STATS, "Print per-epoch VB fallback reasons and replay block census"},
   {"nocompactreplay", IR_DEBUG_NO_COMPACT_REPLAY, "Retain the full VB replay tile grid"},
   {"rastervertex", IR_DEBUG_RASTER_VERTEX, "Set every vertex/setup raster kill switch of INSTINCT_RASTER_DEBUG"},
   {"rasterdepth", IR_DEBUG_RASTER_DEPTH, "Set every atomic-depth raster kill switch of INSTINCT_RASTER_DEBUG"},
   {"rasterbatch", IR_DEBUG_RASTER_BATCH, "Set every cull/compaction/scratch raster kill switch of INSTINCT_RASTER_DEBUG"},
   {"rasteruniform", IR_DEBUG_RASTER_UNIFORM, "Set every uniform-load raster kill switch of INSTINCT_RASTER_DEBUG"},
   DEBUG_NAMED_VALUE_END
};

DEBUG_GET_ONCE_FLAGS_OPTION(ir_debug, "INSTINCT_DEBUG", ir_debug_options, 0)

/* Mesa ignores unknown names, so a removed or misspelled switch would silently
 * run the default: warn once per word (words as str_has_option splits them). */
static void
ir_debug_warn_unknown(const char *variable, const struct debug_named_value *options)
{
   const char *str = os_get_option(variable);
   while (str && *str) {
      while (*str && !(isalnum((unsigned char)*str) || *str == '_'))
         str++;
      const char *start = str;
      while (isalnum((unsigned char)*str) || *str == '_')
         str++;
      size_t n = str - start;
      if (!n || (n == 3 && !strncmp(start, "all", 3)) || (n == 4 && !strncmp(start, "help", 4)))
         continue;
      const struct debug_named_value *o = options;
      while (o->name && (strlen(o->name) != n || strncmp(o->name, start, n)))
         o++;
      if (!o->name)
         fprintf(stderr, "instinct: warning: unknown %s option '%.*s' ignored\n", variable, (int)n, start);
   }
}

uint64_t
ir_debug_flags(void)
{
   static atomic_bool warned;
   if (!atomic_load_explicit(&warned, memory_order_relaxed) && !atomic_exchange(&warned, true))
      ir_debug_warn_unknown("INSTINCT_DEBUG", ir_debug_options);
   return debug_get_option_ir_debug();
}

static const struct debug_named_value ir_raster_debug_options[] = {
   {"allvertexinputs", IR_RDEBUG_ALL_VERTEX_INPUTS, "Pull every bound vertex attribute, including ones the vertex shader never reads"},
   {"depthbins", IR_RDEBUG_DEPTH_BINS, "Build tile bins for atomic depth-only epochs (unused by the atomic raster)"},
   {"depthatomicitems", IR_RDEBUG_DEPTH_ATOMIC_ITEMS, "Atomic depth raster searches every work item's primitive (no per-wave ranges)"},
   {"depthcas", IR_RDEBUG_DEPTH_CAS, "Atomic depth raster always reads and CASes (no single signed min/max update)"},
   {"nocullreuse", IR_RDEBUG_NO_CULL_REUSE, "Recompute draw-cull bounds in every epoch instead of reusing invariant ones within a frame"},
   {"cullrecords", IR_RDEBUG_CULL_RECORDS, "Write empty primitive records for culled triangles even when no reader needs them"},
   {"novbcompactlarge", IR_RDEBUG_NO_VB_COMPACT_LARGE, "Visibility epochs above the scratch budget keep capacity-sized (uncompacted) bins"},
   {"depthreturn", IR_RDEBUG_DEPTH_RETURN, "Atomic depth raster always uses returning atomics (no NaN pre-scan, no fire-and-forget min/max)"},
   {"nodepthinline", IR_RDEBUG_NO_DEPTH_INLINE, "Setup keeps small atomic-depth triangles for the work-item raster instead of updating depth itself"},
   {"branchyubo", IR_RDEBUG_BRANCHY_UBO, "Lower bounded Vulkan UBO loads with one branch per component instead of branch-free selects"},
   {"novertextriangles", IR_RDEBUG_NO_VERTEX_TRIANGLES, "Shade triangle lists per index (no per-setup-group vertex shading and rejection)"},
   {"nosharedscratch", IR_RDEBUG_NO_SHARED_SCRATCH, "Give every frame its own epoch scratch instead of one stream-ordered buffer per context"},
   {"nosetuplist", IR_RDEBUG_NO_SETUP_LIST, "Setup of triangle lists visits whole kept groups instead of the listed surviving triangles"},
   {"bytealigneduniform", IR_RDEBUG_BYTE_ALIGNED_UNIFORM, "Load uniform values byte-aligned (vector unit) even where alignment is proven"},
   DEBUG_NAMED_VALUE_END
};

DEBUG_GET_ONCE_FLAGS_OPTION(ir_raster_debug, "INSTINCT_RASTER_DEBUG", ir_raster_debug_options, 0)

uint64_t
ir_raster_debug_flags(void)
{
   static atomic_bool warned;
   if (!atomic_load_explicit(&warned, memory_order_relaxed) && !atomic_exchange(&warned, true))
      ir_debug_warn_unknown("INSTINCT_RASTER_DEBUG", ir_raster_debug_options);
   uint64_t groups = ir_debug_flags(), flags = debug_get_option_ir_raster_debug();
   if (groups & IR_DEBUG_RASTER_VERTEX) flags |= IR_RDEBUG_VERTEX_GROUP;
   if (groups & IR_DEBUG_RASTER_DEPTH) flags |= IR_RDEBUG_DEPTH_GROUP;
   if (groups & IR_DEBUG_RASTER_BATCH) flags |= IR_RDEBUG_BATCH_GROUP;
   if (groups & IR_DEBUG_RASTER_UNIFORM) flags |= IR_RDEBUG_UNIFORM_GROUP;
   return flags;
}

static const struct debug_named_value ir_rt_debug_options[] = {
   DEBUG_NAMED_VALUE_END
};

DEBUG_GET_ONCE_FLAGS_OPTION(ir_rt_debug, "INSTINCT_RT_DEBUG", ir_rt_debug_options, 0)

uint64_t
ir_rt_debug_flags(void)
{
   static atomic_bool warned;
   if (!atomic_load_explicit(&warned, memory_order_relaxed) && !atomic_exchange(&warned, true))
      ir_debug_warn_unknown("INSTINCT_RT_DEBUG", ir_rt_debug_options);
   return debug_get_option_ir_rt_debug();
}
