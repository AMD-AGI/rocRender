/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

#ifndef IR_BIN_H
#define IR_BIN_H

#define IR_RASTER_TILE_HEIGHT 16
#define IR_RASTER_MAX_THREADS (16 * IR_RASTER_TILE_HEIGHT)

#define IR_BIN_CHUNK 256
#define IR_BIN_BATCH 4096
#define IR_BIN_SCAN_BLOCK 4096
#define IR_BIN_MAX_REGIONS 16
#define IR_BIN_MAX_RANGES 1024
#define IR_VB_CANDIDATE_CHUNK 64

/* Half-open bounds in 16 by tile_height pixel tiles. */
struct ir_bin_bounds {
   unsigned minx, miny, maxx, maxy, layer;
};

struct ir_bins {
   struct ir_bin_bounds *bounds;
   unsigned *counts, *coarse, *fine;
   unsigned long long *offsets, *tiles, *scan;
   unsigned first, count, chunks;
   unsigned regions_x, regions_y, tiles_x, tiles_y;
   unsigned tile_height, tile_words;
   /* Device draws store independent [begin,end) pairs per tile. */
   unsigned sparse;
};

/* One independently ordered frame/tile plane. Immutable until its frame fence. */
struct ir_frame_plane {
   const unsigned char *arena, *scratch;
   const struct ir_epoch_command *commands;
   const struct ir_primitive *primitives;
   struct ir_bins bins;
   unsigned char *depth;
   struct ir_raster_state state;
   unsigned *error;
   unsigned layer;
   const struct ir_epoch_work *setup_work;
   unsigned setup_groups;
   /* Zero count retains the full primitive table for static epochs. */
   unsigned window_first, window_count;
   unsigned long long window_triangles;
   unsigned raster_ranges;
   /* Null retains ordered legacy rasterization. */
   unsigned long long *vb_keys;
   /* Transactional shade output: flagged legacy tiles retain original storage. */
   unsigned *vb_fallback, *vb_colors;
   unsigned *vb_post;
   /* Commit appends each fallback tile once; null retains the full replay grid. */
   unsigned *vb_replay_tiles, *vb_replay_count;
   float *vb_depth;
   const unsigned *active_tiles, *active_tile_count;
   unsigned *active_regions, *active_region_count, *active_region_marks;
   unsigned long long *fine_count;
   /* Exclusive offsets of bounded visibility work items, one entry per tile. */
   unsigned long long *vb_work_offsets;
   /* Batched setup publishes stable original-slot membership; null is legacy. */
   unsigned long long *bin_live;
   /* Atomic depth epochs: setup updates depth for small triangles itself
    * (1 decreasing, 2 increasing; 0 off). depth_nan: nonzero if the target
    * held a NaN before setup (ir_depth_nan_scan); null when unscanned. */
   unsigned depth_inline;
   unsigned *depth_nan;
   /* Non-null: setup of vertex_triangles commands runs only for the
    * (command, triangle) pairs ir_vertex_triangles_kernel appended here
    * (setup_list_count of them); ir_setup_kernel skips those commands. */
   unsigned *setup_list, *setup_list_count;
};

/* Compact metadata is separate: legacy descriptors and primitive slots retain
 * their ABI. Admitted resident single-layer VB/depth epochs use this sidecar. */
struct ir_compact_plane {
   struct ir_frame_plane plane;
   unsigned compact_capacity;
   unsigned *compact_ids, *compact_counts, *compact_offsets, *compact_total;
   struct ir_bins *compact_bins;
   /* Optional bounded 16x4 depth work items, indexed by compact ordinal. */
   unsigned long long *depth_work_offsets;
   unsigned depth_atomic; /* 1 decreasing, 2 increasing; zero retains API order */
   /* Nonzero after ir_depth_nan_scan if the target held a NaN; null: unscanned. */
   unsigned *depth_nan;
};

#ifdef __HIP_DEVICE_COMPILE__
template<bool Compact> struct ir_bin_policy;
template<> struct ir_bin_policy<false> {
   using Plane = ir_frame_plane;
   static __device__ __forceinline__ const ir_frame_plane &parent(const Plane &p) { return p; }
   static __device__ __forceinline__ const ir_bins &bins(const Plane &p) { return p.bins; }
   static __device__ __forceinline__ const unsigned *ids(const Plane &) { return nullptr; }
};
template<> struct ir_bin_policy<true> {
   using Plane = ir_compact_plane;
   static __device__ __forceinline__ const ir_frame_plane &parent(const Plane &p) { return p.plane; }
   static __device__ __forceinline__ const ir_bins &bins(const Plane &p) { return *p.compact_bins; }
   static __device__ __forceinline__ const unsigned *ids(const Plane &p) { return p.compact_ids; }
};
/* Bin references are stable compact ordinals; visibility keys and fragment
 * state always retain original primitive IDs. The false policy adds no loads. */
template<bool Compact>
static __device__ __forceinline__ unsigned
ir_bin_original_id(const unsigned *ids, unsigned ordinal)
{
   if constexpr (Compact)
      return ids[ordinal];
   return ordinal;
}
static __device__ __forceinline__ unsigned
ir_compact_ranges(const ir_compact_plane &p)
{
   return (*p.compact_total + IR_BIN_BATCH - 1) / IR_BIN_BATCH;
}
#endif

#endif
