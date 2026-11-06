#ifndef IR_BIN_H
#define IR_BIN_H

#define IR_RASTER_TILE_HEIGHT 16
#define IR_RASTER_MAX_THREADS (16 * IR_RASTER_TILE_HEIGHT)

#define IR_BIN_CHUNK 256
#define IR_BIN_BATCH 4096
#define IR_BIN_SCAN_BLOCK 4096
#define IR_BIN_MAX_REGIONS 16
#define IR_BIN_MAX_RANGES 1024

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
   float *vb_depth;
   const unsigned *active_tiles, *active_tile_count;
   unsigned *active_regions, *active_region_count, *active_region_marks;
   unsigned long long *fine_count;
};

#endif
