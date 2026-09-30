#ifndef IR_BIN_H
#define IR_BIN_H

#define IR_BIN_CHUNK 256
#define IR_BIN_BATCH 4096
#define IR_BIN_SCAN_BLOCK 4096
#define IR_BIN_MAX_REGIONS 16

/* Half-open bounds in 16-pixel tiles. */
struct ir_bin_bounds {
   unsigned minx, miny, maxx, maxy;
};

struct ir_bins {
   struct ir_bin_bounds *bounds;
   unsigned *counts, *coarse, *fine;
   unsigned long long *offsets, *tiles, *scan;
   unsigned first, count, chunks;
   unsigned regions_x, regions_y, tiles_x, tiles_y;
};

#endif
