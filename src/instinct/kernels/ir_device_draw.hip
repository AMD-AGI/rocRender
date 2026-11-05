/* SPDX-License-Identifier: MIT */
#if IR_DEVICE_INDIRECT_RASTER
/* Union coarse-populated regions across the resident primitive ranges. Large
 * primitives remain in their separate ordered list; their bounds mark only
 * the regions they can touch, without replicating their coarse references. */
extern "C" __global__ void
ir_bin_active_regions(const ir_frame_plane *planes)
{
   const ir_frame_plane &p = planes[0];
   unsigned region = blockIdx.x * blockDim.x + threadIdx.x;
   unsigned regions = p.bins.regions_x * p.bins.regions_y;
   if (region >= regions)
      return;
   bool active = false;
   for (unsigned range = 0; range < max(p.raster_ranges, 1u) && !active; range++) {
      const ir_bins &bins = planes[range].bins;
      active = bins.offsets[region * bins.chunks] != bins.offsets[(region + 1) * bins.chunks];
      unsigned rx = region % bins.regions_x, ry = region / bins.regions_x;
      for (unsigned long long at = bins.offsets[regions * bins.chunks];
           !active && at < bins.offsets[(regions + 1) * bins.chunks]; at++) {
         unsigned id = bins.coarse[at];
         const ir_bin_bounds &b = bins.bounds[id - bins.first];
         active = b.minx < (rx + 1) * 8 && b.maxx > rx * 8 &&
                  b.miny < (ry + 1) * 8 && b.maxy > ry * 8;
      }
   }
   p.active_region_marks[region] = active;
   if (active) {
      unsigned index = atomicAdd(p.active_region_count, 1u);
      p.active_regions[index] = region;
   }
}

/* Region-local append writes at most 64 independent tiles per region. One
 * block owns the region and the union across ranges, so no tile can repeat. */
extern "C" __global__ void
ir_bin_sparse_active_tiles(const ir_frame_plane *planes)
{
   const ir_frame_plane &p = planes[0];
   if (blockIdx.x >= *p.active_region_count)
      return;
   unsigned region = p.active_regions[blockIdx.x];
   unsigned lane = threadIdx.x;
   unsigned x = (region % p.bins.regions_x) * 8 + lane % 8;
   unsigned y = (region / p.bins.regions_x) * 8 + lane / 8;
   bool live = lane < 64 && x < p.bins.tiles_x && y < p.bins.tiles_y;
   unsigned tile = y * p.bins.tiles_x + x;
   bool active = false;
   for (unsigned range = 0; live && range < max(p.raster_ranges, 1u) && !active; range++) {
      const ir_bins &bins = planes[range].bins;
      active = bins.tiles[(size_t)tile * 2] != bins.tiles[(size_t)tile * 2 + 1];
      unsigned regions = bins.regions_x * bins.regions_y;
      for (unsigned long long at = bins.offsets[regions * bins.chunks];
           !active && at < bins.offsets[(regions + 1) * bins.chunks]; at++)
         active = ir_bin_contains(bins.bounds[bins.coarse[at] - bins.first], x, y);
   }
   unsigned long long ballot = __ballot(active);
   __shared__ unsigned first;
   if (!lane) {
      unsigned count = __popcll(ballot);
      first = count ? atomicAdd((unsigned *)p.active_tile_count, count) : 0;
   }
   __syncthreads();
   if (active)
      ((unsigned *)p.active_tiles)[first + __popcll(ballot & (~0ull >> (63 - lane))) - 1] = tile;
}
#endif
