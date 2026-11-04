/* SPDX-License-Identifier: MIT */
#if IR_DEVICE_INDIRECT_RASTER
extern "C" __global__ void
ir_bin_active_tiles(ir_frame_plane *planes)
{
   ir_frame_plane &p = planes[blockIdx.z];
   unsigned tile = blockIdx.x * blockDim.x + threadIdx.x;
   bool active = false;
   if (tile < p.bins.tiles_x * p.bins.tiles_y) {
      for (unsigned range = 0; range < max(p.raster_ranges, 1u); range++) {
         const ir_bins &bins = planes[range].bins;
         unsigned regions = bins.regions_x * bins.regions_y;
         if (bins.tiles[tile] != bins.tiles[tile + 1] ||
             bins.offsets[regions * bins.chunks] != bins.offsets[(regions + 1) * bins.chunks]) {
            active = true;
            break;
         }
      }
   }
   /* Tiles are independent raster blocks; only the primitive order within
    * each tile matters. Compact each 256-thread block with one reservation,
    * rather than contending on a single atomic for every active tile. */
   __shared__ unsigned totals[4], first;
   unsigned lane = threadIdx.x & 63u, wave = threadIdx.x >> 6;
   unsigned long long ballot = __ballot(active);
   unsigned rank = __popcll(ballot & (~0ull >> (63 - lane)));
   if (!lane)
      totals[wave] = __popcll(ballot);
   __syncthreads();
   if (!threadIdx.x) {
      unsigned count = totals[0] + totals[1] + totals[2] + totals[3];
      first = count ? atomicAdd((unsigned *)p.active_tile_count, count) : 0;
   }
   for (unsigned previous = 0; previous < wave; previous++)
      rank += totals[previous];
   __syncthreads();
   if (active)
      ((unsigned *)p.active_tiles)[first + rank - 1] = tile;
}
#endif
