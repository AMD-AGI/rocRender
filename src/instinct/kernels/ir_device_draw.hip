/* SPDX-License-Identifier: MIT */
#if IR_DEVICE_INDIRECT_RASTER
extern "C" __global__ void
ir_bin_active_tiles(ir_frame_plane *planes)
{
   ir_frame_plane &p = planes[blockIdx.z];
   unsigned tile = blockIdx.x * blockDim.x + threadIdx.x;
   if (tile >= p.bins.tiles_x * p.bins.tiles_y)
      return;
   for (unsigned range = 0; range < max(p.raster_ranges, 1u); range++) {
      const ir_bins &bins = planes[range].bins;
      unsigned regions = bins.regions_x * bins.regions_y;
      if (bins.tiles[tile] != bins.tiles[tile + 1] ||
          bins.offsets[regions * bins.chunks] != bins.offsets[(regions + 1) * bins.chunks]) {
         unsigned index = atomicAdd((unsigned *)p.active_tile_count, 1u);
         ((unsigned *)p.active_tiles)[index] = tile;
         break;
      }
   }
}
#endif
