/* SPDX-License-Identifier: MIT */
extern "C" __global__ void
ir_bin_active_tiles(ir_frame_plane *planes)
{
   ir_frame_plane &p = planes[blockIdx.z];
   unsigned tile = blockIdx.x * blockDim.x + threadIdx.x;
   if (tile >= p.bins.tiles_x * p.bins.tiles_y)
      return;
   unsigned regions = p.bins.regions_x * p.bins.regions_y;
   if (p.bins.tiles[tile] != p.bins.tiles[tile + 1] ||
       p.bins.offsets[regions * p.bins.chunks] != p.bins.offsets[(regions + 1) * p.bins.chunks]) {
      unsigned index = atomicAdd((unsigned *)p.active_tile_count, 1u);
      ((unsigned *)p.active_tiles)[index] = tile;
   }
}
