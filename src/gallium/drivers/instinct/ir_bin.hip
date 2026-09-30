static __device__ bool
ir_bin_contains(const ir_bin_bounds &b, unsigned x, unsigned y)
{
   return x >= b.minx && x < b.maxx && y >= b.miny && y < b.maxy;
}

static __device__ bool
ir_bin_region(const ir_bin_bounds &b, unsigned region, const ir_bins &bins)
{
   if (b.minx == b.maxx || b.miny == b.maxy)
      return false;
   unsigned x0 = b.minx / 8, y0 = b.miny / 8;
   unsigned x1 = (b.maxx + 7) / 8, y1 = (b.maxy + 7) / 8;
   bool large = (unsigned long long)(x1 - x0) * (y1 - y0) > IR_BIN_MAX_REGIONS;
   if (region == bins.regions_x * bins.regions_y)
      return large;
   unsigned x = region % bins.regions_x, y = region / bins.regions_x;
   return !large && x >= x0 && x < x1 && y >= y0 && y < y1;
}

/* Inclusive rank, shared by counting and stable scattering. */
static __device__ unsigned
ir_bin_rank(bool hit, unsigned *scan)
{
   unsigned lane = threadIdx.x;
   scan[lane] = hit;
   __syncthreads();
   for (unsigned step = 1; step < IR_BIN_CHUNK; step *= 2) {
      unsigned add = lane >= step ? scan[lane - step] : 0;
      __syncthreads();
      scan[lane] += add;
      __syncthreads();
   }
   return scan[lane];
}

extern "C" __global__ void
ir_bin_bounds_kernel(const ir_primitive *primitives, const ir_epoch_command *commands,
                      ir_bins bins, ir_raster_state epoch_state)
{
   unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
   if (i >= bins.count)
      return;
   const ir_primitive &p = primitives[bins.first + i];
   const ir_epoch_command &cmd = commands[p.command];
   const ir_raster_state &state = cmd.state;
   if (cmd.clear) {
      const ir_epoch_clear &c = cmd.c;
      bins.bounds[i] = {c.x / 16, c.y / 16,
                        (c.x + c.width + 15) / 16, (c.y + c.height + 15) / 16};
      return;
   }
   float minx = state.width, miny = state.height, maxx = 0.f, maxy = 0.f;
   for (unsigned t = 0; t < p.count; t++) {
      for (unsigned j = 0; j < 3; j++) {
         minx = fminf(minx, p.triangles[t].sx[j]);
         miny = fminf(miny, p.triangles[t].sy[j]);
         maxx = fmaxf(maxx, p.triangles[t].sx[j]);
         maxy = fmaxf(maxy, p.triangles[t].sy[j]);
      }
   }
   /* Expand by one pixel before rounding: coverage uses snapped subpixels. */
   int x0 = max(0, (int)floorf(minx) - 1);
   int y0 = max(0, (int)floorf(miny) - 1);
   int x1 = min((int)state.width, (int)ceilf(maxx) + 1);
   int y1 = min((int)state.height, (int)ceilf(maxy) + 1);
   if (state.scissor_enable) {
      x0 = max(x0, (int)state.scissor_minx);
      y0 = max(y0, (int)state.scissor_miny);
      x1 = min(x1, (int)state.scissor_maxx);
      y1 = min(y1, (int)state.scissor_maxy);
   }
   ir_bin_bounds b = {};
   if (p.count && x0 < x1 && y0 < y1)
      b = {(unsigned)x0 / 16, (unsigned)y0 / 16,
           ((unsigned)x1 + 15) / 16, ((unsigned)y1 + 15) / 16};
   bins.bounds[i] = b;
}

/* One contiguous primitive chunk per block, with ranks in input order. */
extern "C" __global__ void
ir_bin_coarse_kernel(ir_bins bins, bool scatter, const unsigned *error)
{
   __shared__ unsigned scan[IR_BIN_CHUNK];
   if (*error)
      return;
   unsigned chunk = blockIdx.x % bins.chunks;
   unsigned region = blockIdx.x / bins.chunks;
   unsigned i = chunk * IR_BIN_CHUNK + threadIdx.x;
   bool hit = i < bins.count && ir_bin_region(bins.bounds[i], region, bins);
   unsigned rank = ir_bin_rank(hit, scan);
   if (scatter) {
      if (hit)
         bins.coarse[bins.offsets[blockIdx.x] + rank - 1] = bins.first + i;
   } else if (threadIdx.x == IR_BIN_CHUNK - 1) {
      bins.counts[blockIdx.x] = rank;
   }
}

/* Bounded batches keep this prefix small; totals and addresses stay 64-bit. */
extern "C" __global__ void
ir_bin_prefix_kernel(ir_bins bins, bool fine, unsigned *error)
{
   if (blockIdx.x || threadIdx.x || *error)
      return;
   unsigned n = fine ? bins.tiles_x * bins.tiles_y :
      (bins.regions_x * bins.regions_y + 1) * bins.chunks;
   unsigned long long sum = 0;
   for (unsigned i = 0; i < n; i++) {
      unsigned long long count = fine ? bins.tiles[i] : bins.counts[i];
      if (fine)
         bins.tiles[i] = sum;
      else
         bins.offsets[i] = sum;
      sum += count;
   }
   unsigned long long capacity = (unsigned long long)bins.count *
      (fine ? min(bins.tiles_x * bins.tiles_y, IR_BIN_MAX_REGIONS * 64u) :
              IR_BIN_MAX_REGIONS + 1);
   if (sum > capacity)
      atomicOr(error, IR_RASTER_ERROR_RANGE);
   if (fine)
      bins.tiles[n] = sum;
   else
      bins.offsets[n] = sum;
}

extern "C" __global__ void
ir_bin_fine_kernel(ir_bins bins, bool scatter, const unsigned *error)
{
   __shared__ unsigned scan[IR_BIN_CHUNK];
   if (*error)
      return;
   unsigned tile = blockIdx.x;
   unsigned x = tile % bins.tiles_x, y = tile / bins.tiles_x;
   unsigned region = (y / 8) * bins.regions_x + x / 8;
   unsigned long long begin = bins.offsets[region * bins.chunks];
   unsigned long long end = bins.offsets[(region + 1) * bins.chunks];
   unsigned long long written = 0;
   for (unsigned long long base = begin; base < end; base += IR_BIN_CHUNK) {
      unsigned long long at = base + threadIdx.x;
      unsigned id = at < end ? bins.coarse[at] : bins.first;
      bool hit = at < end && ir_bin_contains(bins.bounds[id - bins.first], x, y);
      unsigned rank = ir_bin_rank(hit, scan);
      if (scatter && hit)
         bins.fine[bins.tiles[tile] + written + rank - 1] = id;
      written += scan[IR_BIN_CHUNK - 1];
      __syncthreads();
   }
   if (!scatter && threadIdx.x == 0)
      bins.tiles[tile] = written;
}
