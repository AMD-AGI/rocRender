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
   unsigned thread = threadIdx.x;
   unsigned lane = thread & 63;
   unsigned wave = thread >> 6;
   unsigned long long ballot = __ballot(hit);
   unsigned rank = __popcll(ballot & (~0ull >> (63 - lane)));
   /* Four wave totals occupy the tail of the existing scan storage. Every
    * lane reads them before replacing that storage with its inclusive rank.
    */
   if (!lane)
      scan[IR_BIN_CHUNK - 4 + wave] = __popcll(ballot);
   __syncthreads();
   for (unsigned previous = 0; previous < wave; previous++)
      rank += scan[IR_BIN_CHUNK - 4 + previous];
   __syncthreads();
   scan[thread] = rank;
   __syncthreads();
   return rank;
}

extern "C" __global__ void
ir_bin_bounds_kernel(const ir_frame_plane *planes)
{
   const ir_frame_plane &plane = planes[blockIdx.z];
   const unsigned char *arena = plane.arena;
   const ir_primitive *primitives = plane.primitives;
   const ir_epoch_command *commands = plane.commands;
   const ir_bins &bins = plane.bins;
   unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
   if (i >= bins.count)
      return;
   const ir_primitive &p = primitives[bins.first + i];
   const ir_epoch_command &cmd = commands[p.command];
   const ir_raster_state &state = cmd.state;
   if (cmd.clear) {
      const ir_epoch_clear &c = cmd.c;
      bins.bounds[i] = {c.x / 16, c.y / bins.tile_height,
                        (c.x + c.width + 15) / 16, (c.y + c.height + bins.tile_height - 1) / bins.tile_height, 0};
      return;
   }
   /* Empty/OOB-routed primitives must not index their viewport snapshot. */
   if (!p.count) {
      bins.bounds[i] = {};
      return;
   }
   float minx = __builtin_inff(), miny = __builtin_inff();
   float maxx = -__builtin_inff(), maxy = -__builtin_inff();
   for (unsigned t = 0; t < p.count; t++) {
      for (unsigned j = 0; j < 3; j++) {
         minx = fminf(minx, p.triangles[t].sx[j]);
         miny = fminf(miny, p.triangles[t].sy[j]);
         maxx = fmaxf(maxx, p.triangles[t].sx[j]);
         maxy = fmaxf(maxy, p.triangles[t].sy[j]);
      }
   }
   /* Include snapped coverage and the width of native lines/points. */
   float size = p.raster_kind == IR_PRIMITIVE_POINT ? p.point_size :
                p.raster_kind != state.primitive_kind ? state.polygon_line_width : state.primitive_size;
   int margin = p.raster_kind == IR_PRIMITIVE_TRIANGLE ? 1 :
                (int)ceilf(size * 0.5f) + 1;
   int x0 = max(0, (int)floorf(minx) - margin);
   int y0 = max(0, (int)floorf(miny) - margin);
   int x1 = min((int)state.width, (int)ceilf(maxx) + margin);
   int y1 = min((int)state.height, (int)ceilf(maxy) + margin);
   if (state.scissor_enable && cmd.viewports) {
      const ir_viewport_state &viewport = ((const ir_viewport_state *)(arena + cmd.viewports))[p.viewport];
      x0 = max(x0, (int)viewport.minx);
      y0 = max(y0, (int)viewport.miny);
      x1 = min(x1, (int)viewport.maxx);
      y1 = min(y1, (int)viewport.maxy);
   }
   ir_bin_bounds b = {};
   if (p.count && x0 < x1 && y0 < y1)
      b = {(unsigned)x0 / 16, (unsigned)y0 / bins.tile_height,
           ((unsigned)x1 + 15) / 16, ((unsigned)y1 + bins.tile_height - 1) / bins.tile_height, p.layer};
   bins.bounds[i] = b;
}

/* One contiguous primitive chunk per block, with ranks in input order. */
extern "C" __global__ void
ir_bin_coarse_kernel(const ir_frame_plane *planes, bool scatter)
{
   const ir_frame_plane &plane = planes[blockIdx.z];
   const ir_bins &bins = plane.bins;
   const unsigned *error = plane.error;
   if (blockIdx.x >= (bins.regions_x * bins.regions_y + 1) * bins.chunks)
      return;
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

/* Counts above capacity saturate, so malformed inputs cannot wrap a prefix. */
static __device__ unsigned long long
ir_bin_scan_add(unsigned long long a, unsigned long long b,
                unsigned long long limit)
{
   return a >= limit || b >= limit - a ? limit : a + b;
}

extern "C" __global__ void
ir_bin_prefix_kernel(const ir_frame_plane *planes, bool fine, bool totals)
{
   const ir_frame_plane &plane = planes[blockIdx.z];
   const ir_bins &bins = plane.bins;
   unsigned *error = plane.error;
   __shared__ unsigned long long waves[4];
   /* Do not branch on the shared error flag here: another block may set it. */
   unsigned n = fine ? bins.tiles_x * bins.tiles_y :
      (bins.regions_x * bins.regions_y + 1) * bins.chunks;
   unsigned blocks = (n + IR_BIN_SCAN_BLOCK - 1) / IR_BIN_SCAN_BLOCK;
   /* The aggregate x grid is padded; exit uniformly before any barrier. */
   if ((totals && blocks <= 1) || blockIdx.x >= (totals ? 1u : blocks))
      return;
   unsigned length = totals ? blocks : n;
   unsigned first = blockIdx.x * IR_BIN_SCAN_BLOCK + threadIdx.x * 16;
   unsigned long long *output = totals ? bins.scan : fine ? bins.tiles : bins.offsets;
   unsigned long long capacity = (unsigned long long)bins.count *
      (fine ? min(bins.tiles_x * bins.tiles_y, IR_BIN_MAX_REGIONS * 64u) :
              IR_BIN_MAX_REGIONS + 1);
   unsigned long long limit = capacity + 1;
   unsigned long long values[16], sum = 0;

   /* Load each segment before overwriting in-place fine counts or block totals. */
   for (unsigned j = 0; j < 16; j++) {
      unsigned i = first + j;
      values[j] = i >= length ? 0 : totals ? bins.scan[i] :
                  fine ? bins.tiles[i] : bins.counts[i];
      sum = ir_bin_scan_add(sum, values[j], limit);
   }
   unsigned long long inclusive = sum;
   unsigned lane = threadIdx.x & 63u;
   for (unsigned step = 1; step < 64; step *= 2) {
      unsigned long long other = __shfl_up(inclusive, step, 64);
      if (lane >= step)
         inclusive = ir_bin_scan_add(other, inclusive, limit);
   }
   unsigned wave = threadIdx.x / 64;
   if (lane == 63)
      waves[wave] = inclusive;
   __syncthreads();
   unsigned long long prefix = 0;
   for (unsigned w = 0; w < wave; w++)
      prefix = ir_bin_scan_add(prefix, waves[w], limit);
   unsigned long long previous = __shfl_up(inclusive, 1, 64);
   if (lane)
      prefix = ir_bin_scan_add(prefix, previous, limit);

   for (unsigned j = 0; j < 16 && first + j < length; j++) {
      output[first + j] = prefix;
      prefix = ir_bin_scan_add(prefix, values[j], limit);
   }
   if (threadIdx.x == 255) {
      unsigned long long total = 0;
      for (unsigned w = 0; w < 4; w++)
         total = ir_bin_scan_add(total, waves[w], limit);
      if (total > capacity)
         atomicOr(error, IR_RASTER_ERROR_RANGE);
      if (totals || blocks <= 1) {
         if (fine)
            bins.tiles[n] = total;
         else
            bins.offsets[n] = total;
      } else {
         bins.scan[blockIdx.x] = total;
      }
   }
}

extern "C" __global__ void
ir_bin_prefix_add_kernel(const ir_frame_plane *planes, bool fine)
{
   const ir_frame_plane &plane = planes[blockIdx.z];
   const ir_bins &bins = plane.bins;
   const unsigned *error = plane.error;
   if (*error)
      return;
   unsigned n = fine ? bins.tiles_x * bins.tiles_y :
      (bins.regions_x * bins.regions_y + 1) * bins.chunks;
   if (n <= IR_BIN_SCAN_BLOCK)
      return;
   unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
   if (i < n) {
      unsigned long long *output = fine ? bins.tiles : bins.offsets;
      output[i] += bins.scan[i / IR_BIN_SCAN_BLOCK];
   }
}

extern "C" __global__ void
ir_bin_fine_kernel(const ir_frame_plane *planes, bool scatter)
{
   const ir_frame_plane &plane = planes[blockIdx.z];
   const ir_bins &bins = plane.bins;
   const unsigned *error = plane.error;
   /* One block per 8x8-tile region: tiles only consult their region's
    * coarse list, so empty regions finish without touching their tiles' lists
    * beyond zero counts. */
   if (blockIdx.x >= bins.regions_x * bins.regions_y)
      return;
   __shared__ unsigned scan[IR_BIN_CHUNK];
   if (*error)
      return;
   unsigned region = blockIdx.x;
   unsigned long long begin = bins.offsets[region * bins.chunks];
   unsigned long long end = bins.offsets[(region + 1) * bins.chunks];
   unsigned rx = region % bins.regions_x, ry = region / bins.regions_x;
   for (unsigned y = ry * 8; y < min(ry * 8 + 8, bins.tiles_y); y++) {
      for (unsigned x = rx * 8; x < min(rx * 8 + 8, bins.tiles_x); x++) {
         unsigned tile = y * bins.tiles_x + x;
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
   }
}
