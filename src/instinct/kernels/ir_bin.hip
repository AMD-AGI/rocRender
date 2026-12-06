/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

static __device__ bool
ir_bin_contains(const ir_bin_bounds &b, unsigned x, unsigned y)
{
   return x >= b.minx && x < b.maxx && y >= b.miny && y < b.maxy;
}

template<bool Compact>
static __device__ __forceinline__ void
ir_bin_compute_bounds(const typename ir_bin_policy<Compact>::Plane &entry, unsigned i)
{
   using Policy = ir_bin_policy<Compact>;
   const ir_frame_plane &plane = Policy::parent(entry);
   const unsigned char *arena = plane.arena;
   const ir_primitive *primitives = plane.primitives;
   const ir_epoch_command *commands = plane.commands;
   const ir_bins &bins = Policy::bins(entry);
   if (i >= bins.count)
      return;
   const ir_primitive &p = primitives[ir_bin_original_id<Compact>(Policy::ids(entry), bins.first + i)];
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

template<bool Compact>
static __device__ __forceinline__ void
ir_bin_bounds_kernel_body(const typename ir_bin_policy<Compact>::Plane *planes)
{
   ir_bin_compute_bounds<Compact>(planes[blockIdx.z], blockIdx.x * blockDim.x + threadIdx.x);
}

extern "C" __global__ void
ir_bin_bounds_kernel(const ir_frame_plane *planes)
{
   ir_bin_bounds_kernel_body<false>(planes);
}

/* Bounds and histogram initialization have no dependency on one another. */
template<bool Compact>
static __device__ __forceinline__ void
ir_bin_bounds_clear_kernel_body(const typename ir_bin_policy<Compact>::Plane *planes)
{
   if constexpr (Compact) {
      if (!ir_bin_policy<Compact>::bins(planes[blockIdx.z]).count) return;
   }
   using Policy = ir_bin_policy<Compact>;
   const auto &entry = planes[blockIdx.z];
   const ir_frame_plane &plane = Policy::parent(entry);
   unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
   ir_bin_compute_bounds<Compact>(entry, i);
   const ir_bins &bins = Policy::bins(entry);
   if (!*plane.error && i < (bins.regions_x * bins.regions_y + 1) * bins.chunks)
      bins.counts[i] = 0;
}

extern "C" __global__ void
ir_bin_bounds_clear_kernel(const ir_frame_plane *planes)
{
   ir_bin_bounds_clear_kernel_body<false>(planes);
}

/* The histogram remains region-major, including zero entries in empty regions. */
extern "C" __global__ void
ir_bin_count_clear_kernel(const ir_frame_plane *planes)
{
   const ir_frame_plane &plane = planes[blockIdx.z];
   const ir_bins &bins = plane.bins;
   unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
   if (!*plane.error && i < (bins.regions_x * bins.regions_y + 1) * bins.chunks)
      bins.counts[i] = 0;
}

/* A chunk emits only touched regions. Sorting (region, thread) makes the
 * scatter stable independently of atomic arrival order in the count pass.
 * Compact the pairs first so tiny primitives need only a small LDS sort.
 */
template<bool Compact>
static __device__ __forceinline__ void
ir_bin_coarse_kernel_body(const typename ir_bin_policy<Compact>::Plane *planes, bool scatter)
{
   if constexpr (Compact) {
      if (!ir_bin_policy<Compact>::bins(planes[blockIdx.z]).count) return;
   }
   using Policy = ir_bin_policy<Compact>;
   const auto &entry = planes[blockIdx.z];
   const ir_frame_plane &plane = Policy::parent(entry);
   const ir_bins &bins = Policy::bins(entry);
   if (blockIdx.x >= bins.chunks || *plane.error)
      return;
   __shared__ unsigned long long pairs[IR_BIN_CHUNK * IR_BIN_MAX_REGIONS];
   __shared__ unsigned waves[256 / IR_WAVE_SIZE];
   unsigned thread = threadIdx.x, i = blockIdx.x * IR_BIN_CHUNK + thread;
   ir_bin_bounds b = i < bins.count ? bins.bounds[i] : ir_bin_bounds{};
   unsigned x0 = b.minx / 8, y0 = b.miny / 8;
   unsigned x1 = (b.maxx + 7) / 8, y1 = (b.maxy + 7) / 8;
   bool large = (unsigned long long)(x1 - x0) * (y1 - y0) > IR_BIN_MAX_REGIONS;
   unsigned entries = 0;
   if (b.minx != b.maxx && b.miny != b.maxy)
      entries = large ? 1 : (min(x1, bins.regions_x) - min(x0, bins.regions_x)) *
                           (min(y1, bins.regions_y) - min(y0, bins.regions_y));
   unsigned inclusive = entries, lane = thread & (IR_WAVE_SIZE - 1u), wave = thread / IR_WAVE_SIZE;
   if (scatter) {
      for (unsigned step = 1; step < IR_WAVE_SIZE; step *= 2) {
         unsigned other = __shfl_up(inclusive, step, IR_WAVE_SIZE);
         if (lane >= step)
            inclusive += other;
      }
      if (lane == IR_WAVE_SIZE - 1)
         waves[wave] = inclusive;
      __syncthreads();
   }
   unsigned first = inclusive - entries, total = 0;
   if (scatter) {
      for (unsigned w = 0; w < 256 / IR_WAVE_SIZE; w++) {
         if (w < wave)
            first += waves[w];
         total += waves[w];
      }
   }
   unsigned width = min(x1, bins.regions_x) - min(x0, bins.regions_x);
   for (unsigned j = 0; j < entries; j++) {
      unsigned region = large ? bins.regions_x * bins.regions_y :
         (y0 + j / width) * bins.regions_x + x0 + j % width;
      if (scatter)
         pairs[first + j] = ((unsigned long long)region << 8) | thread;
      else
         atomicAdd(&bins.counts[region * bins.chunks + blockIdx.x], 1u);
   }
   if (!scatter)
      return;
   unsigned length = 1;
   while (length < total)
      length *= 2;
   for (unsigned j = total + thread; j < length; j += IR_BIN_CHUNK)
      pairs[j] = ~0ull;
   __syncthreads();
   for (unsigned size = 2; size <= length; size *= 2) {
      for (unsigned stride = size / 2; stride; stride /= 2) {
         for (unsigned j = thread; j < length; j += IR_BIN_CHUNK) {
            unsigned other = j ^ stride;
            if (other > j) {
               unsigned long long a = pairs[j], b = pairs[other];
               bool ascending = !(j & size);
               pairs[j] = ascending ? min(a, b) : max(a, b);
               pairs[other] = ascending ? max(a, b) : min(a, b);
            }
         }
         __syncthreads();
      }
   }
   for (unsigned j = thread; j < total; j += IR_BIN_CHUNK) {
      unsigned long long pair = pairs[j];
      unsigned region = pair >> 8;
      unsigned lo = 0, hi = j;
      while (lo < hi) {
         unsigned mid = lo + (hi - lo) / 2;
         if ((pairs[mid] >> 8) < region)
            lo = mid + 1;
         else
            hi = mid;
      }
      bins.coarse[bins.offsets[region * bins.chunks + blockIdx.x] + j - lo] =
         bins.first + blockIdx.x * IR_BIN_CHUNK + (unsigned)(pair & 255);
   }
}

extern "C" __global__ void
ir_bin_coarse_kernel(const ir_frame_plane *planes, bool scatter)
{
   ir_bin_coarse_kernel_body<false>(planes, scatter);
}

/* Counts above capacity saturate, so malformed inputs cannot wrap a prefix. */
static __device__ unsigned long long
ir_bin_scan_add(unsigned long long a, unsigned long long b,
                unsigned long long limit)
{
   return a >= limit || b >= limit - a ? limit : a + b;
}

template<bool Compact>
static __device__ __forceinline__ void
ir_bin_prefix_kernel_body(const typename ir_bin_policy<Compact>::Plane *planes, bool fine, bool totals)
{
   if constexpr (Compact) {
      if (!ir_bin_policy<Compact>::bins(planes[blockIdx.z]).count) return;
   }
   using Policy = ir_bin_policy<Compact>;
   const auto &entry = planes[blockIdx.z];
   const ir_frame_plane &plane = Policy::parent(entry);
   const ir_bins &bins = Policy::bins(entry);
   unsigned *error = plane.error;
   __shared__ unsigned long long waves[256 / IR_WAVE_SIZE];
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
   unsigned lane = threadIdx.x & (IR_WAVE_SIZE - 1u);
   for (unsigned step = 1; step < IR_WAVE_SIZE; step *= 2) {
      unsigned long long other = __shfl_up(inclusive, step, IR_WAVE_SIZE);
      if (lane >= step)
         inclusive = ir_bin_scan_add(other, inclusive, limit);
   }
   unsigned wave = threadIdx.x / IR_WAVE_SIZE;
   if (lane == IR_WAVE_SIZE - 1)
      waves[wave] = inclusive;
   __syncthreads();
   unsigned long long prefix = 0;
   for (unsigned w = 0; w < wave; w++)
      prefix = ir_bin_scan_add(prefix, waves[w], limit);
   unsigned long long previous = __shfl_up(inclusive, 1, IR_WAVE_SIZE);
   if (lane)
      prefix = ir_bin_scan_add(prefix, previous, limit);

   for (unsigned j = 0; j < 16 && first + j < length; j++) {
      output[first + j] = prefix;
      prefix = ir_bin_scan_add(prefix, values[j], limit);
   }
   if (threadIdx.x == 255) {
      unsigned long long total = 0;
      for (unsigned w = 0; w < 256 / IR_WAVE_SIZE; w++)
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
ir_bin_prefix_kernel(const ir_frame_plane *planes, bool fine, bool totals)
{
   ir_bin_prefix_kernel_body<false>(planes, fine, totals);
}

template<bool Compact>
static __device__ __forceinline__ void
ir_bin_prefix_add_kernel_body(const typename ir_bin_policy<Compact>::Plane *planes, bool fine)
{
   if constexpr (Compact) {
      if (!ir_bin_policy<Compact>::bins(planes[blockIdx.z]).count) return;
   }
   using Policy = ir_bin_policy<Compact>;
   const auto &entry = planes[blockIdx.z];
   const ir_frame_plane &plane = Policy::parent(entry);
   const ir_bins &bins = Policy::bins(entry);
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
ir_bin_prefix_add_kernel(const ir_frame_plane *planes, bool fine)
{
   ir_bin_prefix_add_kernel_body<false>(planes, fine);
}

/* Tile membership bitmaps encode input positions, not atomic arrival order.
 * Each coarse entry is loaded once per chunk and emits only covered tiles.
 */
template<bool Compact>
static __device__ __forceinline__ void
ir_bin_fine_kernel_body(const typename ir_bin_policy<Compact>::Plane *planes, bool scatter)
{
   if constexpr (Compact) {
      if (!ir_bin_policy<Compact>::bins(planes[blockIdx.z]).count) return;
   }
   using Policy = ir_bin_policy<Compact>;
   const auto &entry = planes[blockIdx.z];
   const ir_frame_plane &plane = Policy::parent(entry);
   const ir_bins &bins = Policy::bins(entry);
   if (blockIdx.x >= bins.regions_x * bins.regions_y || *plane.error)
      return;
   __shared__ unsigned long long hits[64][256 / IR_WAVE_SIZE];
   __shared__ unsigned long long written[64];
   unsigned thread = threadIdx.x, lane = thread & (IR_WAVE_SIZE - 1u), wave = thread / IR_WAVE_SIZE;
   unsigned region = blockIdx.x;
   if (bins.sparse) {
      if (blockIdx.x >= *plane.active_region_count)
         return;
      region = plane.active_regions[blockIdx.x];
   }
   unsigned rx = (region % bins.regions_x) * 8;
   unsigned ry = (region / bins.regions_x) * 8;
   unsigned long long begin = bins.offsets[region * bins.chunks];
   unsigned long long end = bins.offsets[(region + 1) * bins.chunks];
   if (thread < 64)
      written[thread] = 0;
   __syncthreads();
   for (unsigned long long base = begin; base < end; base += IR_BIN_CHUNK) {
      for (unsigned j = thread; j < 64 * (256 / IR_WAVE_SIZE); j += blockDim.x)
         hits[j / (256 / IR_WAVE_SIZE)][j % (256 / IR_WAVE_SIZE)] = 0;
      __syncthreads();
      unsigned long long at = base + thread;
      unsigned id = at < end ? bins.coarse[at] : bins.first;
      ir_bin_bounds b = at < end ? bins.bounds[id - bins.first] : ir_bin_bounds{};
      unsigned x0 = max(b.minx, rx), y0 = max(b.miny, ry);
      unsigned x1 = min(b.maxx, min(rx + 8, bins.tiles_x));
      unsigned y1 = min(b.maxy, min(ry + 8, bins.tiles_y));
      for (unsigned y = y0; y < y1; y++)
         for (unsigned x = x0; x < x1; x++)
            atomicOr(&hits[(y - ry) * 8 + x - rx][wave], 1ull << lane);
      __syncthreads();
      if (scatter) {
         for (unsigned y = y0; y < y1; y++) {
            for (unsigned x = x0; x < x1; x++) {
               unsigned local = (y - ry) * 8 + x - rx;
               unsigned rank = __popcll(hits[local][wave] & ((1ull << lane) - 1));
               for (unsigned w = 0; w < wave; w++)
                  rank += __popcll(hits[local][w]);
               unsigned tile = y * bins.tiles_x + x;
               bins.fine[bins.tiles[bins.sparse ? (size_t)tile * 2 : tile] + written[local] + rank] = id;
            }
         }
      }
      __syncthreads();
      if (thread < 64)
         for (unsigned w = 0; w < 256 / IR_WAVE_SIZE; w++)
            written[thread] += __popcll(hits[thread][w]);
      __syncthreads();
   }
   if (!scatter && thread < 64) {
      unsigned x = rx + thread % 8, y = ry + thread / 8;
      if (x < bins.tiles_x && y < bins.tiles_y) {
         unsigned tile = y * bins.tiles_x + x;
         if (bins.sparse) {
            unsigned long long count = written[thread];
            unsigned long long capacity = (unsigned long long)bins.count *
               min(bins.tiles_x * bins.tiles_y, IR_BIN_MAX_REGIONS * 64u);
            unsigned long long first = count ? atomicAdd(plane.fine_count, count) : 0;
            if (first > capacity || count > capacity - min(first, capacity)) {
               atomicOr(plane.error, IR_RASTER_ERROR_RANGE);
               first = count = 0;
            }
            bins.tiles[(size_t)tile * 2] = first;
            bins.tiles[(size_t)tile * 2 + 1] = first + count;
         } else {
            bins.tiles[tile] = written[thread];
         }
      }
   }
}

extern "C" __global__ void
ir_bin_fine_kernel(const ir_frame_plane *planes, bool scatter)
{
   ir_bin_fine_kernel_body<false>(planes, scatter);
}

/* One workgroup owns an entire bounded epoch. Histogram entries retain the
 * region-major/chunk-minor layout; scatter walks ids in increasing order, just
 * like the sorted coarse pairs and fine membership ranks in the general path.
 */
static __device__ void
ir_bin_small_prefix(unsigned long long *values, unsigned long long *scratch,
                    unsigned long long *output, unsigned n,
                    unsigned long long capacity, unsigned *error)
{
   unsigned long long limit = capacity + 1;
   for (unsigned step = 1; step < n; step *= 2) {
      for (unsigned i = threadIdx.x; i < n; i += blockDim.x)
         scratch[i] = i < step ? values[i] :
            ir_bin_scan_add(values[i - step], values[i], limit);
      __syncthreads();
      unsigned long long *swap = values; values = scratch; scratch = swap;
   }
   for (unsigned i = threadIdx.x; i < n; i += blockDim.x)
      output[i] = i ? values[i - 1] : 0;
   if (!threadIdx.x) {
      output[n] = n ? values[n - 1] : 0;
      if (output[n] > capacity)
         atomicOr(error, IR_RASTER_ERROR_RANGE);
   }
   __syncthreads();
}

static __device__ bool
ir_bin_small_region(const ir_bin_bounds &b, const ir_bins &bins, unsigned region)
{
   if (b.minx == b.maxx || b.miny == b.maxy)
      return false;
   unsigned x0 = b.minx / 8, y0 = b.miny / 8;
   unsigned x1 = (b.maxx + 7) / 8, y1 = (b.maxy + 7) / 8;
   bool large = (unsigned long long)(x1 - x0) * (y1 - y0) > IR_BIN_MAX_REGIONS;
   if (region == bins.regions_x * bins.regions_y)
      return large;
   return !large && region % bins.regions_x >= x0 && region % bins.regions_x < x1 &&
          region / bins.regions_x >= y0 && region / bins.regions_x < y1;
}

extern "C" __global__ void
ir_bin_small_kernel(const ir_frame_plane *planes)
{
   const ir_frame_plane &plane = planes[blockIdx.z];
   if (plane.vb_post && *plane.vb_post) return;
   const ir_bins &bins = plane.bins;
   extern __shared__ unsigned long long storage[];
   unsigned histogram = (bins.regions_x * bins.regions_y + 1) * bins.chunks;
   unsigned tiles = bins.tiles_x * bins.tiles_y;
   unsigned long long *scratch = storage + max(histogram, tiles);
   for (unsigned i = threadIdx.x; i < bins.count; i += blockDim.x)
      ir_bin_compute_bounds<false>(plane, i);
   __syncthreads();
   if (*plane.error)
      return;
   for (unsigned h = threadIdx.x; h < histogram; h += blockDim.x) {
      unsigned region = h / bins.chunks, chunk = h % bins.chunks, total = 0;
      for (unsigned i = chunk * IR_BIN_CHUNK; i < min((chunk + 1) * IR_BIN_CHUNK, bins.count); i++)
         total += ir_bin_small_region(bins.bounds[i], bins, region);
      bins.counts[h] = total;
      storage[h] = total;
   }
   __syncthreads();
   ir_bin_small_prefix(storage, scratch, bins.offsets, histogram,
                       (unsigned long long)bins.count * (IR_BIN_MAX_REGIONS + 1), plane.error);
   if (*plane.error)
      return;
   for (unsigned h = threadIdx.x; h < histogram; h += blockDim.x) {
      unsigned region = h / bins.chunks, chunk = h % bins.chunks;
      unsigned long long at = bins.offsets[h];
      for (unsigned i = chunk * IR_BIN_CHUNK; i < min((chunk + 1) * IR_BIN_CHUNK, bins.count); i++)
         if (ir_bin_small_region(bins.bounds[i], bins, region))
            bins.coarse[at++] = bins.first + i;
   }
   __syncthreads();
   for (unsigned tile = threadIdx.x; tile < tiles; tile += blockDim.x) {
      unsigned x = tile % bins.tiles_x, y = tile / bins.tiles_x;
      unsigned region = (y / 8) * bins.regions_x + x / 8, total = 0;
      for (unsigned long long at = bins.offsets[region * bins.chunks];
           at < bins.offsets[(region + 1) * bins.chunks]; at++)
         total += ir_bin_contains(bins.bounds[bins.coarse[at] - bins.first], x, y);
      storage[tile] = total;
   }
   __syncthreads();
   ir_bin_small_prefix(storage, scratch, bins.tiles, tiles,
                       (unsigned long long)bins.count * min(tiles, IR_BIN_MAX_REGIONS * 64u), plane.error);
   if (*plane.error)
      return;
   for (unsigned tile = threadIdx.x; tile < tiles; tile += blockDim.x) {
      unsigned x = tile % bins.tiles_x, y = tile / bins.tiles_x;
      unsigned region = (y / 8) * bins.regions_x + x / 8;
      unsigned long long out = bins.tiles[tile];
      for (unsigned long long at = bins.offsets[region * bins.chunks];
           at < bins.offsets[(region + 1) * bins.chunks]; at++) {
         unsigned id = bins.coarse[at];
         if (ir_bin_contains(bins.bounds[id - bins.first], x, y))
            bins.fine[out++] = id;
      }
   }
}

#if IR_COMPACT_BIN_VARIANTS
extern "C" __global__ void
ir_bin_bounds_kernel_compact(const ir_compact_plane *planes)
{
   ir_bin_bounds_kernel_body<true>(planes);
}

extern "C" __global__ void
ir_bin_bounds_clear_kernel_compact(const ir_compact_plane *planes)
{
   ir_bin_bounds_clear_kernel_body<true>(planes);
}

extern "C" __global__ void
ir_bin_coarse_kernel_compact(const ir_compact_plane *planes, bool scatter)
{
   ir_bin_coarse_kernel_body<true>(planes, scatter);
}

extern "C" __global__ void
ir_bin_prefix_kernel_compact(const ir_compact_plane *planes, bool fine, bool totals)
{
   ir_bin_prefix_kernel_body<true>(planes, fine, totals);
}

extern "C" __global__ void
ir_bin_prefix_add_kernel_compact(const ir_compact_plane *planes, bool fine)
{
   ir_bin_prefix_add_kernel_body<true>(planes, fine);
}

extern "C" __global__ void
ir_bin_fine_kernel_compact(const ir_compact_plane *planes, bool scatter)
{
   ir_bin_fine_kernel_body<true>(planes, scatter);
}
/* The compaction launches contain exactly 256 threads, in native waves. */
static_assert(IR_BIN_CHUNK == 256, "compaction requires 256-thread chunks");

/* Count original slots after setup has completed in the same stream. No
 * geometry/state is copied, and padded lanes never read a primitive slot. */
static __device__ __forceinline__ void
ir_bin_compact_count_body(const ir_compact_plane *planes)
{
   const ir_compact_plane &p = planes[0];
   unsigned i = blockIdx.x * 256 + threadIdx.x;
   bool live = i < p.compact_capacity && (p.plane.bin_live ?
      (p.plane.bin_live[i / 64] & (1ull << (i & 63))) != 0 :
      p.plane.primitives[i].count != 0);
   __shared__ unsigned waves[256 / IR_WAVE_SIZE];
   unsigned lane = threadIdx.x & (IR_WAVE_SIZE - 1u), wave = threadIdx.x / IR_WAVE_SIZE;
   unsigned n = __popcll(__ballot(live));
   if (!lane) waves[wave] = n;
   __syncthreads();
   if (!threadIdx.x) {
      unsigned total = 0;
      for (unsigned w = 0; w < 256 / IR_WAVE_SIZE; w++)
         total += waves[w];
      p.compact_counts[blockIdx.x] = total;
   }
}

/* One block scans group totals in contiguous lane segments, not atomically
 * assigned output ranges. The scan is stable at original primitive order. */
static __device__ __forceinline__ void
ir_bin_compact_prefix_body(const ir_compact_plane *planes)
{
   const ir_compact_plane &p = planes[0];
   unsigned groups = (p.compact_capacity + 255) / 256;
   unsigned span = (groups + 255) / 256;
   unsigned first = threadIdx.x * span, end = min(first + span, groups);
   unsigned sum = 0;
   for (unsigned i = first; i < end; i++) sum += p.compact_counts[i];
   __shared__ unsigned sums[256];
   sums[threadIdx.x] = sum;
   __syncthreads();
   for (unsigned stride = 1; stride < 256; stride *= 2) {
      unsigned other = threadIdx.x >= stride ? sums[threadIdx.x - stride] : 0;
      __syncthreads();
      sums[threadIdx.x] += other;
      __syncthreads();
   }
   unsigned prefix = threadIdx.x ? sums[threadIdx.x - 1] : 0;
   for (unsigned i = first; i < end; i++) {
      p.compact_offsets[i] = prefix;
      prefix += p.compact_counts[i];
   }
   if (!threadIdx.x) *p.compact_total = sums[255];
}

static __device__ __forceinline__ void
ir_bin_compact_scatter_body(const ir_compact_plane *planes)
{
   const ir_compact_plane &p = planes[0];
   unsigned i = blockIdx.x * 256 + threadIdx.x;
   bool live = i < p.compact_capacity && (p.plane.bin_live ?
      (p.plane.bin_live[i / 64] & (1ull << (i & 63))) != 0 :
      p.plane.primitives[i].count != 0);
   unsigned lane = threadIdx.x & (IR_WAVE_SIZE - 1u), wave = threadIdx.x / IR_WAVE_SIZE;
   unsigned long long mask = __ballot(live);
   __shared__ unsigned waves[256 / IR_WAVE_SIZE];
   if (!lane) waves[wave] = __popcll(mask);
   __syncthreads();
   unsigned rank = __popcll(mask & ((1ull << lane) - 1));
   for (unsigned w = 0; w < wave; w++) rank += waves[w];
   if (live) p.compact_ids[p.compact_offsets[blockIdx.x] + rank] = i;

   /* Descriptor finalization and ID writes share a launch, NOT an in-kernel
    * global barrier. The next stream kernel waits for every scatter block. */
   unsigned ranges = (p.compact_capacity + IR_BIN_BATCH - 1) / IR_BIN_BATCH;
   if (i < ranges) {
      ir_bins bins = planes[i].plane.bins;
      unsigned total = *p.compact_total;
      bins.count = min(total - min(total, bins.first), IR_BIN_BATCH);
      bins.chunks = (bins.count + IR_BIN_CHUNK - 1) / IR_BIN_CHUNK;
      *planes[i].compact_bins = bins;
   }
}

extern "C" __global__ void
ir_bin_compact_count_compact(const ir_compact_plane *planes)
{
   ir_bin_compact_count_body(planes);
}

extern "C" __global__ void
ir_bin_compact_prefix_compact(const ir_compact_plane *planes)
{
   ir_bin_compact_prefix_body(planes);
}

extern "C" __global__ void
ir_bin_compact_scatter_compact(const ir_compact_plane *planes)
{
   ir_bin_compact_scatter_body(planes);
}

/* Initialize membership before setup, including whole jobs skipped by culling.
 * The bitmap follows global primitive slots, not command-local setup groups. */
extern "C" __global__ void
ir_bin_live_clear_batch(const ir_compact_plane *const *cameras)
{
   const ir_compact_plane &p = *cameras[blockIdx.z];
   unsigned word = blockIdx.x * blockDim.x + threadIdx.x;
   if (p.plane.bin_live && word < (p.compact_capacity + 63) / 64)
      p.plane.bin_live[word] = 0;
}

/* Cross-camera batches: z selects a camera's compact planes. Grids cover the
 * largest camera; smaller ones are guarded by compact_capacity. */
extern "C" __global__ void
ir_bin_compact_count_batch(const ir_compact_plane *const *cameras)
{
   /* compact_counts holds one entry per block of this camera only. */
   if (blockIdx.x >= (cameras[blockIdx.z]->compact_capacity + 255) / 256) return;
   ir_bin_compact_count_body(cameras[blockIdx.z]);
}

extern "C" __global__ void
ir_bin_compact_prefix_batch(const ir_compact_plane *const *cameras)
{
   ir_bin_compact_prefix_body(cameras[blockIdx.z]);
}

extern "C" __global__ void
ir_bin_compact_scatter_batch(const ir_compact_plane *const *cameras)
{
   if (blockIdx.x >= (cameras[blockIdx.z]->compact_capacity + 255) / 256) return;
   ir_bin_compact_scatter_body(cameras[blockIdx.z]);
}

#endif
