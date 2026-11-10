/* Conservative draw-level frustum cull, compiled as its own module after the
 * frame's state, epoch, vertex and generated draw-cull shader sources. The
 * rendering module is untouched: a culled draw is skipped through data the
 * rendering kernels already honour (work command ~0u, empty primitives).
 *
 * Bounds over every referenced vertex are recomputed before each epoch. The
 * cull shader propagates those bounds through its post-lowering position SSA,
 * including outward float-rounding bounds. Any ambiguous/nonfinite result
 * keeps the draw; no empirical corner margin is used. */
/* Pre-pass marks: vertex groups a kept setup group
 * reads, per camera and classified draw. Cleared by their readers. */
#define IR_CULL_KEEP_GROUPS 8192
__device__ unsigned ir_cull_keep[IR_CULL_BATCH][IR_CULL_CLASSIFY][IR_CULL_KEEP_GROUPS];
__device__ unsigned ir_cull_keep_all[IR_CULL_BATCH][IR_CULL_CLASSIFY];
/* Debug verification (INSTINCT_DEBUG=prepassverify): the skip decision of
 * every classified setup group and vertex group, written unconditionally on
 * each classification so no stale decision survives, per pending launch
 * slot (batch.verify - 1), and the checker's
 * counters (classified, skipped, wrong triangle skips, wrong vertex skips). */
#define IR_CULL_VERIFY_GROUPS IR_CULL_KEEP_GROUPS
__device__ unsigned char ir_cull_setup_skip[IR_CULL_VERIFY_SLOTS][IR_CULL_BATCH][IR_CULL_CLASSIFY][IR_CULL_VERIFY_GROUPS];
__device__ unsigned char ir_cull_vertex_skip[IR_CULL_VERIFY_SLOTS][IR_CULL_BATCH][IR_CULL_CLASSIFY][IR_CULL_KEEP_GROUPS];
__device__ unsigned long long ir_cull_verify_count[4];

static __device__ __forceinline__ unsigned
ir_cull_order(float f)
{
   unsigned u = __float_as_uint(f);
   return u & 0x80000000u ? ~u : u | 0x80000000u;
}

static __device__ __forceinline__ float
ir_cull_unorder(unsigned u)
{
   return __uint_as_float(u & 0x80000000u ? u & 0x7fffffffu : ~u);
}

static __device__ __forceinline__ unsigned
ir_cull_load(const unsigned char *p, unsigned bytes)
{
   if (bytes == 4) {
      unsigned value;
      __builtin_memcpy(&value, p, sizeof(value));
      return value;
   }
   if (bytes == 2) {
      unsigned short value;
      __builtin_memcpy(&value, p, sizeof(value));
      return value;
   }
   unsigned value = 0;
   for (unsigned i = 0; i < bytes; i++)
      value |= (unsigned)p[i] << (i * 8);
   return value;
}

/* Only plain 32-bit float channels are accepted; anything else keeps the
 * draw (the host also requires a proven affine float position). */
static __device__ const ir_vertex_element *
ir_cull_element(const ir_vertex_state &state, unsigned input)
{
   for (unsigned a = 0; a < state.num_elements; a++)
      if (state.elements[a].slot == input - 1) {
         const ir_vertex_element &e = state.elements[a];
         bool floats = true;
         for (unsigned c = 0; c < 3; c++) {
            const ir_vertex_channel &ch = e.channel[e.swizzle[c] < 4 ? e.swizzle[c] : 0];
            floats &= e.swizzle[c] < 4 && ch.type == IR_VERTEX_FLOAT && ch.size == 32 &&
                      !(ch.shift % 8) && !ch.normalized;
         }
         return floats && e.address && e.stride && !e.divisor && !e.zero_divisor &&
                !e.pure_integer ? &e : nullptr;
      }
   return nullptr;
}

/* Grid: x = vertex chunks of 256 * IR_CULL_ITEMS, y = key, z = camera. Each
 * item is independent, so every thread has IR_CULL_ITEMS index and position
 * loads in flight. */
#define IR_CULL_ITEMS 16
static __device__ __forceinline__ void
ir_cull_bounds_items(const ir_vertex_state &state, const ir_vertex_element &elem, unsigned base,
                     unsigned lo[3], unsigned hi[3], bool &invalid)
{
   unsigned long long verts[IR_CULL_ITEMS];
   bool use[IR_CULL_ITEMS];
#pragma unroll
   for (unsigned i = 0; i < IR_CULL_ITEMS; i++) {
      unsigned v = base + i * 256u + threadIdx.x;
      use[i] = v < state.count;
      unsigned long long source = (unsigned long long)state.start + (use[i] ? v : 0);
      verts[i] = source;
      if (state.index_size) {
         unsigned long long offset = source * state.index_size;
         bool ok = state.indices && offset <= state.index_bytes &&
                   state.index_size <= state.index_bytes - min(offset, state.index_bytes);
         invalid |= use[i] && !ok;
         unsigned raw = use[i] && ok ? ir_cull_load((const unsigned char *)state.indices + offset, state.index_size) : 0;
         use[i] &= ok && !(state.restart && raw == state.restart_index);
         verts[i] = (unsigned long long)(unsigned)(raw + state.base_vertex);
      }
   }
#pragma unroll
   for (unsigned i = 0; i < IR_CULL_ITEMS; i++) {
      unsigned long long offset = verts[i] * elem.stride;
      bool ok = verts[i] <= elem.size / elem.stride && offset <= elem.size &&
                elem.bytes <= elem.size - min(offset, (unsigned long long)elem.size);
      invalid |= use[i] && !ok;
      if (!use[i] || !ok) continue;
      const unsigned char *p = (const unsigned char *)elem.address + offset;
#pragma unroll
      for (unsigned c = 0; c < 3; c++) {
         const ir_vertex_channel &ch = elem.channel[elem.swizzle[c]];
         float f = __uint_as_float(ir_cull_load(p + ch.shift / 8, 4));
         invalid |= !isfinite(f);
         if (fabsf(f) < 0x1p-126f) { lo[c] = min(lo[c], ir_cull_order(0.f)); hi[c] = max(hi[c], ir_cull_order(0.f)); }
         unsigned o = ir_cull_order(f);
         lo[c] = min(lo[c], o);
         hi[c] = max(hi[c], o);
      }
   }
}

/* y = draw, z = camera; only the owner of each bounds key accumulates. */
extern "C" __global__ __launch_bounds__(256) void
ir_cull_bounds_kernel(struct ir_cull_batch batch)
{
   unsigned camera = blockIdx.z;
   if (blockIdx.y >= batch.count[camera]) return;
   ir_cull_ref owner = ((const ir_cull_ref *)batch.owners[camera])[blockIdx.y];
   if (owner.camera != camera || owner.draw != blockIdx.y) return;
   ir_cull_draw &draw = ((ir_cull_draw *)batch.draws[camera])[blockIdx.y];
   const unsigned char *arena = (const unsigned char *)batch.arena[camera];
   const ir_epoch_command &cmd = ((const ir_epoch_command *)batch.commands[camera])[draw.command];
   const ir_vertex_state &state = *(const ir_vertex_state *)(arena + cmd.vertex_state);
   unsigned base = blockIdx.x * 256u * IR_CULL_ITEMS;
   if (base >= state.count) return; /* block-uniform */
   const ir_vertex_element *elem = ir_cull_element(state, draw.input);
   bool invalid = !elem;
   unsigned lo[3] = {~0u, ~0u, ~0u}, hi[3] = {0, 0, 0};
   if (elem)
      ir_cull_bounds_items(state, *elem, base, lo, hi, invalid);
   /* Wave reduction, block reduction in LDS, then one global atomic per
    * block and component: same-address global atomics serialize. */
   for (unsigned c = 0; c < 3; c++)
      for (unsigned o = 32; o; o /= 2) {
         lo[c] = min(lo[c], (unsigned)__shfl_xor((int)lo[c], o, 64));
         hi[c] = max(hi[c], (unsigned)__shfl_xor((int)hi[c], o, 64));
      }
   __shared__ unsigned block[7];
   if (threadIdx.x < 7) block[threadIdx.x] = threadIdx.x < 3 ? ~0u : 0u;
   __syncthreads();
   bool any_invalid = __ballot(invalid) != 0;
   if ((threadIdx.x & 63u) == 0) {
      for (unsigned c = 0; c < 3; c++) {
         atomicMin(&block[c], lo[c]);
         atomicMax(&block[3 + c], hi[c]);
      }
      if (any_invalid) atomicOr(&block[6], 1u);
   }
   __syncthreads();
   if (threadIdx.x < 3) atomicMin(&draw.lo[threadIdx.x], block[threadIdx.x]);
   else if (threadIdx.x < 6) atomicMax(&draw.hi[threadIdx.x - 3], block[threadIdx.x]);
   else if (threadIdx.x == 6 && block[6]) atomicOr(&draw.invalid, 1u);
}

/* x = draw, z = camera; one thread evaluates the draw's own VS intervals
 * over its key owner's bounds with this camera's matrices. */
extern "C" __global__ __launch_bounds__(64) void
ir_cull_test_kernel(struct ir_cull_batch batch)
{
   unsigned camera = blockIdx.z;
   if (blockIdx.x >= batch.count[camera] || threadIdx.x) return;
   /* Classification marks of this launch start clear (it runs after). */
   if (blockIdx.x < batch.classify_count[camera])
      ir_cull_keep_all[camera][blockIdx.x] = 0;
   ir_cull_draw &draw = ((ir_cull_draw *)batch.draws[camera])[blockIdx.x];
   ir_cull_ref owner = ((const ir_cull_ref *)batch.owners[camera])[blockIdx.x];
   const ir_cull_draw &bounds = owner.camera == ~0u ? *(const ir_cull_draw *)owner.bounds :
      ((const ir_cull_draw *)batch.draws[owner.camera])[owner.draw];
   const unsigned char *arena = (const unsigned char *)batch.arena[camera];
   const ir_epoch_command &cmd = ((const ir_epoch_command *)batch.commands[camera])[draw.command];
   const ir_vertex_state &state = *(const ir_vertex_state *)(arena + cmd.vertex_state);
   bool valid = !bounds.invalid && state.count && bounds.lo[0] <= bounds.hi[0] &&
                bounds.lo[1] <= bounds.hi[1] && bounds.lo[2] <= bounds.hi[2];
   float4 input[IR_VERTEX_INPUT_SLOTS], output[IR_RASTER_SLOTS] = {};
#pragma unroll
   for (unsigned i = 0; i < IR_VERTEX_INPUT_SLOTS; i++) input[i] = make_float4(0.f, 0.f, 0.f, 0.f);
   float4 box_lo = make_float4(ir_cull_unorder(bounds.lo[0]), ir_cull_unorder(bounds.lo[1]), ir_cull_unorder(bounds.lo[2]), 1.f);
   float4 box_hi = make_float4(ir_cull_unorder(bounds.hi[0]), ir_cull_unorder(bounds.hi[1]), ir_cull_unorder(bounds.hi[2]), 1.f);
#pragma unroll
   for (unsigned slot = 0; slot < IR_VERTEX_INPUT_SLOTS; slot++)
      if (slot == draw.input - 1)
         input[slot] = box_lo;
   const unsigned char *const *ubos = cmd.device_ubos ?
      (const unsigned char *const *)cmd.device_ubos : (const unsigned char *const *)(arena + cmd.ubos[0]);
   const ir_shader_resources *resources = cmd.resources[0] ?
      (const ir_shader_resources *)(arena + cmd.resources[0]) : nullptr;
   ir_draw_id ids = {0, 0, cmd.instance, state.index_size ? (unsigned)state.base_vertex : 0,
                     state.base_instance, state.view_index};
   ir_cull_interval clip[4] = {ir_cull_unknown(), ir_cull_unknown(), ir_cull_unknown(), ir_cull_unknown()};
   bool culled = valid && ir_cull_vs(cmd.vs, input, output, ubos, resources, ids, &box_lo, &box_hi, clip);
   for (unsigned c = 0; c < 4; c++)
      culled &= isfinite(clip[c].lo) && isfinite(clip[c].hi);
   bool outside = false;
   for (unsigned plane = 0; culled && plane < 6; plane++) {
      if (!(draw.planes & (1u << plane)) ||
          (plane >= 4 && (cmd.state.depth_clamp ||
                          (plane == 4 && !cmd.state.depth_clip_near) ||
                          (plane == 5 && !cmd.state.depth_clip_far))))
         continue;
      ir_cull_interval d = plane == 0 ? ir_cull_add(clip[3], ir_cull_neg(clip[0])) :
                           plane == 1 ? ir_cull_add(clip[3], clip[0]) :
                           plane == 2 ? ir_cull_add(clip[3], ir_cull_neg(clip[1])) :
                           plane == 3 ? ir_cull_add(clip[3], clip[1]) :
                           plane == 4 ? (cmd.state.clip_halfz ? clip[2] : ir_cull_add(clip[3], clip[2])) :
                                        ir_cull_add(clip[3], ir_cull_neg(clip[2]));
      outside |= isfinite(d.hi) && d.hi < 0.f;
   }
   draw.culled = culled && outside;
#if IR_DRAW_CULL_STATS
   printf("IRCULL vertices=%u culled=%u\n", state.count, draw.culled);
#endif
}

/* x = block of a draw (grid-stride over its work entries and primitive
 * slots), y = draw, z = camera. A culled draw's vertex and setup work
 * entries become ~0u, which the rendering kernels skip. Each of its
 * primitive slots gets command and count 0 every frame: every reader takes
 * a primitive's command, then reads nothing else of an empty one (bins give
 * it empty bounds, compaction drops it, raster and shade reach only binned
 * primitives), so stale fields from an earlier frame are never observed. */
extern "C" __global__ __launch_bounds__(256) void
ir_cull_apply_kernel(struct ir_cull_batch batch)
{
   unsigned camera = blockIdx.z;
   if (blockIdx.y >= batch.count[camera]) return;
   const ir_cull_draw &draw = ((const ir_cull_draw *)batch.draws[camera])[blockIdx.y];
   if (!draw.culled) return;
   const ir_epoch_command &cmd = ((const ir_epoch_command *)batch.commands[camera])[draw.command];
   ir_epoch_work *vertex_work = (ir_epoch_work *)batch.vertex_work[camera];
   ir_epoch_work *setup_work = (ir_epoch_work *)batch.setup_work[camera];
   unsigned stride = gridDim.x * 256u;
   for (unsigned i = blockIdx.x * 256u + threadIdx.x; i < draw.vertex_count; i += stride)
      vertex_work[draw.vertex_first + i].command = ~0u;
   for (unsigned i = blockIdx.x * 256u + threadIdx.x; i < draw.setup_count; i += stride)
      setup_work[draw.setup_first + i].command = ~0u;
   /* Null primitives: the epoch's readers only visit setup survivors. */
   for (unsigned i = blockIdx.x * 256u + threadIdx.x; batch.primitives[camera] && i < cmd.count; i += stride) {
      ir_primitive &primitive = ((ir_primitive *)batch.primitives[camera])[cmd.first + i];
      primitive.command = draw.command;
      primitive.count = 0;
   }
}

/* Setup-group rejection pre-pass for large draws (>= 65536 triangles, at
 * most IR_CULL_CLASSIFY per camera). One thread per triangle recomputes its
 * three corner positions as the vertex kernel would (same fetch, same affine
 * cull VS variant with intervals off) and repeats setup's rejection sequence
 * for an unclipped fill-mode triangle: all corners outside one tested clip
 * plane, cull face, zero area, and no covered sample. A 256-triangle setup
 * group whose triangles all reject is skipped like a culled draw (work entry
 * ~0u, records written empty). Every triangle of a group that runs marks the
 * vertex groups of its corners; only unmarked vertex groups of the draw are
 * skipped, so a vertex group shared with a running group always runs.
 *
 * Conservative limits: every case below keeps the triangle, and so its group,
 * because setup re-runs the real test on every group that is not skipped.
 *  - draws that are indirect, device-generated, restarted, instanced beyond
 *    the command, geometry/tessellation, continued, clear, stream output,
 *    statistics, device vertex state, non-triangle, unfilled, rasterizer
 *    discard, cull/clip distances, multiview, layered or viewport-indexed;
 *  - nonfinite or non-positive w, a corner outside the range setup accepts,
 *    out-of-range indices or vertex fetches, non-float32 position channels;
 *  - triangles partly outside a tested clip plane (setup would clip them);
 *  - setup groups beyond IR_CULL_KEEP_GROUPS, and every vertex group of a
 *    draw whose running triangles read a vertex past that table.
 * INSTINCT_DEBUG=prepassverify records the decisions without skipping and
 * checks them against the real setup output (ir_cull_verify_kernel). */
#pragma clang fp contract(off)

static __device__ __forceinline__ float
ir_cull_clip_distance(float4 p, unsigned plane, unsigned halfz)
{
   switch (plane) {
   case 0: return p.w - p.x;
   case 1: return p.w + p.x;
   case 2: return p.w - p.y;
   case 3: return p.w + p.y;
   case 4: return halfz ? p.z : p.w + p.z;
   default: return p.w - p.z;
   }
}

/* Position of dense output vertex v, as ir_vertex_execute computes it for a
 * direct, non-restart, single-instance draw. False keeps the triangle. */
static __device__ bool
ir_cull_position(const unsigned char *arena, const ir_epoch_command &cmd,
                 const ir_vertex_state &state, unsigned input_slot, unsigned v, float4 &position)
{
   if (v >= state.count)
      return false;
   unsigned long long source_vertex = (unsigned long long)state.start + v;
   if (source_vertex > 0xffffffffull)
      return false;
   unsigned raw = (unsigned)source_vertex, zero_base = v;
   if (state.index_size) {
      unsigned long long offset = source_vertex * state.index_size;
      if (!state.indices || offset > state.index_bytes ||
          state.index_size > state.index_bytes - min(offset, state.index_bytes))
         return false;
      raw = ir_cull_load((const unsigned char *)state.indices + offset, state.index_size);
      zero_base = raw;
   }
   unsigned vertex = raw + (state.index_size ? state.base_vertex : 0);
   float4 input[IR_VERTEX_INPUT_SLOTS], output[IR_RASTER_SLOTS] = {};
#pragma unroll
   for (unsigned i = 0; i < IR_VERTEX_INPUT_SLOTS; i++) input[i] = make_float4(0.f, 0.f, 0.f, 0.f);
   const ir_vertex_element *elem = nullptr;
   for (unsigned a = 0; a < state.num_elements; a++)
      if (state.elements[a].slot == input_slot - 1)
         elem = &state.elements[a];
   if (!elem || !elem->address || !elem->stride || elem->divisor || elem->zero_divisor || elem->pure_integer)
      return false;
   unsigned long long index = vertex;
   if (index > elem->size / elem->stride)
      return false;
   unsigned long long offset = index * elem->stride;
   if (offset > elem->size || elem->bytes > elem->size - min(offset, (unsigned long long)elem->size))
      return false;
   const unsigned char *p = (const unsigned char *)elem->address + offset;
   float value[4];
   for (unsigned c = 0; c < 4; c++) {
      unsigned s = elem->swizzle[c];
      if (s < 4) {
         const ir_vertex_channel &ch = elem->channel[s];
         if (ch.type != IR_VERTEX_FLOAT || ch.size != 32 || ch.shift % 8 || ch.normalized)
            return false;
         value[c] = __uint_as_float(ir_cull_load(p + ch.shift / 8, 4));
      } else {
         value[c] = s == 5 ? 1.f : 0.f;
      }
   }
#pragma unroll
   for (unsigned slot = 0; slot < IR_VERTEX_INPUT_SLOTS; slot++)
      if (slot == input_slot - 1)
         input[slot] = make_float4(value[0], value[1], value[2], value[3]);
   const unsigned char *const *ubos = cmd.device_ubos ?
      (const unsigned char *const *)cmd.device_ubos : (const unsigned char *const *)(arena + cmd.ubos[0]);
   const ir_shader_resources *resources = cmd.resources[0] ?
      (const ir_shader_resources *)(arena + cmd.resources[0]) : nullptr;
   ir_draw_id ids = {vertex, zero_base, cmd.instance, state.index_size ? (unsigned)state.base_vertex : 0,
                     state.base_instance, state.view_index};
   if (!ir_cull_vs(cmd.vs, input, output, ubos, resources, ids, nullptr, nullptr, nullptr))
      return false;
   const ir_raster_state &rs = cmd.state;
   if (rs.position_slot >= IR_RASTER_SLOTS || !(rs.output_mask & (1ull << rs.position_slot)))
      return false;
#pragma unroll
   for (unsigned slot = 0; slot < IR_RASTER_SLOTS; slot++)
      if (slot == rs.position_slot)
         position = output[slot];
   return true;
}

/* Setup's triangle rejection for one unclipped fill-mode triangle: true only
 * if setup provably produces no triangle and raises no error. */
static __device__ bool
ir_cull_rejects(const float4 p[3], const ir_raster_state &state)
{
   /* ir_clip_triangle: nonfinite positions return no polygon (keep here,
    * conservatively); with the guard band, x/y planes are not tested. */
   bool guard_band = !state.depth_format && !state.stencil_bytes;
   for (unsigned i = 0; i < 3; i++) {
      if (!isfinite(p[i].x) || !isfinite(p[i].y) || !isfinite(p[i].z) || !isfinite(p[i].w) ||
          !(p[i].w > 0.f))
         return false;
      float gx = p[i].x / p[i].w * state.viewport_scale[0] + state.viewport_translate[0];
      float gy = p[i].y / p[i].w * state.viewport_scale[1] + state.viewport_translate[1];
      guard_band &= isfinite(gx) && isfinite(gy) && fabsf(gx) <= 1048576.f && fabsf(gy) <= 1048576.f;
   }
   /* Any tested plane with all three corners outside rejects; otherwise a
    * partly outside plane clips the triangle, which this copy keeps. */
   bool partial = false;
   for (unsigned plane = guard_band ? 4 : 0; plane < 6; plane++) {
      if ((plane == 4 && !state.depth_clip_near) || (plane == 5 && !state.depth_clip_far))
         continue;
      unsigned outside = 0;
      for (unsigned i = 0; i < 3; i++)
         outside += ir_cull_clip_distance(p[i], plane, state.clip_halfz) < 0.f;
      if (outside == 3)
         return true;
      partial |= outside != 0;
   }
   if (partial)
      return false;
   float sx[3], sy[3];
   int ix[3], iy[3];
   for (unsigned j = 0; j < 3; j++) {
      float iw = 1.f / p[j].w;
      sx[j] = p[j].x * iw * state.viewport_scale[0] + state.viewport_translate[0];
      sy[j] = p[j].y * iw * state.viewport_scale[1] + state.viewport_translate[1];
      float sz = p[j].z * iw * state.viewport_scale[2] + state.viewport_translate[2];
      if (!isfinite(iw) || !isfinite(sx[j]) || !isfinite(sy[j]) || !isfinite(sz) ||
          fabsf(sx[j]) > 1048576.f || fabsf(sy[j]) > 1048576.f)
         return false; /* setup raises a range error */
      ix[j] = __float2int_rn(sx[j] * 256.f);
      iy[j] = __float2int_rn(sy[j] * 256.f);
   }
   long long area = ((long long)ix[1] - ix[0]) * ((long long)iy[2] - iy[0]) -
                    ((long long)iy[1] - iy[0]) * ((long long)ix[2] - ix[0]);
   bool front = area && (area > 0) == (state.front_ccw != 0);
   if ((front && (state.cull_face & 1)) || (!front && (state.cull_face & 2)))
      return true;
   if (!area)
      return true; /* fill mode: zero area rejects */
   if (area < 0) {
      int t;
      float f;
      t = ix[1]; ix[1] = ix[2]; ix[2] = t;
      t = iy[1]; iy[1] = iy[2]; iy[2] = t;
      f = sx[1]; sx[1] = sx[2]; sx[2] = f;
      f = sy[1]; sy[1] = sy[2]; sy[2] = f;
   }
   float denom = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sy[1] - sy[0]) * (sx[2] - sx[0]);
   if (denom == 0.f)
      return true;
   ir_setup_triangle tri = {};
   tri.top_left = 0;
   for (unsigned j = 0; j < 3; j++) {
      unsigned a = (j + 1) % 3, b = (j + 2) % 3;
      tri.edges[j].x = iy[a] - iy[b];
      tri.edges[j].y = ix[b] - ix[a];
      tri.edges[j].constant = (long long)ix[a] * iy[b] - (long long)iy[a] * ix[b];
      if (iy[b] < iy[a] || (iy[b] == iy[a] && ix[b] > ix[a]))
         tri.top_left |= 1u << j;
   }
   int minx = min(ix[0], min(ix[1], ix[2])), maxx = max(ix[0], max(ix[1], ix[2]));
   int miny = min(iy[0], min(iy[1], iy[2])), maxy = max(iy[0], max(iy[1], iy[2]));
   auto floor256 = [](int value) {
      int q = value / 256;
      return q - (value % 256 < 0);
   };
   bool ms = state.sample_count > 1 && state.multisample;
   unsigned samples = ms ? state.sample_count : 1, inside = 0;
   int px = 0, py = 0;
   for (unsigned s = 0; s < samples; s++) {
      float2 pos = ms ? ir_sample_position(s, samples, state) : make_float2(.5f, .5f);
      int ox = (int)(pos.x * 256), oy = (int)(pos.y * 256);
      int x0 = floor256(minx + 255 - ox), x1 = floor256(maxx - ox);
      int y0 = floor256(miny + 255 - oy), y1 = floor256(maxy - oy);
      if (x0 > x1 || y0 > y1)
         continue;
      inside += x0 == x1 && y0 == y1 ? 1 : 2;
      px = x0 * 256 + ox;
      py = y0 * 256 + oy;
   }
   return !inside || (inside == 1 && !ir_sample_covered(tri, IR_PRIMITIVE_TRIANGLE, px, py));
}

/* x = setup group of the draw, y = classified draw, z = camera. */
extern "C" __global__ __launch_bounds__(256) void
ir_cull_classify_kernel(struct ir_cull_batch batch)
{
   unsigned camera = blockIdx.z, c = blockIdx.y;
   if (c >= batch.classify_count[camera]) return;
   const ir_cull_draw &draw = ((const ir_cull_draw *)batch.draws[camera])[batch.classify[camera][c]];
   if (draw.culled || blockIdx.x >= draw.setup_count) return;
   const unsigned char *arena = (const unsigned char *)batch.arena[camera];
   const ir_epoch_command &cmd = ((const ir_epoch_command *)batch.commands[camera])[draw.command];
   const ir_vertex_state &state = *(const ir_vertex_state *)(arena + cmd.vertex_state);
   const ir_raster_state &rs = cmd.state;
   ir_epoch_work *setup_work = (ir_epoch_work *)batch.setup_work[camera];
   unsigned t = setup_work[draw.setup_first + blockIdx.x].first + threadIdx.x;
   /* Block-uniform state this copy does not reproduce keeps every group. */
   bool uniform_ok = !cmd.indirect && !cmd.device_draw && !cmd.restart && !cmd.gs_vertices &&
      !cmd.tess_patches && !cmd.continuation && !cmd.clear && !cmd.stream_output && !cmd.statistics &&
      !cmd.device_vertex_state && !state.restart && rs.primitive_kind == IR_PRIMITIVE_TRIANGLE &&
      rs.fill_front == IR_POLYGON_MODE_FILL && rs.fill_back == IR_POLYGON_MODE_FILL &&
      !rs.rasterizer_discard && !rs.cull_distance_count && !rs.clip_plane_enable &&
      !rs.multiview && !rs.layered && !rs.viewport_slot &&
      !rs.generated_primitives;
   bool live = t < cmd.count && t < rs.triangle_count;
   unsigned ids[3] = {0, 0, 0};
   /* Groups past the mark/verify tables always run. */
   bool ids_ok = true, keep = !uniform_ok || blockIdx.x >= IR_CULL_KEEP_GROUPS;
   if (live) {
      const unsigned *indices = (const unsigned *)(arena + cmd.indices);
      for (unsigned j = 0; j < 3; j++) {
         ids[j] = cmd.indices ? indices[(size_t)t * 3 + j] : t * 3 + j;
         ids_ok &= ids[j] < rs.vertex_count;
      }
      keep |= !ids_ok;
      if (uniform_ok && ids_ok) {
         /* Setup takes viewport 0 of the command's table when present. */
         ir_raster_state vs_state = rs;
         if (cmd.viewports) {
            const ir_viewport_state &viewport = *(const ir_viewport_state *)(arena + cmd.viewports);
            for (unsigned i = 0; i < 3; i++) {
               vs_state.viewport_scale[i] = viewport.scale[i];
               vs_state.viewport_translate[i] = viewport.translate[i];
            }
         }
         float4 p[3];
         bool ok = true;
         for (unsigned j = 0; j < 3 && ok; j++)
            ok = ir_cull_position(arena, cmd, state, draw.input, ids[j], p[j]);
         keep |= !ok || !ir_cull_rejects(p, vs_state);
      }
   }
   __shared__ unsigned any;
   if (!threadIdx.x) any = 0;
   __syncthreads();
   if (keep) atomicOr(&any, 1u);
   __syncthreads();
   if (any) {
      /* Setup runs this group: every corner it reads must be shaded. */
      if (live) {
         if (!ids_ok) {
            atomicOr(&ir_cull_keep_all[camera][c], 1u);
         } else {
            for (unsigned j = 0; j < 3; j++) {
               unsigned g = ids[j] / 256u;
               if (g < draw.vertex_count && g < IR_CULL_KEEP_GROUPS)
                  atomicOr(&ir_cull_keep[camera][c][g], 1u);
               else
                  atomicOr(&ir_cull_keep_all[camera][c], 1u);
            }
         }
      }
      if (batch.verify && !threadIdx.x && blockIdx.x < IR_CULL_VERIFY_GROUPS)
         ir_cull_setup_skip[batch.verify - 1][camera][c][blockIdx.x] = 0;
      return;
   }
   if (batch.verify) {
      if (!threadIdx.x && blockIdx.x < IR_CULL_VERIFY_GROUPS)
         ir_cull_setup_skip[batch.verify - 1][camera][c][blockIdx.x] = 1;
      return;
   }
   if (!threadIdx.x)
      setup_work[draw.setup_first + blockIdx.x].command = ~0u;
   if (t < cmd.count && batch.primitives[camera]) {
      ir_primitive &primitive = ((ir_primitive *)batch.primitives[camera])[cmd.first + t];
      primitive.command = draw.command;
      primitive.count = 0;
   }
}

/* x = vertex groups (grid-stride), y = classified draw, z = camera. Reads
 * and clears the marks; unmarked vertex groups of the draw are skipped. */
extern "C" __global__ __launch_bounds__(256) void
ir_cull_classify_apply_kernel(struct ir_cull_batch batch)
{
   unsigned camera = blockIdx.z, c = blockIdx.y;
   if (c >= batch.classify_count[camera]) return;
   const ir_cull_draw &draw = ((const ir_cull_draw *)batch.draws[camera])[batch.classify[camera][c]];
   if (draw.culled) return;
   bool all = ir_cull_keep_all[camera][c] != 0;
   ir_epoch_work *vertex_work = (ir_epoch_work *)batch.vertex_work[camera];
   unsigned groups = min(draw.vertex_count, (unsigned)IR_CULL_KEEP_GROUPS);
   for (unsigned i = blockIdx.x * 256u + threadIdx.x; i < groups; i += gridDim.x * 256u) {
      bool keep = atomicExch(&ir_cull_keep[camera][c][i], 0u) != 0;
      if (batch.verify)
         ir_cull_vertex_skip[batch.verify - 1][camera][c][i] = !keep && !all;
      else if (!keep && !all)
         vertex_work[draw.vertex_first + i].command = ~0u;
   }
}

/* Debug verification, launched after the real setup of the same epoch when
 * nothing was skipped. x = setup group, y = classified draw, z = camera. A
 * group marked for skipping must hold only empty primitive records; a group
 * that runs must read no vertex group marked for skipping. */
extern "C" __global__ __launch_bounds__(256) void
ir_cull_verify_kernel(struct ir_cull_batch batch)
{
   unsigned camera = blockIdx.z, c = blockIdx.y;
   if (!batch.verify || c >= batch.classify_count[camera]) return;
   const ir_cull_draw &draw = ((const ir_cull_draw *)batch.draws[camera])[batch.classify[camera][c]];
   if (draw.culled || blockIdx.x >= draw.setup_count || blockIdx.x >= IR_CULL_VERIFY_GROUPS) return;
   const unsigned char *arena = (const unsigned char *)batch.arena[camera];
   const ir_epoch_command &cmd = ((const ir_epoch_command *)batch.commands[camera])[draw.command];
   const ir_epoch_work *setup_work = (const ir_epoch_work *)batch.setup_work[camera];
   unsigned t = setup_work[draw.setup_first + blockIdx.x].first + threadIdx.x;
   bool skip = ir_cull_setup_skip[batch.verify - 1][camera][c][blockIdx.x] != 0;
   if (!threadIdx.x) {
      atomicAdd(&ir_cull_verify_count[0], 1ull);
      if (skip) atomicAdd(&ir_cull_verify_count[1], 1ull);
   }
   if (t >= cmd.count) return;
   if (skip) {
      const ir_primitive &primitive = ((const ir_primitive *)batch.primitives[camera])[cmd.first + t];
      if (primitive.count)
         atomicAdd(&ir_cull_verify_count[2], 1ull);
      return;
   }
   if (t >= cmd.state.triangle_count) return;
   const unsigned *indices = (const unsigned *)(arena + cmd.indices);
   for (unsigned j = 0; j < 3; j++) {
      unsigned id = cmd.indices ? indices[(size_t)t * 3 + j] : t * 3 + j;
      unsigned g = id / 256u;
      if (g < draw.vertex_count && g < IR_CULL_KEEP_GROUPS && ir_cull_vertex_skip[batch.verify - 1][camera][c][g])
         atomicAdd(&ir_cull_verify_count[3], 1ull);
   }
}

extern "C" __global__ void
ir_cull_verify_report(void)
{
   unsigned long long v[4];
   for (unsigned i = 0; i < 4; i++)
      v[i] = atomicExch(&ir_cull_verify_count[i], 0ull);
   printf("IRVERIFY groups=%llu skipped=%llu wrong_triangles=%llu wrong_vertex_reads=%llu\n", v[0], v[1], v[2], v[3]);
}
