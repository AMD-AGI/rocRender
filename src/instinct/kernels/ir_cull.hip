/* Conservative draw-level frustum cull, compiled as its own module after the
 * frame's state, epoch, vertex and generated draw-cull shader sources. The
 * rendering module is untouched: a culled draw is skipped through data the
 * rendering kernels already honour (work command ~0u, empty primitives).
 *
 * Bounds over every referenced vertex are recomputed before each epoch. The
 * cull shader propagates those bounds through its post-lowering position SSA,
 * including outward float-rounding bounds. Any ambiguous/nonfinite result
 * keeps the draw; no empirical corner margin is used. */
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
   ir_cull_draw &draw = ((ir_cull_draw *)batch.draws[camera])[blockIdx.x];
   ir_cull_ref owner = ((const ir_cull_ref *)batch.owners[camera])[blockIdx.x];
   const ir_cull_draw &bounds = ((const ir_cull_draw *)batch.draws[owner.camera])[owner.draw];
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
 * entries become ~0u, which the rendering kernels skip, and each of its
 * primitive slots is written exactly as setup writes a primitive it rejects
 * before producing triangles (count 0), every frame, so no record of an
 * earlier frame survives in reused scratch. */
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
   for (unsigned i = blockIdx.x * 256u + threadIdx.x; i < cmd.count; i += stride) {
      ir_primitive &primitive = ((ir_primitive *)batch.primitives[camera])[cmd.first + i];
      primitive.triangles = nullptr;
      primitive.command = draw.command;
      primitive.raster_kind = cmd.state.primitive_kind;
      primitive.polygon_stipple_reset = 0;
      primitive.count = 0;
      primitive.layer = 0;
      primitive.viewport = 0;
      primitive.stream = 0;
      primitive.stipple_length = primitive.stipple_phase = 0;
      primitive.ids[0] = primitive.ids[1] = primitive.ids[2] = ~0u;
   }
}
