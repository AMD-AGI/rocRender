/* Keep intermediate rounding stable across setup/raster kernel boundaries. */
#pragma clang fp contract(off)

template <typename T>
__device__ void
ir_swap(T &a, T &b)
{
   T tmp = a;
   a = b;
   b = tmp;
}

/* Coefficients refer to the three original vertices, not shader slots. */
struct ir_clip_vertex {
   float4 position;
   float3 weight;
};

__device__ float
ir_clip_distance(float4 p, unsigned plane, unsigned halfz)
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

__device__ ir_clip_vertex
ir_clip_intersect(ir_clip_vertex a, ir_clip_vertex b, float da, float db)
{
   /* Start at the closer endpoint, as draw_pipe_clip does.  Choosing the
    * same endpoint in either traversal direction keeps shared edges equal.
    */
   if (fabsf(db) < fabsf(da) || (fabsf(db) == fabsf(da) && db < 0.f)) {
      ir_swap(a, b);
      ir_swap(da, db);
   }
   float t = da / (da - db);
   ir_clip_vertex v;
   v.position = make_float4(
      a.position.x + t * (b.position.x - a.position.x),
      a.position.y + t * (b.position.y - a.position.y),
      a.position.z + t * (b.position.z - a.position.z),
      a.position.w + t * (b.position.w - a.position.w));
   v.weight = make_float3(a.weight.x + t * (b.weight.x - a.weight.x),
                         a.weight.y + t * (b.weight.y - a.weight.y),
                         a.weight.z + t * (b.weight.z - a.weight.z));

   return v;
}

__device__ unsigned
ir_clip_triangle(const float4 p[3], ir_clip_vertex polygon[9],
                  const ir_raster_state &state, unsigned *error)
{
   ir_clip_vertex scratch[9];
   ir_clip_vertex *in = polygon, *out = scratch;
   unsigned count = 3;
   bool guard_band = !state.depth_format && !state.stencil_bytes;

   for (unsigned i = 0; i < 3; i++) {
      if (!isfinite(p[i].x) || !isfinite(p[i].y) ||
          !isfinite(p[i].z) || !isfinite(p[i].w)) {
         atomicOr(error, IR_RASTER_ERROR_RANGE);
         return 0;
      }
      in[i] = {p[i], make_float3(i == 0, i == 1, i == 2)};
      float sx = p[i].x / p[i].w * state.viewport_scale[0] +
                 state.viewport_translate[0];
      float sy = p[i].y / p[i].w * state.viewport_scale[1] +
                 state.viewport_translate[1];
      guard_band &= p[i].w > 0.f && isfinite(sx) && isfinite(sy) &&
                    fabsf(sx) <= 1048576.f && fabsf(sy) <= 1048576.f;
   }

   /* Positive-w clipping cannot leave the projected vertex bounds. */
   unsigned first_plane = guard_band ? 4 : 0;
   unsigned clipmask = 0;
   for (unsigned plane = first_plane; plane < 6; plane++) {
      unsigned outside = 0;
      for (unsigned i = 0; i < 3; i++)
         outside += ir_clip_distance(p[i], plane, state.clip_halfz) < 0.f;
      if (outside == 3)
         return 0;
      if (outside)
         clipmask |= 1u << plane;
   }

   /* A convex triangle gains at most one vertex per clipping plane. */
   for (unsigned plane = first_plane; plane < 6 && count >= 3; plane++) {
      if (!(clipmask & (1u << plane)))
         continue;
      unsigned n = 0;
      for (unsigned i = 0; i < count; i++) {
         ir_clip_vertex a = in[i], b = in[(i + 1) % count];
         float da = ir_clip_distance(a.position, plane, state.clip_halfz);
         float db = ir_clip_distance(b.position, plane, state.clip_halfz);
         if (!isfinite(da) || !isfinite(db)) {
            atomicOr(error, IR_RASTER_ERROR_RANGE);
            return 0;
         }
         if (da >= 0.f) {
            if (n == 9) {
               atomicOr(error, IR_RASTER_ERROR_CLIP);
               return 0;
            }
            out[n++] = a;
         }
         if ((da < 0.f && db > 0.f) || (da > 0.f && db < 0.f)) {
            if (n == 9) {
               atomicOr(error, IR_RASTER_ERROR_CLIP);
               return 0;
            }
            if (!isfinite(da - db)) {
               atomicOr(error, IR_RASTER_ERROR_RANGE);
               return 0;
            }
            out[n++] = ir_clip_intersect(a, b, da, db);
         }
      }
      count = n;
      ir_swap(in, out);
   }

   unsigned n = 0;
   for (unsigned i = 0; i < count; i++) {
      /* The homogeneous origin projects to no area; do not divide by zero. */
      if (in[i].position.w == 0.f)
         continue;
      if (in[i].position.w < 0.f) {
         atomicOr(error, IR_RASTER_ERROR_RANGE);
         return 0;
      }
      polygon[n++] = in[i];
   }
   return n;
}

__device__ long long
ir_edge(int ax, int ay, int bx, int by, int px, int py)
{
   return ((long long)bx - ax) * ((long long)py - ay) -
          ((long long)by - ay) * ((long long)px - ax);
}

__device__ bool
ir_top_left(int ax, int ay, int bx, int by)
{
   return by < ay || (by == ay && bx > ax);
}

extern "C" __global__ void
ir_setup_kernel(const unsigned char *arena, const unsigned char *scratch,
                const ir_epoch_command *commands, const ir_epoch_work *work,
                ir_primitive *primitives, unsigned *error)
{
   const ir_epoch_work &job = work[blockIdx.x];
   const ir_epoch_command &cmd = commands[job.command];
   ir_raster_state state = cmd.state;
   unsigned t = job.first + threadIdx.x;
   if (t >= cmd.count)
      return;
   ir_primitive &primitive = primitives[cmd.first + t];
   primitive.command = job.command;
   primitive.count = 0;
   if (cmd.clear)
      return;
   const float4 *vertices = (const float4 *)(scratch + cmd.output);
   const unsigned *indices = (const unsigned *)(arena + cmd.indices);
   if (t >= state.triangle_count)
      return;

   if (state.position_slot >= IR_RASTER_SLOTS) {
      atomicOr(error, IR_RASTER_ERROR_STATE);
      return;
   }
   size_t first = (size_t)t * 3;
   float4 original[3];
   for (unsigned j = 0; j < 3; j++) {
      unsigned id = indices[first + j];
      if (id >= state.vertex_count) {
         atomicOr(error, IR_RASTER_ERROR_INDEX);
         return;
      }
      primitive.ids[j] = id;
      original[j] = vertices[(size_t)id * IR_RASTER_SLOTS + state.position_slot];
      primitive.original_w[j] = original[j].w;
   }
   primitive.provoking = primitive.ids[state.flatshade_first ? 0 : 2];

   ir_clip_vertex polygon[9];
   unsigned count = ir_clip_triangle(original, polygon, state, error);
   for (unsigned k = 1; k + 1 < count; k++) {
      ir_clip_vertex v[3] = {polygon[0], polygon[k], polygon[k + 1]};
      float4 p[3] = {v[0].position, v[1].position, v[2].position};
      ir_setup_triangle tri = {};
      int ix[3], iy[3];
      bool out_of_range = false;
      for (unsigned j = 0; j < 3; j++) {
         tri.iw[j] = 1.f / p[j].w;
         tri.sx[j] = p[j].x * tri.iw[j] * state.viewport_scale[0] +
                     state.viewport_translate[0];
         tri.sy[j] = p[j].y * tri.iw[j] * state.viewport_scale[1] +
                     state.viewport_translate[1];
         tri.sz[j] = p[j].z * tri.iw[j] * state.viewport_scale[2] +
                     state.viewport_translate[2];
         if (!isfinite(tri.iw[j]) || !isfinite(tri.sx[j]) ||
             !isfinite(tri.sy[j]) || !isfinite(tri.sz[j]) ||
             fabsf(tri.sx[j]) > 1048576.f || fabsf(tri.sy[j]) > 1048576.f) {
            out_of_range = true;
            break;
         }
         ix[j] = __float2int_rn(tri.sx[j] * 256.f);
         iy[j] = __float2int_rn(tri.sy[j] * 256.f);
      }
      if (out_of_range) {
         atomicOr(error, IR_RASTER_ERROR_RANGE);
         continue;
      }
      long long area = ir_edge(ix[0], iy[0], ix[1], iy[1], ix[2], iy[2]);
      if (!area)
         continue;
      bool front = (area > 0) == (state.front_ccw != 0);
      if ((front && (state.cull_face & 1)) || (!front && (state.cull_face & 2)))
         continue;
      tri.top_left = front ? 8u : 0u;
      if (area < 0) {
         ir_swap(v[1], v[2]);
         ir_swap(ix[1], ix[2]);
         ir_swap(iy[1], iy[2]);
         ir_swap(tri.sx[1], tri.sx[2]);
         ir_swap(tri.sy[1], tri.sy[2]);
         ir_swap(tri.sz[1], tri.sz[2]);
         ir_swap(tri.iw[1], tri.iw[2]);
      }
      tri.denom = (tri.sx[1] - tri.sx[0]) * (tri.sy[2] - tri.sy[0]) -
                  (tri.sy[1] - tri.sy[0]) * (tri.sx[2] - tri.sx[0]);
      if (tri.denom == 0.f)
         continue;

      if (state.offset_scale != 0.f || state.offset_units != 0.f) {
         float dx1 = tri.sx[1] - tri.sx[0], dx2 = tri.sx[2] - tri.sx[0];
         float dy1 = tri.sy[1] - tri.sy[0], dy2 = tri.sy[2] - tri.sy[0];
         float dz1 = tri.sz[1] - tri.sz[0], dz2 = tri.sz[2] - tri.sz[0];
         float dzdx = (dz1 * dy2 - dz2 * dy1) / tri.denom;
         float dzdy = (dx1 * dz2 - dx2 * dz1) / tri.denom;
         float units = state.offset_units;
         if (state.offset_float) {
            float maxz = fmaxf(fabsf(tri.sz[0]),
                              fmaxf(fabsf(tri.sz[1]), fabsf(tri.sz[2])));
            int exponent = (int)(__float_as_uint(maxz) & 0x7f800000u);
            /* One float32 mantissa step, matching llvmpipe for tiny depths. */
            units *= __uint_as_float((unsigned)max(exponent - (23 << 23), 0));
         }
         tri.depth_bias = units + state.offset_scale * fmaxf(fabsf(dzdx), fabsf(dzdy));
         if (state.offset_clamp > 0.f)
            tri.depth_bias = fminf(tri.depth_bias, state.offset_clamp);
         else if (state.offset_clamp < 0.f)
            tri.depth_bias = fmaxf(tri.depth_bias, state.offset_clamp);
      }
      for (unsigned j = 0; j < 3; j++) {
         tri.weight[j][0] = v[j].weight.x;
         tri.weight[j][1] = v[j].weight.y;
         tri.weight[j][2] = v[j].weight.z;
         unsigned a = (j + 1) % 3, b = (j + 2) % 3;
         tri.edges[j].x = iy[a] - iy[b];
         tri.edges[j].y = ix[b] - ix[a];
         tri.edges[j].constant = (long long)ix[a] * iy[b] -
                                 (long long)iy[a] * ix[b];
         if (ir_top_left(ix[a], iy[a], ix[b], iy[b]))
            tri.top_left |= 1u << j;
      }
      primitive.triangles[primitive.count++] = tri;
   }
}
