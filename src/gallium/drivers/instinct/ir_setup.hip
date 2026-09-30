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

static __device__ int
ir_line_snap(float value)
{
   return __float2int_rn(value * 256.f);
}
static __device__ bool
ir_line_sign(float value)
{
   return value >= 0.f;
}
static __device__ float
ir_line_frac(float value)
{
   return value - floorf(value);
}

/* Endpoint adjustment follows llvmpipe lp_setup_line's diamond-exit rule. */
static __device__ void
ir_line_edges(ir_setup_triangle &tri, float width)
{
   float a[1][4] = {{tri.sx[0], tri.sy[0], 0.f, 0.f}};
   float b[1][4] = {{tri.sx[1], tri.sy[1], 0.f, 0.f}};
   const float (*v1)[4] = a, (*v2)[4] = b;
   float dx = tri.sx[0] - tri.sx[1], dy = tri.sy[0] - tri.sy[1];
   const float pixel_offset = 0.f;
   int x[4], y[4];
   float x_offset = 0, y_offset = 0;
   float x_offset_end = 0, y_offset_end = 0;

   float x1diff = v1[0][0] - floorf(v1[0][0]) - 0.5f;
   float y1diff = v1[0][1] - floorf(v1[0][1]) - 0.5f;
   float x2diff = v2[0][0] - floorf(v2[0][0]) - 0.5f;
   float y2diff = v2[0][1] - floorf(v2[0][1]) - 0.5f;

   int fixed_width = __float2int_rn(width) * 256;

   bool draw_start;
   bool draw_end;

   if (fabsf(dx) >= fabsf(dy)) {
      const float dydx = dy / dx;

      if (y2diff == -0.5f && dy < 0.0f) {
         y2diff = 0.5f;
      }

      if (fabsf(x1diff) + fabsf(y1diff) < 0.5f) {
         draw_start = true;
      } else if (ir_line_sign(x1diff) == ir_line_sign(-dx)) {
         draw_start = false;
      } else if (ir_line_sign(-y1diff) != ir_line_sign(dy)) {
         draw_start = true;
      } else {

         float yintersect = ir_line_frac(v1[0][1]) + x1diff * dydx;
         draw_start = (yintersect < 1.0f && yintersect > 0.0f);
      }

      if (fabsf(x2diff) + fabsf(y2diff) < 0.5f) {
         draw_end = false;
      } else if (ir_line_sign(x2diff) != ir_line_sign(-dx)) {
         draw_end = false;
      } else if (ir_line_sign(-y2diff) == ir_line_sign(dy)) {
         draw_end = true;
      } else {

         float yintersect = ir_line_frac(v2[0][1]) + x2diff * dydx;
         draw_end = (yintersect < 1.0f && yintersect > 0.0f);
      }

      bool will_draw_start;
      bool will_draw_end;

      if (dx < 0.0f) {

         ir_swap(v1, v2);

         will_draw_start = x1diff <= 0.f;
         if (will_draw_start != draw_start) {
            x_offset_end = -x1diff - 0.5f;
            y_offset_end = x_offset_end * dydx;

         }

         will_draw_end = x2diff > 0.f;
         if (will_draw_end != draw_end) {
            x_offset = -x2diff - 0.5f;
            y_offset = x_offset * dydx;
         }
      } else {

         will_draw_start = x1diff > 0.f;
         if (will_draw_start != draw_start) {
            x_offset = -x1diff + 0.5f;
            y_offset = x_offset * dydx;
         }

         will_draw_end = x2diff <= 0.f;
         if (will_draw_end != draw_end) {
            x_offset_end = -x2diff + 0.5f;
            y_offset_end = x_offset_end * dydx;
         }
      }

      x[0] = ir_line_snap(v1[0][0] + x_offset     - pixel_offset);
      x[1] = ir_line_snap(v2[0][0] + x_offset_end - pixel_offset);
      x[2] = ir_line_snap(v2[0][0] + x_offset_end - pixel_offset);
      x[3] = ir_line_snap(v1[0][0] + x_offset     - pixel_offset);

      y[0] = ir_line_snap(v1[0][1] + y_offset     - pixel_offset) - fixed_width/2;
      y[1] = ir_line_snap(v2[0][1] + y_offset_end - pixel_offset) - fixed_width/2;
      y[2] = ir_line_snap(v2[0][1] + y_offset_end - pixel_offset) + fixed_width/2;
      y[3] = ir_line_snap(v1[0][1] + y_offset     - pixel_offset) + fixed_width/2;
   } else {
      const float dxdy = dx / dy;

      if (x2diff == -0.5f && dx < 0.0f) {
         x2diff = 0.5f;
      }

      if (fabsf(x1diff) + fabsf(y1diff) < 0.5f) {
         draw_start = true;
      } else if (ir_line_sign(-y1diff) == ir_line_sign(dy)) {
         draw_start = false;
      } else if (ir_line_sign(x1diff) != ir_line_sign(-dx)) {
         draw_start = true;
      } else {

         float xintersect = ir_line_frac(v1[0][0]) + y1diff * dxdy;
         draw_start = (xintersect < 1.0f && xintersect > 0.0f);
      }

      if (fabsf(x2diff) + fabsf(y2diff) < 0.5f) {
         draw_end = false;
      } else if (ir_line_sign(-y2diff) != ir_line_sign(dy)) {
         draw_end = false;
      } else if (ir_line_sign(x2diff) == ir_line_sign(-dx)) {
         draw_end = true;
      } else {

         float xintersect = ir_line_frac(v2[0][0]) + y2diff * dxdy;
         draw_end = (xintersect < 1.0f && xintersect >= 0.0f);
      }

      bool will_draw_start;
      bool will_draw_end;

      if (dy > 0.0f) {

         ir_swap(v1, v2);

         if (true) {
            will_draw_start = y1diff >= 0.f;
            will_draw_end = y2diff < 0.f;
         } else {
            will_draw_start = y1diff > 0.f;
            will_draw_end = y2diff <= 0.f;
         }

         if (will_draw_start != draw_start) {
            y_offset_end = -y1diff + 0.5f;
            x_offset_end = y_offset_end * dxdy;
         }

         if (will_draw_end != draw_end) {
            y_offset = -y2diff + 0.5f;
            x_offset = y_offset * dxdy;
         }
      } else {
         if (true) {
            will_draw_start = y1diff < 0.f;
            will_draw_end = y2diff >= 0.f;
         } else {
            will_draw_start = y1diff <= 0.f;
            will_draw_end = y2diff > 0.f;
         }

         if (will_draw_start != draw_start) {
            y_offset = -y1diff - 0.5f;
            x_offset = y_offset * dxdy;
         }

         if (will_draw_end != draw_end) {
            y_offset_end = -y2diff - 0.5f;
            x_offset_end = y_offset_end * dxdy;
         }
      }

      x[0] = ir_line_snap(v1[0][0] + x_offset     - pixel_offset) - fixed_width/2;
      x[1] = ir_line_snap(v2[0][0] + x_offset_end - pixel_offset) - fixed_width/2;
      x[2] = ir_line_snap(v2[0][0] + x_offset_end - pixel_offset) + fixed_width/2;
      x[3] = ir_line_snap(v1[0][0] + x_offset     - pixel_offset) + fixed_width/2;

      y[0] = ir_line_snap(v1[0][1] + y_offset     - pixel_offset);
      y[1] = ir_line_snap(v2[0][1] + y_offset_end - pixel_offset);
      y[2] = ir_line_snap(v2[0][1] + y_offset_end - pixel_offset);
      y[3] = ir_line_snap(v1[0][1] + y_offset     - pixel_offset);
   }
   /* The four adjusted corners are clockwise in our numeric XY system. */
   for (unsigned j = 0; j < 4; j++) {
      unsigned k = (j + 1) % 4;
      tri.edges[j].x = y[k] - y[j];
      tri.edges[j].y = x[j] - x[k];
      tri.edges[j].constant = (long long)x[k] * y[j] - (long long)y[k] * x[j];
      if (tri.edges[j].x > 0 || (tri.edges[j].x == 0 && tri.edges[j].y < 0))
         tri.top_left |= 1u << j;
   }
}

/* Multisampled lines use rectangular coverage, not aliased diamond exits. */
static __device__ void
ir_multisample_line_edges(ir_setup_triangle &tri, float width)
{
   float dx = tri.sx[0] - tri.sx[1], dy = tri.sy[0] - tri.sy[1];
   float scale = width * .5f / sqrtf(dx * dx + dy * dy);
   int tx = ir_line_snap(-dy * scale), ty = ir_line_snap(dx * scale);
   int x[4] = {ir_line_snap(tri.sx[0]) - tx, ir_line_snap(tri.sx[1]) - tx,
               ir_line_snap(tri.sx[1]) + tx, ir_line_snap(tri.sx[0]) + tx};
   int y[4] = {ir_line_snap(tri.sy[0]) - ty, ir_line_snap(tri.sy[1]) - ty,
               ir_line_snap(tri.sy[1]) + ty, ir_line_snap(tri.sy[0]) + ty};
   for (unsigned j = 0; j < 4; j++) {
      unsigned k = (j + 1) % 4;
      tri.edges[j].x = y[k] - y[j];
      tri.edges[j].y = x[j] - x[k];
      tri.edges[j].constant = (long long)x[k] * y[j] - (long long)y[k] * x[j];
      if (tri.edges[j].x > 0 || (tri.edges[j].x == 0 && tri.edges[j].y < 0))
         tri.top_left |= 1u << j;
   }
}

static __device__ void
ir_setup_small(const float4 original[3], ir_primitive &primitive,
               const ir_raster_state &state, unsigned *error)
{
   bool point = state.primitive_kind == IR_PRIMITIVE_POINT;
   ir_clip_vertex v[2] = {{original[0], make_float3(1.f, 0.f, 0.f)},
                          {original[1], make_float3(0.f, 1.f, 0.f)}};
   bool guard_band = state.point_line_tri_clip ||
                     (!point && !state.depth_format && !state.stencil_bytes);
   for (unsigned j = 0; j < 2; j++) {
      float sx = original[j].x / original[j].w * state.viewport_scale[0] + state.viewport_translate[0];
      float sy = original[j].y / original[j].w * state.viewport_scale[1] + state.viewport_translate[1];
      guard_band &= original[j].w > 0.f && isfinite(sx) && isfinite(sy) &&
                    fabsf(sx) <= 1048576.f && fabsf(sy) <= 1048576.f;
   }
   float lo = 0.f, hi = 1.f;
   for (unsigned plane = guard_band ? 4 : 0; plane < 6; plane++) {
      float a = ir_clip_distance(original[0], plane, state.clip_halfz);
      float b = point ? a : ir_clip_distance(original[1], plane, state.clip_halfz);
      if (!isfinite(a) || !isfinite(b)) {
         atomicOr(error, IR_RASTER_ERROR_RANGE);
         return;
      }
      if (a < 0.f && b < 0.f)
         return;
      if (a < 0.f)
         lo = fmaxf(lo, a / (a - b));
      else if (b < 0.f)
         hi = fminf(hi, a / (a - b));
   }
   if (!point && lo >= hi)
      return;
   ir_clip_vertex ends[2] = {v[0], v[1]};
   if (!point) {
      if (lo > 0.f)
         v[0] = ir_clip_intersect(ends[0], ends[1], lo, lo - 1.f);
      if (hi < 1.f)
         v[1] = ir_clip_intersect(ends[0], ends[1], hi, hi - 1.f);
   }
   ir_setup_triangle tri = {};
   tri.top_left = IR_SETUP_FRONT;
   for (unsigned j = 0; j < 2; j++) {
      float4 pos = v[point ? 0 : j].position;
      if (!(pos.w > 0.f))
         return;
      tri.iw[j] = 1.f / pos.w;
      tri.sx[j] = pos.x * tri.iw[j] * state.viewport_scale[0] + state.viewport_translate[0];
      tri.sy[j] = pos.y * tri.iw[j] * state.viewport_scale[1] + state.viewport_translate[1];
      tri.sz[j] = pos.z * tri.iw[j] * state.viewport_scale[2] + state.viewport_translate[2];
      if (!isfinite(tri.sx[j]) || !isfinite(tri.sy[j]) || !isfinite(tri.sz[j]) ||
          fabsf(tri.sx[j]) > 1048576.f || fabsf(tri.sy[j]) > 1048576.f) {
         atomicOr(error, IR_RASTER_ERROR_RANGE);
         return;
      }
      tri.weight[j][0] = v[point ? 0 : j].weight.x;
      tri.weight[j][1] = v[point ? 0 : j].weight.y;
      tri.weight[j][2] = 0.f;
   }
   tri.sx[2] = tri.sx[1]; tri.sy[2] = tri.sy[1];
   tri.sz[2] = tri.sz[1]; tri.iw[2] = tri.iw[1];
   if (point) {
      int x = ir_line_snap(tri.sx[0]), y = ir_line_snap(tri.sy[0]);
      int fixed_width;
      if (state.point_quad || (state.sample_count > 1 && state.multisample)) {
         fixed_width = max(256, ir_line_snap(state.primitive_size));
         x -= fixed_width / 2;
         y -= fixed_width / 2;
      } else {
         int width = max(1, (ir_line_snap(state.primitive_size) + 127) >> 8);
         y--;
         if (width & 1) {
            x = (x >> 8) - (width - 1) / 2;
            y = (y >> 8) - (width - 1) / 2;
         } else {
            x = ((x + 128) >> 8) - width / 2;
            y = ((y + 128) >> 8) - width / 2;
         }
         x *= 256;
         y *= 256;
         fixed_width = width * 256;
      }
      tri.edges[0] = {-(long long)x, 1, 0};
      tri.edges[1] = {(long long)x + fixed_width, -1, 0};
      tri.edges[2] = {-(long long)y, 0, 1};
      tri.edges[3] = {(long long)y + fixed_width, 0, -1};
      primitive.point_size = fixed_width * (1.f / 256.f);
      tri.top_left |= 1u | (1u << (state.point_bottom_edge ? 3 : 2));
   } else {
      if (tri.sx[0] == tri.sx[1] && tri.sy[0] == tri.sy[1])
         return;
      if (state.sample_count > 1 && state.multisample)
         ir_multisample_line_edges(tri, state.primitive_size);
      else
         ir_line_edges(tri, state.primitive_size);
   }
   primitive.triangles[0] = tri;
   primitive.count = 1;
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
   primitive.point_size = state.primitive_size;
   if (state.primitive_kind == IR_PRIMITIVE_POINT && state.point_size_slot) {
      float size = vertices[(size_t)primitive.ids[0] * IR_RASTER_SLOTS +
                            state.point_size_slot - 1].x;
      state.primitive_size = fminf(fmaxf(size, 1.f), 8.f);
      primitive.point_size = state.primitive_size;
   }
   if (state.primitive_kind != IR_PRIMITIVE_TRIANGLE) {
      ir_setup_small(original, primitive, state, error);
      return;
   }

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
      tri.top_left = front ? IR_SETUP_FRONT : 0u;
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
