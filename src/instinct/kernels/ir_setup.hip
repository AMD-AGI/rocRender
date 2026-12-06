/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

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
   bool edge, vertex_edge;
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

/* Reconstruct user-plane distances from original shader outputs and the
 * homogeneous clipping weights, without enlarging per-primitive storage.
 */
__device__ float
ir_setup_clip_distance(ir_clip_vertex v, unsigned plane,
                       const float4 *vertices, const unsigned ids[3],
                       const ir_raster_state &state)
{
   if (plane < 6)
      return ir_clip_distance(v.position, plane, state.clip_halfz);
   unsigned user = plane - 6;
   unsigned slot = state.clip_distance_slot + user / 4;
   float weights[3] = {v.weight.x, v.weight.y, v.weight.z};
   float distance = 0.f;
   for (unsigned i = 0; i < 3; i++) {
      if (weights[i] == 0.f)
         continue;
      float4 output = ir_output_slot(vertices, ids[i], slot, state);
      float components[4] = {output.x, output.y, output.z, output.w};
      distance += weights[i] * components[user % 4];
   }
   return distance;
}

__device__ bool
ir_clip_plane_enabled(unsigned plane, const ir_raster_state &state)
{
   if (plane == 4)
      return state.depth_clip_near;
   if (plane == 5)
      return state.depth_clip_far;
   return plane < 6 || (state.clip_plane_enable & (1u << (plane - 6)));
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
ir_clip_triangle(const float4 p[3], ir_clip_vertex polygon[17],
                  const float4 *vertices, const unsigned ids[3],
                  const ir_raster_state &state, unsigned *error, unsigned edge_mask = 7,
                  bool *pipeline_clip = nullptr)
{
   ir_clip_vertex scratch[17];
   ir_clip_vertex *in = polygon, *out = scratch;
   unsigned count = 3;
   bool guard_band = !state.depth_format && !state.stencil_bytes &&
                     state.fill_front == IR_POLYGON_MODE_FILL && state.fill_back == IR_POLYGON_MODE_FILL;

   for (unsigned i = 0; i < 3; i++) {
      if (!isfinite(p[i].x) || !isfinite(p[i].y) ||
          !isfinite(p[i].z) || !isfinite(p[i].w)) {
         /* Nonfinite shader positions have no rasterizable coverage. */
         return 0;
      }
      in[i] = {p[i], make_float3(i == 0, i == 1, i == 2), (edge_mask & (1u << i)) != 0, true};
      if (state.edgeflag_slot)
         in[i].vertex_edge = ir_output_slot(vertices,ids[i],state.edgeflag_slot-1,state).x != 0.f;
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
   for (unsigned plane = first_plane; plane < 14; plane++) {
      if (!ir_clip_plane_enabled(plane, state))
         continue;
      unsigned outside = 0;
      for (unsigned i = 0; i < 3; i++)
         outside += ir_setup_clip_distance(in[i], plane, vertices, ids, state) < 0.f;
      if (outside == 3)
         return 0;
      if (outside)
         clipmask |= 1u << plane;
   }

   if (pipeline_clip)
      *pipeline_clip = clipmask != 0;
   bool unfilled = state.fill_front != IR_POLYGON_MODE_FILL || state.fill_back != IR_POLYGON_MODE_FILL;
   /* LLVM tests canonical XY, but Mesa's clip stage uses the two-w guard
    * band. Even a no-op clip emits a fan and resets its stipple counter.
    */
   /* A convex triangle gains at most one vertex per canonical/user plane. */
   for (unsigned plane = first_plane; plane < 14 && count >= 3; plane++) {
      if (!(clipmask & (1u << plane)))
         continue;
      unsigned n = 0;
      for (unsigned i = 0; i < count; i++) {
         ir_clip_vertex a = in[i], b = in[(i + 1) % count];
         float da = ir_setup_clip_distance(a, plane, vertices, ids, state);
         float db = ir_setup_clip_distance(b, plane, vertices, ids, state);
         if (unfilled && !state.multisample && plane < 4) {
            da += a.position.w;
            db += b.position.w;
         }
         if (!isfinite(da) || !isfinite(db)) {
            /* Nonfinite clip distances cannot form a finite intersection. */
            return 0;
         }
         if (da >= 0.f) {
            if (n == 17) {
               atomicOr(error, IR_RASTER_ERROR_CLIP);
               return 0;
            }
            out[n++] = a;
         }
         if ((da >= 0.f && db < 0.f) || (da < 0.f && db >= 0.f)) {
            if (n == 17) {
               atomicOr(error, IR_RASTER_ERROR_CLIP);
               return 0;
            }
            if (!isfinite(da - db)) {
               atomicOr(error, IR_RASTER_ERROR_RANGE);
               return 0;
            }
            ir_clip_vertex intersection = ir_clip_intersect(a, b, da, db);
            intersection.edge = da < 0.f ? a.edge : plane >= 6 ? true : a.edge;
            intersection.vertex_edge = da < 0.f ? a.vertex_edge : plane >= 6;
            out[n++] = intersection;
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

/* Register path of ir_clip_triangle for the common triangle that needs no
 * clipping: every position finite with w > 0, and no enabled plane that
 * would clip it. It evaluates the guard band and plane tests with the same
 * operations, so its result equals ir_clip_triangle's: 0 when one plane has
 * all three corners outside (a rejection, pipeline_clip stays false), or 3
 * with polygon[0..2] = the input corners (clipmask 0, pipeline_clip false,
 * no w = 0 corner to drop). Any other case returns -1 and the caller runs
 * ir_clip_triangle, whose clip arrays then stay off the common path, as
 * it does for unfilled modes, whose edge walk reads the polygon array. */
static __device__ __forceinline__ int
ir_clip_triangle_unclipped(const float4 p[3], ir_clip_vertex v[3],
                           const float4 *vertices, const unsigned ids[3],
                           const ir_raster_state &state, unsigned edge_mask)
{
   /* Unfilled modes walk the polygon's edges: they keep the clip arrays. */
   if (state.fill_front != IR_POLYGON_MODE_FILL || state.fill_back != IR_POLYGON_MODE_FILL)
      return -1;
   bool guard_band = !state.depth_format && !state.stencil_bytes;
   for (unsigned i = 0; i < 3; i++) {
      if (!isfinite(p[i].x) || !isfinite(p[i].y) ||
          !isfinite(p[i].z) || !isfinite(p[i].w) || !(p[i].w > 0.f))
         return -1;
      v[i] = {p[i], make_float3(i == 0, i == 1, i == 2), (edge_mask & (1u << i)) != 0, true};
      if (state.edgeflag_slot)
         v[i].vertex_edge = ir_output_slot(vertices,ids[i],state.edgeflag_slot-1,state).x != 0.f;
      float sx = p[i].x / p[i].w * state.viewport_scale[0] +
                 state.viewport_translate[0];
      float sy = p[i].y / p[i].w * state.viewport_scale[1] +
                 state.viewport_translate[1];
      guard_band &= p[i].w > 0.f && isfinite(sx) && isfinite(sy) &&
                    fabsf(sx) <= 1048576.f && fabsf(sy) <= 1048576.f;
   }
   bool partial = false;
   for (unsigned plane = guard_band ? 4 : 0; plane < 14; plane++) {
      if (!ir_clip_plane_enabled(plane, state))
         continue;
      unsigned outside = 0;
      for (unsigned i = 0; i < 3; i++)
         outside += ir_setup_clip_distance(v[i], plane, vertices, ids, state) < 0.f;
      if (outside == 3)
         return 0;
      partial |= outside != 0;
   }
   return partial ? -1 : 3;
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

         will_draw_start = y1diff >= 0.f;
         will_draw_end = y2diff < 0.f;

         if (will_draw_start != draw_start) {
            y_offset_end = -y1diff + 0.5f;
            x_offset_end = y_offset_end * dxdy;
         }

         if (will_draw_end != draw_end) {
            y_offset = -y2diff + 0.5f;
            x_offset = y_offset * dxdy;
         }
      } else {
         will_draw_start = y1diff < 0.f;
         will_draw_end = y2diff >= 0.f;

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
ir_multisample_line_edges(ir_setup_triangle &tri, float width, bool bottom_edge = false)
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
      if (tri.edges[j].x > 0 || (tri.edges[j].x == 0 &&
          (bottom_edge ? tri.edges[j].y > 0 : tri.edges[j].y < 0)))
         tri.top_left |= 1u << j;
   }
}

/* Mesa aaline geometry: half-pixel endpoint extension and a one-pixel
 * coverage ramp at either side. Original endpoints remain for interpolation.
 */
static __device__ void
ir_smooth_line_edges(ir_setup_triangle &tri, float width)
{
   float dx = tri.sx[1] - tri.sx[0], dy = tri.sy[1] - tri.sy[0];
   float length = sqrtf(dx * dx + dy * dy);
   if (length == 0.f) return;
   ir_setup_triangle expanded = tri;
   expanded.sx[0] -= .5f * dx / length;
   expanded.sy[0] -= .5f * dy / length;
   expanded.sx[1] += .5f * dx / length;
   expanded.sy[1] += .5f * dy / length;
   ir_multisample_line_edges(expanded, fmaxf(width, 1.f) + 1.f);
   for (unsigned i = 0; i < 4; i++) tri.edges[i] = expanded.edges[i];
   tri.top_left = expanded.top_left;
}

static __device__ void
ir_setup_small(const float4 original[3], ir_primitive &primitive,
               const float4 *vertices, const ir_raster_state &state, unsigned *error,
               bool clipped = false, unsigned long long statistics = 0)
{
   bool point = state.primitive_kind == IR_PRIMITIVE_POINT;
   ir_clip_vertex v[2] = {{original[0], make_float3(1.f, 0.f, 0.f)},
                          {original[1], make_float3(0.f, 1.f, 0.f)}};
   bool guard_band = state.point_line_tri_clip ||
                     (!point && !state.depth_format && !state.stencil_bytes &&
                      !(state.sample_count > 1 && state.multisample));
   for (unsigned j = 0; j < 2; j++) {
      float sx = original[j].x / original[j].w * state.viewport_scale[0] + state.viewport_translate[0];
      float sy = original[j].y / original[j].w * state.viewport_scale[1] + state.viewport_translate[1];
      guard_band &= original[j].w > 0.f && isfinite(sx) && isfinite(sy) &&
                    fabsf(sx) <= 1048576.f && fabsf(sy) <= 1048576.f;
   }
   float lo = 0.f, hi = 1.f;
   for (unsigned plane = clipped ? 14 : guard_band ? 4 : 0; plane < 14; plane++) {
      if (!ir_clip_plane_enabled(plane, state))
         continue;
      float a = ir_setup_clip_distance(v[0], plane, vertices, primitive.ids, state);
      float b = point ? a : ir_setup_clip_distance(v[1], plane, vertices, primitive.ids, state);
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
#if IR_PIPELINE_STATISTICS
   if (statistics && !clipped) ir_statistics_add(statistics, 6);
#endif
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
      if (state.point_quad || state.point_smooth || (state.sample_count > 1 && state.multisample)) {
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
      if (state.line_stipple_factor) {
         float dx = tri.sx[1] - tri.sx[0], dy = tri.sy[1] - tri.sy[0];
         primitive.stipple_length = (unsigned)ceilf(state.line_rectangular ?
            sqrtf(dx * dx + dy * dy) : fmaxf(fabsf(dx), fabsf(dy)));
      }
      if (tri.sx[0] == tri.sx[1] && tri.sy[0] == tri.sy[1])
         return;
      if (state.line_smooth)
         ir_smooth_line_edges(tri, state.primitive_size);
      else if (state.line_rectangular)
         ir_multisample_line_edges(tri, state.primitive_size, state.line_bottom_edge);
      else
         ir_line_edges(tri, state.primitive_size);
   }
   tri.point_size = primitive.point_size;
   tri.stipple_length = primitive.stipple_length;
   tri.stipple_phase = 0;
   primitive.triangles[0] = tri;
   primitive.count = 1;
}

/* Stream-ordered reservation makes each draw/instance append deterministically.
 * Whole primitives are dropped together when any written target fills up.
 */
extern "C" __global__ void
ir_stream_output_reserve(const unsigned char *arena, unsigned char *scratch,
                          const ir_epoch_command *commands, unsigned count)
{
   if (blockIdx.x || threadIdx.x)
      return;
   for (unsigned c = 0; c < count; c++) {
      const ir_epoch_command &cmd = commands[c];
      if (!cmd.stream_output)
         continue;
      if (cmd.continuation &&
          !((const ir_epoch_continuation *)(scratch + cmd.continuation))
               ->active)
         continue;
      const ir_stream_output &so = *(const ir_stream_output *)(arena + cmd.stream_output);
      unsigned vertices = cmd.state.primitive_kind == IR_PRIMITIVE_POINT ? 1 :
                          cmd.state.primitive_kind == IR_PRIMITIVE_LINE ? 2 : 3;
      unsigned primitives[IR_GS_MAX_STREAMS] = {};
      if (cmd.gs_vertices) {
         /* GS slots include holes at strip starts and after EndPrimitive.
          * Prefix only complete emitted primitives, in input/emission order.
          */
         const unsigned *indices = (const unsigned *)(scratch + cmd.gs_indices);
         unsigned *ordinal = (unsigned *)(scratch + cmd.generated);
         unsigned count = cmd.indirect ? cmd.state.triangle_count : cmd.count;
         for (unsigned t = 0; t < count; t++) {
            bool complete = indices[(size_t)t * 3] != ~0u;
            unsigned stream = complete ? ((const unsigned *)(scratch + cmd.gs_streams))[t] : 0;
            ordinal[t] = complete ? primitives[stream]++ : ~0u;
         }
      } else if (cmd.tess_batch) {
         const ir_epoch_continuation &next =
             *(const ir_epoch_continuation *)(scratch + cmd.continuation);
         unsigned *ordinal = (unsigned *)(scratch + cmd.generated);
         for (unsigned t = 0; t < cmd.count; t++)
            ordinal[t] = t < next.primitives ? primitives[0]++ : ~0u;
      } else if (cmd.tess_patches) {
         unsigned width = cmd.tess_points ? 1 : cmd.tess_domain == 2 ? 2 : 3;
         unsigned per_patch = 24576 / width;
         const unsigned *counts = (const unsigned *)(scratch + cmd.tess_counts);
         unsigned *ordinal = (unsigned *)(scratch + cmd.generated);
         unsigned first_patch =
             cmd.tess_patch_group
                 ? ((const ir_epoch_continuation *)(scratch + cmd.continuation))
                       ->patch
                 : 0;
         if (cmd.tess_patch_map &&
             first_patch >=
                 ((const unsigned *)(scratch + cmd.tess_patch_map))[0])
            continue;
         unsigned last_patch =
             cmd.tess_patch_group ? first_patch + 1 : cmd.tess_patches;
         for (unsigned patch = first_patch; patch < last_patch; patch++) {
            unsigned count = counts[patch] / width;
            for (unsigned local = 0; local < per_patch; local++)
               ordinal[(cmd.tess_patch_group ? 0 : patch) * per_patch + local] =
                   local < count ? primitives[0]++ : ~0u;
         }
      } else {
         primitives[0] = cmd.indirect ? cmd.state.triangle_count :
            cmd.restart ? *(const unsigned *)(scratch + cmd.restart) : cmd.count;
      }
      ir_stream_output_reservation &reservation =
         *(ir_stream_output_reservation *)(scratch + cmd.stream_output_result);
      unsigned captured_streams = 0;
      for (unsigned i = 0; i < so.num_outputs; i++)
         captured_streams |= 1u << so.output[i].stream;
      unsigned written[IR_GS_MAX_STREAMS];
      for (unsigned stream = 0; stream < IR_GS_MAX_STREAMS; stream++)
         written[stream] = captured_streams & (1u << stream) ? primitives[stream] : 0;
      for (unsigned i = 0; i < so.num_outputs; i++) {
         if (!so.stride[so.output[i].buffer])
            written[so.output[i].stream] = 0;
      }
      for (unsigned b = 0; b < 4; b++) {
         if (!so.stride[b])
            continue;
         unsigned long long offset = *(const unsigned long long *)so.offset[b];
         reservation.offset[b] = offset;
         unsigned long long remaining = offset < so.size[b] ? so.size[b] - offset : 0;
         unsigned stream = so.buffer_stream[b];
         written[stream] = min(written[stream], (unsigned)(remaining / (so.stride[b] * vertices)));
      }
      bool overflow = false;
      for (unsigned stream = 0; stream < IR_GS_MAX_STREAMS; stream++) {
         reservation.primitives[stream] = written[stream];
         if (so.query_written[stream])
            *(unsigned long long *)so.query_written[stream] += written[stream];
         if (so.query_needed[stream])
            *(unsigned long long *)so.query_needed[stream] += primitives[stream];
         if (so.written)
            ((unsigned long long *)so.written)[stream] += written[stream];
         if ((captured_streams & (1u << stream)) && written[stream] < primitives[stream]) {
            overflow = true;
            if (so.overflow)
               ((unsigned long long *)so.overflow)[stream] += primitives[stream] - written[stream];
         }
      }
      if (overflow && so.overflow_any)
         *(unsigned long long *)so.overflow_any += 1;
      for (unsigned b = 0; b < 4; b++) {
         if (so.stride[b])
            *(unsigned long long *)so.offset[b] +=
               (unsigned long long)written[so.buffer_stream[b]] * vertices * so.stride[b];
      }
   }
}

__device__ void
ir_stream_output_store(const unsigned char *arena, const unsigned char *scratch,
                        const ir_epoch_command &cmd, const ir_primitive &primitive,
                        unsigned ordinal)
{
   const ir_stream_output &so = *(const ir_stream_output *)(arena + cmd.stream_output);
   const ir_stream_output_reservation &reservation =
      *(const ir_stream_output_reservation *)(scratch + cmd.stream_output_result);
   if (ordinal >= reservation.primitives[primitive.stream])
      return;
   unsigned vertices = cmd.state.primitive_kind == IR_PRIMITIVE_POINT ? 1 :
                       cmd.state.primitive_kind == IR_PRIMITIVE_LINE ? 2 : 3;
   const float4 *values = (const float4 *)(scratch + cmd.output);
   for (unsigned i = 0; i < so.num_outputs; i++) {
      const ir_stream_output_decl &out = so.output[i];
      if (!so.stride[out.buffer] || out.stream != primitive.stream)
         continue;
      for (unsigned v = 0; v < vertices; v++) {
         unsigned id = primitive.ids[v];
         float4 value = ir_output_slot(values, id, out.slot, cmd.state);
         const unsigned *source = (const unsigned *)&value;
         unsigned long long offset = reservation.offset[out.buffer] +
            ((unsigned long long)ordinal * vertices + v) * so.stride[out.buffer] + out.offset;
         unsigned *dest = (unsigned *)(so.buffer[out.buffer] + offset);
         for (unsigned k = 0; k < out.components; k++)
            dest[k] = source[out.component + k];
      }
   }
}

/* Scope exit covers clipped fans and every early rejection without a second
 * capacity-sized primitive scan. Only survivors touch the dense bitmap. */
struct ir_setup_bin_live {
   unsigned long long *bits;
   const ir_primitive &primitive;
   unsigned slot;
   __device__ __forceinline__ ~ir_setup_bin_live()
   {
      if (bits && primitive.count)
         atomicOr(&bits[slot / 64], 1ull << (slot & 63));
   }
};

#ifndef IR_DEPTH_INLINE_PIXELS
#define IR_DEPTH_INLINE_PIXELS 64
#endif
__device__ bool ir_depth_inline(const ir_frame_plane &plane, const ir_epoch_command &cmd,
                                const ir_primitive &primitive, const ir_setup_triangle &tri);

/* Vertex work of triangle-list commands flagged vertex_triangles, by setup
 * group: 768 threads shade the group's 3 x 256 output vertices (one each,
 * with the vertex kernel's own code) and store them exactly as
 * ir_vertex_kernel would (it skips these commands). Triangle t then repeats
 * setup's unclipped rejection on its corners' positions; a group whose
 * triangles all reject is skipped by setup. Empty primitive records are
 * written for epochs whose readers scan them (primitives non-null). */
/* Setup groups hold 256 triangles (the host's IR_EXEC_BLOCK_THREADS). */
#define IR_VERTEX_TRIANGLE_GROUP 256
#define IR_VERTEX_TRIANGLE_THREADS (3 * IR_VERTEX_TRIANGLE_GROUP)
extern "C" __global__ __launch_bounds__(IR_VERTEX_TRIANGLE_THREADS) __attribute__((amdgpu_waves_per_eu(6))) void
ir_vertex_triangles_kernel(const unsigned char *arena, unsigned char *scratch,
                           const ir_epoch_command *commands, ir_epoch_work *setup_work,
                           ir_primitive *primitives, unsigned *error,
                           unsigned *list, unsigned *list_count)
{
   const ir_epoch_work job = ir_uniform_load_aligned<ir_epoch_work>((unsigned long long)&setup_work[blockIdx.x]);
   if (job.command == ~0u)
      return;
   const ir_epoch_command &cmd = *(const ir_epoch_command *)ir_uniform_u64((unsigned long long)&commands[job.command]);
   if (!ir_uniform_load_aligned<unsigned>((unsigned long long)&cmd.vertex_triangles))
      return;
   __shared__ float4 positions[IR_VERTEX_TRIANGLE_THREADS];
   __shared__ unsigned unshaded;
   if (!threadIdx.x)
      unshaded = 0;
   __syncthreads();
   /* The block's command is uniform: its fields load on the scalar unit. */
#define IR_CMD(field) ir_uniform_load_aligned<__typeof__(cmd.field)>((unsigned long long)&cmd.field)
   unsigned count = IR_CMD(count), triangle_count = IR_CMD(state.triangle_count);
   {
      float4 *outputs = (float4 *)(scratch + IR_CMD(output));
      unsigned long long mask = IR_CMD(state.output_mask);
      unsigned stride = IR_CMD(state.output_stride);
      float4 output[IR_RASTER_SLOTS] = {};
      unsigned output_vertex;
      unsigned v = job.first * 3 + threadIdx.x;
      if (ir_vertex_shade(arena, scratch, cmd, v, output, error, output_vertex)) {
         unsigned compact = 0;
#pragma unroll
         for (unsigned slot = 0; slot < IR_RASTER_SLOTS; slot++)
            if (mask & (1ull << slot))
               outputs[(size_t)output_vertex * stride + compact++] = output[slot];
         positions[threadIdx.x] = ir_setup_opaque(output[0]); /* position_slot == VARYING_SLOT_POS */
      } else {
         atomicOr(&unshaded, 1u);
      }
   }
   __syncthreads();
   unsigned t = job.first + threadIdx.x;
   bool reject = true;
   if (threadIdx.x < IR_VERTEX_TRIANGLE_GROUP && t < count && t < triangle_count) {
      const ir_raster_state rs = ir_uniform_load_aligned<ir_raster_state>((unsigned long long)&cmd.state);
      float4 p[3] = {positions[threadIdx.x * 3], positions[threadIdx.x * 3 + 1],
                     positions[threadIdx.x * 3 + 2]};
      unsigned viewports = IR_CMD(viewports);
      ir_viewport_state viewport = {};
      if (viewports)
         viewport = ir_uniform_load_aligned<ir_viewport_state>((unsigned long long)(arena + viewports));
      reject = !unshaded && ir_cull_rejects(p, rs, viewports ? viewport.scale : rs.viewport_scale,
                                            viewports ? viewport.translate : rs.viewport_translate);
   }
#undef IR_CMD
   if (list) {
      /* Survivors go to setup's list (one append per wave); setup never
       * visits rejected triangles, so they get their empty records here. */
      bool keep = !reject;
      unsigned long long wave = __ballot(keep);
      unsigned lane = threadIdx.x & (IR_WAVE_SIZE - 1u), base = 0;
      if (wave && lane == __ffsll(wave) - 1)
         base = atomicAdd(list_count, (unsigned)__popcll(wave));
      base = __shfl(base, __ffsll(wave ? wave : 1) - 1, IR_WAVE_SIZE);
      if (keep) {
         unsigned at = base + __popcll(wave & ((1ull << lane) - 1));
         list[2 * at] = job.command;
         list[2 * at + 1] = t;
      } else if (primitives && threadIdx.x < IR_VERTEX_TRIANGLE_GROUP && t < count) {
         ir_primitive &primitive = primitives[cmd.first + t];
         primitive.command = job.command;
         primitive.count = 0;
      }
      return;
   }
   if (!__syncthreads_and(reject))
      return;
   if (!threadIdx.x)
      setup_work[blockIdx.x].command = ~0u;
   if (primitives && threadIdx.x < IR_VERTEX_TRIANGLE_GROUP && t < count) {
      ir_primitive &primitive = primitives[cmd.first + t];
      primitive.command = job.command;
      primitive.count = 0;
   }
}

/* List: one listed (command, triangle) of plane 0 (item), from
 * ir_setup_list_kernel; otherwise the block's setup work entry. */
template<bool Statistics, bool List = false>
static __device__ __forceinline__ void
ir_setup_execute(const ir_frame_plane *planes, unsigned item = 0)
{
   const ir_frame_plane &plane = planes[List ? 0 : blockIdx.z];
   if (!List && blockIdx.x >= plane.setup_groups)
      return;
   const unsigned char *arena = plane.arena, *scratch = plane.scratch;
   const ir_epoch_command *commands = plane.commands;
   ir_primitive *primitives = const_cast<ir_primitive *>(plane.primitives);
   unsigned *error = plane.error;
   ir_epoch_work job;
   unsigned t;
   if (List) {
      job.command = plane.setup_list[2 * item];
      t = plane.setup_list[2 * item + 1];
      job.first = t;
   } else {
      job = plane.setup_work[blockIdx.x];
      if (job.command == ~0u)
         return;
      t = job.first + threadIdx.x;
   }
   const ir_epoch_command &cmd = commands[job.command];
   if (!List && plane.setup_list && cmd.vertex_triangles)
      return;
   if (plane.window_count && t >= cmd.count)
      return;
   unsigned g = cmd.first + t;
   /* Reject whole unrelated groups before reading setup inputs or storage.
    * Keep t command-local for assembly/PrimitiveID; only storage is rebased. */
   if (plane.window_count &&
       (g < plane.window_first || g - plane.window_first >= plane.window_count))
      return;
   unsigned slot = plane.window_count ? g - plane.window_first : g;
   unsigned tess_patch =
       cmd.tess_patch_group
           ? ((const ir_epoch_continuation *)(scratch + cmd.continuation))
                 ->patch
           : 0;
   ir_raster_state state = cmd.state;
   unsigned long long statistics = Statistics ? cmd.statistics : 0;
   if (!cmd.tess_batch && cmd.tess_patch_map &&
       tess_patch >= ((const unsigned *)(scratch + cmd.tess_patch_map))[0]) {
      if (t < cmd.count) {
         ir_primitive &primitive = primitives[slot];
         primitive.command = job.command;
         primitive.count = primitive.layer = primitive.viewport = 0;
         primitive.stipple_length = primitive.stipple_phase = 0;
         primitive.ids[0] = primitive.ids[1] = primitive.ids[2] = ~0u;
      }
      return;
   }
   unsigned tess_local = 0;
   const ir_tess_element *tess_element = nullptr;
   if (cmd.tess_batch && !cmd.gs_vertices) {
      tess_element = ir_tess_primitive_element(scratch, cmd, t, &tess_local);
      if (tess_element)
         tess_patch = tess_element->patch;
   }
   if (t < cmd.count && cmd.tess_patches && !cmd.gs_vertices) {
      primitives[slot].command = job.command;
      primitives[slot].count = 0;
      primitives[slot].layer = 0;
      primitives[slot].stipple_length = primitives[slot].stipple_phase = 0;
      primitives[slot].ids[0] = primitives[slot].ids[1] =
         primitives[slot].ids[2] = ~0u;
   }
   if (cmd.tess_batch && !cmd.gs_vertices) {
      if (!tess_element)
         return;
   } else if (cmd.tess_patches && !cmd.gs_vertices) {
      unsigned width = cmd.tess_points ? 1 : cmd.tess_domain == 2 ? 2 : 3;
      unsigned per_patch = 24576 / width;
      unsigned patch = cmd.tess_patch_group ? tess_patch : t / per_patch;
      unsigned local = t % per_patch;
      if (patch >= cmd.tess_patches ||
          local >=
              ((const unsigned *)(scratch + cmd.tess_counts))[patch] / width)
         return;
   }
   if (t >= cmd.count)
      return;
   ir_primitive &primitive = primitives[slot];
   primitive.triangles = cmd.triangle_capacity ? (ir_setup_triangle *)
      (plane.window_count ?
         plane.window_triangles + (size_t)slot * cmd.triangle_capacity * sizeof(ir_setup_triangle) :
         (unsigned long long)(scratch + cmd.triangle_offset + (size_t)t * cmd.triangle_capacity * sizeof(ir_setup_triangle))) : nullptr;
   primitive.command = tess_element ? tess_element->command : job.command;
   if (cmd.tess_batch && cmd.gs_vertices) {
      unsigned local;
      const ir_tess_element *element = ir_tess_primitive_element(
          scratch, cmd, t / (cmd.gs_vertices * cmd.gs_invocations), &local);
      if (element)
         primitive.command = element->command;
   }
   primitive.raster_kind = state.primitive_kind;
   primitive.polygon_stipple_reset = 0;
   primitive.count = 0;
   ir_setup_bin_live live = {plane.bin_live, primitive, slot};
   primitive.layer = 0;
   primitive.viewport = 0;
   primitive.stream = 0;
   primitive.stipple_length = primitive.stipple_phase = 0;
   primitive.ids[0] = primitive.ids[1] = primitive.ids[2] = ~0u;
   if (cmd.continuation &&
       !((const ir_epoch_continuation *)(scratch + cmd.continuation))->active)
      return;
   if (cmd.clear)
      return;
   const float4 *vertices = (const float4 *)(scratch + cmd.output);
   const unsigned *indices = cmd.gs_vertices ?
      (const unsigned *)(scratch + cmd.gs_indices) : (const unsigned *)(arena + cmd.indices);
   if (t >= state.triangle_count)
      return;

   if (state.position_slot >= IR_RASTER_SLOTS) {
      atomicOr(error, IR_RASTER_ERROR_STATE);
      return;
   }
   unsigned instance_vertex_base = 0;
   if (cmd.device_draw && !cmd.gs_vertices) {
      instance_vertex_base = (t / cmd.instance_primitives) * cmd.instance_vertices;
      t %= cmd.instance_primitives;
   }
   const ir_vertex_state &vertex_state = cmd.device_vertex_state ?
      *(const ir_vertex_state *)cmd.device_vertex_state : *(const ir_vertex_state *)(arena + cmd.vertex_state);
   primitive.primitive_id = vertex_state.mode == 7 || vertex_state.mode == 8 ? t / 2 :
                            vertex_state.mode == 9 ? 0 : t;
   if (cmd.tess_patches && !cmd.gs_vertices) {
      unsigned width = cmd.tess_points ? 1 : cmd.tess_domain == 2 ? 2 : 3;
      unsigned per_patch = 24576 / width;
      unsigned patch = cmd.tess_patch_group ? tess_patch : t / per_patch;
      /* Tessellation primitives retain their input patch's PrimitiveID. */
      primitive.primitive_id = patch + (tess_element ?
         commands[tess_element->command].tess_patch_base : cmd.tess_patch_base);
   } else if (cmd.indirect && !cmd.gs_vertices) {
      primitive.primitive_id = ((const unsigned *)(scratch + cmd.generated))[t * 2 + 1];
   }
   unsigned start = 0, assembled = t;
   bool close_loop = false;
   if (cmd.restart && !cmd.gs_vertices) {
      const unsigned *map = (const unsigned *)(scratch + cmd.restart);
      if (t >= map[0])
         return;
      primitive.primitive_id = map[3 + t * 3];
      start = map[1 + t * 3];
      t = map[2 + t * 3];
      close_loop = (t & 0x80000000u) != 0;
      t &= 0x7fffffffu;
   }
   size_t first = (size_t)t * 3;
   float4 original[3];
   for (unsigned j = 0; j < 3; j++) {
      unsigned width = cmd.tess_points ? 1 : cmd.tess_domain == 2 ? 2 : 3;
      unsigned tess_index = t * width + min(j, width - 1);
      if (cmd.tess_patches && !cmd.tess_ccw && !cmd.tess_points &&
          cmd.tess_domain != 2 && tess_index % 3)
         tess_index = tess_index % 3 == 1 ? tess_index + 1 : tess_index - 1;
      unsigned id =
          cmd.tess_patches && !cmd.gs_vertices
              ? ((const unsigned *)(scratch + cmd.tess_indices))[tess_index]
          : cmd.indirect && !cmd.gs_vertices ?
              t * (state.primitive_kind == IR_PRIMITIVE_POINT ? 1u :
                   state.primitive_kind == IR_PRIMITIVE_LINE ? 2u : 3u) +
              min(j, state.primitive_kind == IR_PRIMITIVE_POINT ? 0u :
                     state.primitive_kind == IR_PRIMITIVE_LINE ? 1u : 2u)
          : close_loop   ? (j ? start : start + t)
          : !cmd.indices && !cmd.gs_vertices ?
              start + t * (state.primitive_kind == IR_PRIMITIVE_POINT ? 1u :
                           state.primitive_kind == IR_PRIMITIVE_LINE ? 2u : 3u) +
              min(j, state.primitive_kind == IR_PRIMITIVE_POINT ? 0u :
                     state.primitive_kind == IR_PRIMITIVE_LINE ? 1u : 2u)
                         : start + indices[first + j];
      if (cmd.device_draw && !cmd.gs_vertices) {
         unsigned ids[3];
         ir_indirect_triangle(vertex_state.mode, vertex_state.count, t, state.flatshade_first, ids);
         id = ids[j];
      }
      if (cmd.gs_vertices) {
         if (id == ~0u)
            return;
         id += (t / cmd.gs_vertices) * cmd.gs_vertices;
      }
      if (cmd.tess_patches && !cmd.gs_vertices) {
         const unsigned *offsets =
             (const unsigned *)(scratch + cmd.tess_vertex_offsets);
         id = cmd.tess_batch ? id : cmd.tess_patch_group ? id % 8192 : offsets[id / 8192] + id % 8192;
      }
      id += instance_vertex_base;
      if (id >= state.vertex_count) {
         atomicOr(error, IR_RASTER_ERROR_INDEX);
         return;
      }
      primitive.ids[j] = id;
      original[j] = ir_output_slot(vertices, id, state.position_slot, state);
      primitive.original_w[j] = original[j].w;
   }
   if (cmd.gs_vertices)
      primitive.stream = ((const unsigned *)(scratch + cmd.gs_streams))[t];
   /* Mesa counts complete decomposed primitives, including triangles from
    * quads/polygons, independently of their original raster PrimitiveID.
    */
   /* Assembly can return early for absent or invalid primitives. Ballot only
    * surviving lanes and group by the complete counter address, stream included.
    * Each contribution is one, so popcount is the exact 64-bit wave sum. */
   unsigned lane = threadIdx.x & (IR_WAVE_SIZE - 1u);
   unsigned long long counters = __ballot(state.generated_primitives != 0);
   unsigned long long address = state.generated_primitives ?
      state.generated_primitives + primitive.stream * 8ull : 0;
   while (counters) {
      unsigned leader = __ffsll(counters) - 1;
      unsigned long long key = __shfl(address, leader, IR_WAVE_SIZE);
      unsigned long long group = __ballot((counters & (1ull << lane)) && address == key);
      if (lane == leader)
         atomicAdd((unsigned long long *)key, (unsigned long long)__popcll(group));
      counters &= ~group;
   }
   if (Statistics) {
      if (!cmd.gs_vertices && !cmd.tess_patches)
         ir_statistics_add(statistics, 1);
      if (cmd.gs_vertices) ir_statistics_add(statistics, 4);
   }
   if (cmd.stream_output) {
      unsigned ordinal = (cmd.gs_vertices || cmd.tess_patches)
                             ? ((const unsigned *)(scratch + cmd.generated))[t]
                             : job.first + threadIdx.x;
      ir_stream_output_store(arena, scratch, cmd, primitive, List ? t : ordinal);
   }
   if (state.rasterizer_discard || primitive.stream != 0)
      return;
   if (Statistics) ir_statistics_add(statistics, 5);
   /* Cull distances reject whole assembled primitives, before clipping but
    * after primitive counters and transform feedback consume original outputs.
    * GLSL links clip and cull arrays consecutively in the same two vec4 slots.
    */
   unsigned vertices_per_primitive = state.primitive_kind == IR_PRIMITIVE_POINT ? 1 :
                                    state.primitive_kind == IR_PRIMITIVE_LINE ? 2 : 3;
   for (unsigned c = 0; c < state.cull_distance_count; c++) {
      unsigned component = state.cull_distance_start + c;
      unsigned slot = state.clip_distance_slot + component / 4;
      bool all_negative = true;
      for (unsigned v = 0; v < vertices_per_primitive; v++) {
         float4 output = ir_output_slot(vertices, primitive.ids[v], slot, state);
         float values[4] = {output.x, output.y, output.z, output.w};
         float distance = values[component % 4];
         all_negative &= distance < 0.f;
      }
      if (all_negative) return;
   }
   primitive.provoking = primitive.ids[state.flatshade_first ? 0 : 2];
   if (state.primitive_id_slot)
      primitive.primitive_id = __float_as_uint(ir_output_slot(vertices, primitive.provoking, state.primitive_id_slot - 1, state).x);
   /* Layer is a flat primitive attribute, chosen before clipping. On a
    * nonlayered framebuffer gl_Layer is ignored, including negative values.
    * Out-of-range layered destinations produce no fragments; queries above
    * still count the emitted primitive exactly once.
    */
   if (state.multiview) {
      primitive.layer = state.view_index;
      if (primitive.layer >= state.layers)
         return;
   } else if (state.layered && state.layer_slot) {
      primitive.layer = __float_as_uint(ir_output_slot(vertices, primitive.provoking, state.layer_slot - 1, state).x);
      if (primitive.layer >= state.layers)
         return;
   }
   if (state.viewport_slot) {
      primitive.viewport = __float_as_uint(ir_output_slot(vertices, primitive.provoking, state.viewport_slot - 1, state).x);
      if (primitive.viewport >= IR_MAX_VIEWPORTS)
         return;
   }
   if (cmd.viewports) {
      const ir_viewport_state &viewport = ((const ir_viewport_state *)(arena + cmd.viewports))[primitive.viewport];
      for (unsigned i = 0; i < 3; i++) {
         state.viewport_scale[i] = viewport.scale[i];
         state.viewport_translate[i] = viewport.translate[i];
      }
   }
   primitive.point_size = state.primitive_size;
   if (state.primitive_kind == IR_PRIMITIVE_POINT && state.point_size_slot) {
      float size = ir_output_slot(vertices, primitive.ids[0], state.point_size_slot - 1, state).x;
      state.primitive_size = fminf(fmaxf(size, 1.f), state.point_size_max > 0.f ? state.point_size_max : 8.f);
      primitive.point_size = state.primitive_size;
   }
   /* Mesa's AA point stage expands fixed-size points below2 to diameter2.
    * Shader-written sizes retain their per-vertex radius.
    */
   if (state.primitive_kind == IR_PRIMITIVE_POINT && state.point_smooth && !state.point_size_slot)
      state.primitive_size = fmaxf(state.primitive_size, 2.f);
   if (state.primitive_kind != IR_PRIMITIVE_TRIANGLE) {
      ir_setup_small(original, primitive, vertices, state, error, false, statistics);
      return;
   }

   ir_clip_vertex unclipped[3], polygon[17];
   unsigned edge_mask = cmd.indirect && !cmd.gs_vertices && !cmd.tess_patches ?
      (((const unsigned *)(scratch + cmd.generated))[t * 2] >> 2) & 7u :
      cmd.edge_masks ? ((const unsigned char*)arena)[cmd.edge_masks + t] : 7;
   if (cmd.restart && !cmd.gs_vertices && vertex_state.mode == 9) {
      const unsigned *map = (const unsigned *)(scratch + cmd.restart);
      bool last = assembled + 1 == map[0] || map[1+(assembled+1)*3] != start;
      edge_mask = 0;
      for (unsigned j=0;j<3;j++) {
         unsigned a = indices[first+j], b = indices[first+(j+1)%3];
         if ((a != 0 && b != 0) || (min(a,b)==0 && max(a,b)==1) ||
             (last && min(a,b)==0 && max(a,b)==t+2))
            edge_mask |= 1u << j;
      }
   }
   bool pipeline_clip = false;
   int fast = ir_clip_triangle_unclipped(original, unclipped, vertices, primitive.ids, state, edge_mask);
   unsigned count = fast >= 0 ? (unsigned)fast :
      ir_clip_triangle(original, polygon, vertices, primitive.ids, state, error, edge_mask, &pipeline_clip);
   if (Statistics)
      ir_statistics_add(statistics, 6, count > 2 ? count - 2 : 0);
   for (unsigned k = 1; k + 1 < count; k++) {
      ir_clip_vertex v[3];
      if (fast >= 0) {
         v[0] = unclipped[0]; v[1] = unclipped[1]; v[2] = unclipped[2];
      } else {
         v[0] = polygon[0]; v[1] = polygon[k]; v[2] = polygon[k + 1];
      }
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
      /* Like Mesa's draw cull/unfilled stages, zero area culls as back-facing
       * and selects Gallium's clockwise fill mode (front_ccw is inverted here),
       * so unfilled modes keep its edges. */
      bool front = area && (area > 0) == (state.front_ccw != 0);
      if ((front && (state.cull_face & 1)) || (!front && (state.cull_face & 2)))
         continue;
      unsigned mode = area ? (front ? state.fill_front : state.fill_back) :
                      state.front_ccw ? state.fill_front : state.fill_back;
      if (!area && mode == 0)
         continue;
      tri.denom = (tri.sx[1] - tri.sx[0]) * (tri.sy[2] - tri.sy[0]) -
                  (tri.sy[1] - tri.sy[0]) * (tri.sx[2] - tri.sx[0]);
      if ((state.polygon_offset_mask & (1u << mode)) && tri.denom != 0.f &&
          (state.offset_scale != 0.f || state.offset_units != 0.f)) {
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
      if (mode != 0) {
         primitive.raster_kind = mode == 1 ? IR_PRIMITIVE_LINE : IR_PRIMITIVE_POINT;
         ir_raster_state raster = state;
         raster.primitive_kind = primitive.raster_kind;
         raster.primitive_size = mode == 1 ? state.polygon_line_width : state.polygon_point_size;
         if (mode == 2 && raster.point_smooth) raster.primitive_size = fmaxf(raster.primitive_size,2.f);
         primitive.point_size = raster.primitive_size;
         unsigned polygon_phase = 0;
         bool was_clipped = pipeline_clip;
         primitive.polygon_stipple_reset = was_clipped;
         for (unsigned step=0;step<count;step++) {
            /* Mesa clip emits a fan whose leading vertex is the provoking
             * vertex for last-provoking mode; unfilled preserves that order.
             */
            unsigned edge;
            if (!was_clipped)
               edge = mode == 2 ? step : (step + count - 1) % count;
            else if (mode == 1 && state.flatshade_first)
               edge = count == 3 ? (step + 2) % 3 :
                  step == count - 2 ? count - 1 : step == count - 1 ? count - 2 : step;
            else if (mode == 2 && !state.flatshade_first)
               edge = step == 0 ? 1 : step == 1 ? 0 : step;
            else
               edge = step;
            if (!polygon[edge].edge || !polygon[edge].vertex_edge) continue;
            ir_setup_triangle sub_triangle;
            ir_primitive sub = {}; sub.triangles=&sub_triangle;
            for(unsigned j=0;j<3;j++) sub.ids[j]=primitive.ids[j];
            ir_clip_vertex a=polygon[edge], b=polygon[(edge+1)%count];
            if (mode == 2 && state.point_size_slot) {
               float size = 0.f;
               float weights[3] = {a.weight.x,a.weight.y,a.weight.z};
               for (unsigned j=0;j<3;j++)
                  size += weights[j] * ir_output_slot(vertices,primitive.ids[j],state.point_size_slot-1,state).x;
               raster.primitive_size = fminf(fmaxf(size,1.f),state.point_size_max > 0.f ? state.point_size_max : 8.f);
            }
            float4 ends[3]={a.position,b.position,b.position};
            ir_setup_small(ends,sub,vertices,raster,error,true);
            if (!sub.count) continue;
            ir_setup_triangle boundary=sub.triangles[0];
            boundary.depth_bias = tri.depth_bias;
            primitive.point_size = fmaxf(primitive.point_size, sub.point_size);
            boundary.stipple_phase = polygon_phase;
            if (raster.line_stipple_factor)
               polygon_phase = (polygon_phase + boundary.stipple_length) % (16u * raster.line_stipple_factor);
            for(unsigned j=0;j<3;j++) {
               const float3 &w = j && mode==1 ? b.weight : a.weight;
               boundary.weight[j][0]=w.x;boundary.weight[j][1]=w.y;boundary.weight[j][2]=w.z;
            }
            boundary.top_left = (boundary.top_left & ~IR_SETUP_FRONT) | (front ? IR_SETUP_FRONT : 0);
            if(primitive.count>=cmd.triangle_capacity){atomicOr(error,IR_RASTER_ERROR_CLIP);return;}
            primitive.triangles[primitive.count++]=boundary;
         }
         primitive.stipple_length = polygon_phase;
         return;
      }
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
      /* Cull triangles whose snapped bounds hold no sample, or whose only
       * sample is uncovered (Laine and Karras, 5.1), before any binning.
       * Native/unfilled modes were handled above. Stream output and
       * primitive queries already ran. */
      {
         int minx = min(ix[0], min(ix[1], ix[2]));
         int maxx = max(ix[0], max(ix[1], ix[2]));
         int miny = min(iy[0], min(iy[1], iy[2]));
         int maxy = max(iy[0], max(iy[1], iy[2]));
         /* Signed division truncates to zero; correct it to floor. Validated
          * setup coordinates leave ample headroom for the sample offsets. */
         auto floor256 = [](int value) {
            int q = value / 256;
            return q - (value % 256 < 0);
         };
         bool ms = state.sample_count > 1 && state.multisample;
         unsigned samples = ms ? state.sample_count : 1, inside = 0;
         int sx = 0, sy = 0;
         for (unsigned s = 0; s < samples; s++) {
            float2 pos = ms ? ir_sample_position(s, samples, state) : make_float2(.5f, .5f);
            int ox = (int)(pos.x * 256), oy = (int)(pos.y * 256);
            int x0 = floor256(minx + 255 - ox), x1 = floor256(maxx - ox);
            int y0 = floor256(miny + 255 - oy), y1 = floor256(maxy - oy);
            if (x0 > x1 || y0 > y1)
               continue;
            inside += x0 == x1 && y0 == y1 ? 1 : 2;
            sx = x0 * 256 + ox;
            sy = y0 * 256 + oy;
         }
         if (!inside)
            continue;
         if (inside == 1 && !ir_sample_covered(tri, IR_PRIMITIVE_TRIANGLE, sx, sy))
            continue;
      }
      if (plane.depth_inline && plane.depth && ir_depth_inline(plane, cmd, primitive, tri))
         continue;
      if (primitive.count >= cmd.triangle_capacity) {
         atomicOr(error, IR_RASTER_ERROR_CLIP);
         return;
      }
      primitive.triangles[primitive.count++] = tri;
   }
}

extern "C" __global__ void
ir_setup_kernel(const ir_frame_plane *planes)
{
   const ir_frame_plane &plane = planes[blockIdx.z];
   if (blockIdx.x >= plane.setup_groups) return;
   const ir_epoch_work &job = plane.setup_work[blockIdx.x];
   if (plane.vb_post && !threadIdx.x) *plane.vb_post = 0;
   if (job.command == ~0u) return;
#if IR_PIPELINE_STATISTICS
   if (plane.commands[job.command].statistics)
      ir_setup_execute<true>(planes);
   else
#endif
      ir_setup_execute<false>(planes);
   if (!plane.vb_post) return;
   __syncthreads();
   if (threadIdx.x || *plane.error) return;
   const ir_primitive &primitive = plane.primitives[plane.bins.first];
   const ir_raster_state &state = plane.commands[primitive.command].state;
   /* Capacity-one epoch is a conservative host admission, not an app
    * signature. Actual coverage and primitive existence are proven here. */
   if (!primitive.count || primitive.layer != plane.layer ||
       plane.depth || state.depth_test ||
       state.primitive_kind != IR_PRIMITIVE_TRIANGLE ||
       primitive.raster_kind != IR_PRIMITIVE_TRIANGLE ||
       state.stencil_enable || state.alpha_enable || state.sample_count > 1 ||
       !state.width || !state.height) return;
   const ir_epoch_command &cmd = plane.commands[primitive.command];
   const ir_viewport_state &viewport =
      ((const ir_viewport_state *)(plane.arena + cmd.viewports))[primitive.viewport];
   if (state.scissor_enable && (viewport.minx > 0 || viewport.miny > 0 ||
       viewport.maxx < state.width || viewport.maxy < state.height)) return;
   int xmax = (state.width - 1) * 256 + 128, ymax = (state.height - 1) * 256 + 128;
   /* For a clipped fan, snapping or triangle rejection can invalidate the
    * convex-union assumption. Require all four target corners inside every
    * external half-space. Internal fan edges cancel as opposite equations;
    * unmatched internal edges conservatively narrow the proof (no holes). */
   bool full = true;
   for (unsigned k = 0; k < primitive.count && full; k++) {
      const ir_setup_triangle &tri = primitive.triangles[k];
      for (unsigned e = 0; e < 3 && full; e++) {
         const ir_setup_edge &edge = tri.edges[e];
         bool internal = false;
         for (unsigned j = 0; j < primitive.count && !internal; j++) {
            if (j == k) continue;
            for (unsigned q = 0; q < 3; q++) {
               const ir_setup_edge &other = primitive.triangles[j].edges[q];
               internal |= edge.x == -other.x && edge.y == -other.y &&
                  edge.constant == -other.constant;
            }
         }
         if (internal) continue;
         unsigned inclusive = tri.top_left & (1u << e);
         full &= ir_edge_covered(edge, inclusive, 128, 128) &&
            ir_edge_covered(edge, inclusive, xmax, 128) &&
            ir_edge_covered(edge, inclusive, 128, ymax) &&
            ir_edge_covered(edge, inclusive, xmax, ymax);
      }
   }
   if (full) *plane.vb_post = 1;
}

/* Setup of the listed survivors of ir_vertex_triangles_kernel (grid-stride). */
extern "C" __global__ __launch_bounds__(256) void
ir_setup_list_kernel(const ir_frame_plane *planes)
{
   unsigned n = *planes[0].setup_list_count;
   for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
      ir_setup_execute<false, true>(planes, i);
}

/* One block per command carries a segmented phase through bounded chunks.
 * Resets derive from dense vertex connectivity, including restart and GS holes.
 * Phase is modulo the pattern period, so arbitrarily long strips cannot wrap
 * an integer counter incorrectly. All lanes participate in the shared scan.
 */
extern "C" __global__ void
ir_line_stipple_prefix(const ir_frame_plane *planes)
{
   const ir_frame_plane &plane = planes[blockIdx.z];
   if (blockIdx.x >= plane.setup_groups)
      return;
   const ir_epoch_work &job = plane.setup_work[blockIdx.x];
   const ir_epoch_command &cmd = plane.commands[job.command];
   if (job.first || cmd.clear ||
       (cmd.state.primitive_kind != IR_PRIMITIVE_LINE && cmd.state.fill_front != IR_POLYGON_MODE_LINE && cmd.state.fill_back != IR_POLYGON_MODE_LINE) ||
       !cmd.state.line_stipple_factor)
      return;
   ir_primitive *p = const_cast<ir_primitive *>(plane.primitives) + cmd.first;
   __shared__ unsigned sum[256], reset[256];
   unsigned lane = threadIdx.x, carry = 0;
   ir_indirect *indirect = cmd.indirect && !cmd.gs_vertices ?
      (ir_indirect *)(const_cast<unsigned char *>(plane.arena) + cmd.indirect) : nullptr;
   if (indirect) carry = indirect->stipple_phase;
   unsigned period = cmd.state.line_stipple_factor * 16;
   const ir_vertex_state &vertex = *(const ir_vertex_state *)(plane.arena + cmd.vertex_state);
   bool polygon = cmd.state.primitive_kind == IR_PRIMITIVE_TRIANGLE;
   unsigned count = indirect ? cmd.state.triangle_count : cmd.count;
   for (unsigned base = 0; base < count; base += 256) {
      unsigned t = base + lane;
      bool live = t < count;
      bool restart = cmd.state.line_stipple_reset;
      if (live && polygon) {
         if (p[t].polygon_stipple_reset) restart = true;
         else if (indirect) restart = (((const unsigned *)(plane.scratch + cmd.generated))[t * 2] & 1u) != 0;
         else if (cmd.gs_vertices || cmd.tess_patches) restart = true;
         else restart = !t || p[t].primitive_id != p[t-1].primitive_id ||
            (vertex.mode != 7 && vertex.mode != 8 && vertex.mode != 9);
      } else if (live && indirect)
         restart |= (((const unsigned *)(plane.scratch + cmd.generated))[t * 2] & 2u) != 0;
      else if (live)
         restart |= !t || p[t].ids[0] != p[t-1].ids[1];
      unsigned length = live ? p[t].stipple_length % period : 0;
      sum[lane] = length;
      reset[lane] = live && restart;
      __syncthreads();
      for (unsigned step = 1; step < 256; step *= 2) {
         unsigned previous = lane >= step ? sum[lane-step] : 0;
         unsigned r = lane >= step ? reset[lane-step] : 0;
         unsigned mine = sum[lane], mine_reset = reset[lane];
         __syncthreads();
         if (lane >= step) {
            sum[lane] = (mine_reset ? mine : mine + previous) % period;
            reset[lane] = mine_reset | r;
         }
         __syncthreads();
      }
      unsigned inclusive = (sum[lane] + (reset[lane] ? 0 : carry)) % period;
      if (live) {
         p[t].stipple_phase = (inclusive + period - length) % period;
         if (polygon) {
            for (unsigned j=0;j<p[t].count;j++)
               p[t].triangles[j].stipple_phase = (p[t].triangles[j].stipple_phase + p[t].stipple_phase) % period;
         } else if (p[t].count) p[t].triangles[0].stipple_phase = p[t].stipple_phase;
      }
      unsigned last = min(255u, count - base - 1);
      carry = (sum[last] + (reset[last] ? 0 : carry)) % period;
      __syncthreads();
   }
   if (indirect && !lane) indirect->stipple_phase = carry;
}
