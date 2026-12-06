/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

static __device__ __forceinline__ unsigned
ir_edge_covered(const ir_setup_edge &edge, unsigned inclusive, int x, int y)
{
   long long value = (long long)edge.x * x + (long long)edge.y * y + edge.constant;
   return (value > 0) | ((value == 0) & (inclusive != 0));
}

static __device__ bool
ir_sample_covered(const ir_setup_triangle &tri, unsigned kind, int x, int y)
{
   unsigned inside = 1;
#pragma unroll
   for (unsigned j = 0; j < 3; j++)
      inside &= ir_edge_covered(tri.edges[j], tri.top_left & (1u << j), x, y);
   if (kind)
      inside &= ir_edge_covered(tri.edges[3], tri.top_left & 8u, x, y);
   return inside != 0;
}

static __device__ float3
ir_pixel_barycentric(const ir_setup_triangle &tri, const ir_raster_state &state,
                     unsigned kind, float x, float y)
{
#pragma clang fp contract(off)
   if (kind == IR_PRIMITIVE_POINT)
      return make_float3(1.f, 0.f, 0.f);
   if (kind == IR_PRIMITIVE_LINE) {
      float dx = tri.sx[1] - tri.sx[0], dy = tri.sy[1] - tri.sy[0];
      float b = state.line_smooth || state.line_rectangular ||
                (state.sample_count > 1 && state.multisample) ?
         ((x - tri.sx[0]) * dx + (y - tri.sy[0]) * dy) / (dx * dx + dy * dy) :
         fabsf(dx) >= fabsf(dy) ? (x - tri.sx[0]) / dx : (y - tri.sy[0]) / dy;
      if (state.line_smooth) {
         float length = sqrtf(dx * dx + dy * dy);
         b = (b * length + .5f) / (length + 1.f);
      }
      return make_float3(1.f - b, b, 0.f);
   }
   float a = ((tri.sx[2] - tri.sx[1]) * (y - tri.sy[1]) -
              (tri.sy[2] - tri.sy[1]) * (x - tri.sx[1])) / tri.denom;
   float b = ((tri.sx[0] - tri.sx[2]) * (y - tri.sy[2]) -
              (tri.sy[0] - tri.sy[2]) * (x - tri.sx[2])) / tri.denom;
   return make_float3(a, b, 1.f - a - b);
}

static __device__ float4
ir_interpolation_weights(const ir_setup_triangle &tri, float3 b)
{
#pragma clang fp contract(off)
   return make_float4(
      b.x * tri.iw[0] * tri.weight[0][0] + b.y * tri.iw[1] * tri.weight[1][0] + b.z * tri.iw[2] * tri.weight[2][0],
      b.x * tri.iw[0] * tri.weight[0][1] + b.y * tri.iw[1] * tri.weight[1][1] + b.z * tri.iw[2] * tri.weight[2][1],
      b.x * tri.iw[0] * tri.weight[0][2] + b.y * tri.iw[1] * tri.weight[1][2] + b.z * tri.iw[2] * tri.weight[2][2],
      b.x * tri.iw[0] + b.y * tri.iw[1] + b.z * tri.iw[2]);
}

/* Frontend sample locations are immutable raster state. */
static __device__ float2
ir_sample_position(unsigned sample, unsigned samples, const ir_raster_state &state)
{
#if IR_DYNAMIC_SAMPLE_LOCATIONS
   if (state.sample_locations) {
      const float2 *positions = (const float2 *)state.sample_locations;
      return positions[samples - 1 + sample];
   }
#endif
   /* Preset selection is state, not API policy. Keep the proven GL codegen
    * for the common pattern; other frontends select a device-resident table.
    */
   const float2 positions[] = {
      {.5f,.5f}, {.25f,.25f}, {.75f,.75f},
      {.375f,.125f}, {.875f,.375f}, {.125f,.625f}, {.625f,.875f},
      {.5625f,.3125f}, {.4375f,.6875f}, {.8125f,.5625f}, {.3125f,.1875f},
      {.1875f,.8125f}, {.0625f,.4375f}, {.6875f,.9375f}, {.9375f,.0625f},
   };
   return positions[samples - 1 + sample];
}

/* Keep constant components exact without subtracting potentially huge values. */
static __device__ __forceinline__ float
ir_fragment_component(float a, float b, float c, float w0, float w1, float w2,
                      bool precise)
{
#pragma clang fp contract(off)
   if (__float_as_uint(a) == __float_as_uint(b) &&
       __float_as_uint(a) == __float_as_uint(c))
      return a;
   /* Difference form avoids magnifying barycentric roundoff by a large
    * common attribute offset. Frontends opt in without changing GL results. */
   if (precise)
      return a + (b - a) * w1 + (c - a) * w2;
   return a * w0 + b * w1 + c * w2;
}

/* Constant slot indices let LLVM scalarize each variant's shader inputs. */
static __device__ __forceinline__ float4
ir_fragment_input_slot(unsigned slot,const float4 *vertices, const ir_primitive &primitive,
                  const ir_raster_state &state, const ir_setup_triangle &tri, float3 weight, float4 fragcoord, float4 centroid, bool use_centroid = true)
{
#pragma clang fp contract(off)
   if (primitive.raster_kind == IR_PRIMITIVE_POINT && state.point_quad &&
       (state.sprite_inputs[slot / 32] & (1u << (slot % 32)))) {
      float s = 0.5f + (fragcoord.x - tri.sx[0]) / tri.point_size;
      float t = (fragcoord.y - tri.sy[0]) / tri.point_size;
      return make_float4(s, 0.5f + (state.sprite_upper_left ? t : -t), 0.f, 1.f);
   }
   float reciprocal_w = fragcoord.w;
   if (state.interpolation[slot] == IR_RASTER_INTERP_FLAT)
      return ir_output_slot(vertices, primitive.provoking, slot, state);

   if (use_centroid && state.centroid_inputs[slot / 32] & (1u << (slot % 32))) {
      weight = make_float3(centroid.x, centroid.y, centroid.z);
      reciprocal_w = centroid.w;
   }
   float4 a = ir_output_slot(vertices, primitive.ids[0], slot, state);
   float4 b = ir_output_slot(vertices, primitive.ids[1], slot, state);
   float4 c = ir_output_slot(vertices, primitive.ids[2], slot, state);
   float w0 = weight.x, w1 = weight.y, w2 = weight.z;
   if (state.interpolation[slot] == IR_RASTER_INTERP_SMOOTH) {
      w0 /= reciprocal_w;
      w1 /= reciprocal_w;
      w2 /= reciprocal_w;
   } else {
      w0 *= primitive.original_w[0];
      w1 *= primitive.original_w[1];
      w2 *= primitive.original_w[2];
   }
   bool precise = state.precise_interpolation;
   return make_float4(ir_fragment_component(a.x, b.x, c.x, w0, w1, w2, precise),
                      ir_fragment_component(a.y, b.y, c.y, w0, w1, w2, precise),
                      ir_fragment_component(a.z, b.z, c.z, w0, w1, w2, precise),
                      ir_fragment_component(a.w, b.w, c.w, w0, w1, w2, precise));
}

template <unsigned slot>
static __device__ __forceinline__ float4
ir_fragment_input(const float4 *vertices, const ir_primitive &primitive,
                  const ir_raster_state &state, const ir_setup_triangle &tri, float3 weight, float4 fragcoord, float4 centroid)
{
   return ir_fragment_input_slot(slot, vertices, primitive, state, tri, weight, fragcoord, centroid);
}

struct ir_fragment_interp {
   const float4 *vertices;
   const ir_primitive *primitive;
   const ir_setup_triangle *triangle;
   const ir_raster_state *state;
   float4 fragcoord, centroid;
};

static __device__ float4
ir_fragment_explicit_input(const ir_fragment_interp *interp, unsigned slot,
                           float x, float y, bool centroid)
{
   if (!interp || slot >= IR_RASTER_SLOTS)
      return make_float4(0.f, 0.f, 0.f, 0.f);
   float4 weights = centroid ? interp->centroid : ir_interpolation_weights(
      *interp->triangle, ir_pixel_barycentric(*interp->triangle, *interp->state,
                                            interp->primitive->raster_kind, x, y));
   float4 coord = make_float4(x, y, interp->fragcoord.z, weights.w);
   return ir_fragment_input_slot(slot, interp->vertices, *interp->primitive, *interp->state, *interp->triangle,
      make_float3(weights.x, weights.y, weights.z), coord, weights, false);
}

/* Shared by setup-side kernels and the draw-cull module (whose source is
 * this preamble plus its own kernels). */
/* Opaque to the optimizer: a shaded position enters setup arithmetic as the
 * same rounded values the vertex kernel stores (no cross-stage contraction). */
static __device__ __forceinline__ float4
ir_setup_opaque(float4 v)
{
   asm volatile("" : "+v"(v.x), "+v"(v.y), "+v"(v.z), "+v"(v.w));
   return v;
}

static __device__ __forceinline__ float
ir_cull_clip_distance(float4 p, unsigned plane, unsigned halfz)
{
#pragma clang fp contract(off)
   switch (plane) {
   case 0: return p.w - p.x;
   case 1: return p.w + p.x;
   case 2: return p.w - p.y;
   case 3: return p.w + p.y;
   case 4: return halfz ? p.z : p.w + p.z;
   default: return p.w - p.z;
   }
}

/* Shared by the cull module's classification and ir_vertex_triangles_kernel.
 * scale/translate: viewport 0 as setup applies it. Setup's triangle rejection for one unclipped fill-mode triangle: true only
 * if setup provably produces no triangle and raises no error. */
static __device__ bool
ir_cull_rejects(const float4 p[3], const ir_raster_state &state, const float *scale,
                const float *translate)
{
#pragma clang fp contract(off)
   /* ir_clip_triangle: nonfinite positions return no polygon (keep here,
    * conservatively); with the guard band, x/y planes are not tested. */
   bool guard_band = !state.depth_format && !state.stencil_bytes;
   for (unsigned i = 0; i < 3; i++) {
      if (!isfinite(p[i].x) || !isfinite(p[i].y) || !isfinite(p[i].z) || !isfinite(p[i].w) ||
          !(p[i].w > 0.f))
         return false;
      float gx = p[i].x / p[i].w * scale[0] + translate[0];
      float gy = p[i].y / p[i].w * scale[1] + translate[1];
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
      sx[j] = p[j].x * iw * scale[0] + translate[0];
      sy[j] = p[j].y * iw * scale[1] + translate[1];
      float sz = p[j].z * iw * scale[2] + translate[2];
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

