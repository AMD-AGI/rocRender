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
