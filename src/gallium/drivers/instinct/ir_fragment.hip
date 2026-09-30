/* Keep constant components exact without subtracting potentially huge values. */
static __device__ __forceinline__ float
ir_fragment_component(float a, float b, float c, float w0, float w1, float w2)
{
#pragma clang fp contract(off)
   if (__float_as_uint(a) == __float_as_uint(b) &&
       __float_as_uint(a) == __float_as_uint(c))
      return a;
   return a * w0 + b * w1 + c * w2;
}

/* Constant slot indices let LLVM scalarize each variant's shader inputs. */
template <unsigned slot>
static __device__ __forceinline__ float4
ir_fragment_input(const float4 *vertices, const ir_primitive &primitive,
                  const ir_raster_state &state, float3 weight, float4 fragcoord, float4 centroid)
{
#pragma clang fp contract(off)
   if (state.primitive_kind == IR_PRIMITIVE_POINT && state.point_quad &&
       (state.sprite_inputs[slot / 32] & (1u << (slot % 32)))) {
      const ir_setup_triangle &tri = primitive.triangles[0];
      float s = 0.5f + (fragcoord.x - tri.sx[0]) / primitive.point_size;
      float t = (fragcoord.y - tri.sy[0]) / primitive.point_size;
      return make_float4(s, 0.5f + (state.sprite_upper_left ? t : -t), 0.f, 1.f);
   }
   float reciprocal_w = fragcoord.w;
   if (state.interpolation[slot] == IR_RASTER_INTERP_FLAT)
      return vertices[(size_t)primitive.provoking * IR_RASTER_SLOTS + slot];

   if (state.centroid_inputs[slot / 32] & (1u << (slot % 32))) {
      weight = make_float3(centroid.x, centroid.y, centroid.z);
      reciprocal_w = centroid.w;
   }
   float4 a = vertices[(size_t)primitive.ids[0] * IR_RASTER_SLOTS + slot];
   float4 b = vertices[(size_t)primitive.ids[1] * IR_RASTER_SLOTS + slot];
   float4 c = vertices[(size_t)primitive.ids[2] * IR_RASTER_SLOTS + slot];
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
   return make_float4(ir_fragment_component(a.x, b.x, c.x, w0, w1, w2),
                      ir_fragment_component(a.y, b.y, c.y, w0, w1, w2),
                      ir_fragment_component(a.z, b.z, c.z, w0, w1, w2),
                      ir_fragment_component(a.w, b.w, c.w, w0, w1, w2));
}
