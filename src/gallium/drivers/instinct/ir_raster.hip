enum {
   IR_COLOR_RGBA8 = 0,
   IR_COLOR_BGRA8 = 1,
   IR_COLOR_RGBX8 = 2,
   IR_COLOR_BGRX8 = 3,
   IR_COLOR_B5G6R5 = 4,
};

enum {
   IR_RASTER_ERROR_CLIP = 1,
   IR_RASTER_ERROR_RANGE = 2,
   IR_RASTER_ERROR_INDEX = 4,
   IR_RASTER_ERROR_STATE = 8,
};

enum {
   IR_RASTER_INTERP_SMOOTH = 0,
   IR_RASTER_INTERP_FLAT = 1,
   IR_RASTER_INTERP_LINEAR = 2,
};

struct ir_raster_state {
   unsigned width, height, color_stride, depth_stride;
   unsigned vertex_count, triangle_count, position_slot, color_slot;
   float viewport_scale[3], viewport_translate[3];
   unsigned color_format, color_mask, depth_format, depth_func;
   unsigned depth_test, depth_write, cull_face, front_ccw;
   unsigned flatshade_first, clip_halfz, scissor_enable, depth_output;
   unsigned scissor_minx, scissor_miny, scissor_maxx, scissor_maxy;
   unsigned active_inputs[2];
   unsigned interpolation[64];
};

extern "C" __global__ void
ir_vertex_kernel(const float4 *attrs, float4 *outputs,
                 const unsigned char *const *ubos,
                 const ir_shader_resources *resources, unsigned count,
                 const unsigned *ids, unsigned instance_id, unsigned *error)
{
   unsigned v = blockIdx.x * blockDim.x + threadIdx.x;
   if (v >= count)
      return;

   float4 out[64] = {};
   unsigned vertex_id = ids ? ids[v] : v;
   if (!ir_vs(attrs + (size_t)v * 64, out, ubos, resources, vertex_id, instance_id))
      atomicOr(error, IR_RASTER_ERROR_STATE);

   for (unsigned slot = 0; slot < 64; slot++)
      outputs[(size_t)v * 64 + slot] = out[slot];
}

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
   bool guard_band = !state.depth_format;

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

__device__ bool
ir_edge_covers(long long edge, int ax, int ay, int bx, int by)
{
   return edge > 0 || (edge == 0 && ir_top_left(ax, ay, bx, by));
}

__device__ bool
ir_depth_compare(float a, float b, unsigned func)
{
   switch (func) {
   case 0:
      return false;
   case 1:
      return a < b;
   case 2:
      return a == b;
   case 3:
      return a <= b;
   case 4:
      return a > b;
   case 5:
      return a != b;
   case 6:
      return a >= b;
   case 7:
      return true;
   default:
      return false;
   }
}

__device__ unsigned
ir_depth_bytes(unsigned fmt)
{
   return fmt == 3 ? 2 : fmt == 4 ? 8 : 4;
}

__device__ float
ir_load_depth(const unsigned char *p, unsigned fmt)
{
   if (fmt == 1)
      return __fdiv_rn((float)(*(const unsigned *)p & 0xffffffu), 16777215.f);
   if (fmt == 2 || fmt == 4)
      return *(const float *)p;
   return __fdiv_rn((float)*(const unsigned short *)p, 65535.f);
}

__device__ float
ir_quantize_depth(float z, unsigned fmt)
{
   z = fminf(fmaxf(z, 0.f), 1.f);
   if (fmt == 1)
      return __fdiv_rn((float)__float2uint_rn(z * 16777215.f), 16777215.f);
   if (fmt == 3)
      return __fdiv_rn((float)__float2uint_rn(z * 65535.f), 65535.f);
   return z;
}

__device__ void
ir_store_depth(unsigned char *p, unsigned fmt, float z)
{
   if (fmt == 1) {
      unsigned old = *(unsigned *)p;
      unsigned z24 = __float2uint_rn(z * 16777215.f) & 0xffffffu;
      *(unsigned *)p = (old & 0xff000000u) | z24;
   } else if (fmt == 2 || fmt == 4) {
      *(float *)p = z;
   } else {
      *(unsigned short *)p = (unsigned short)__float2uint_rn(z * 65535.f);
   }
}

__device__ unsigned
ir_unorm8(float x)
{
   return __float2uint_rn(fminf(fmaxf(x, 0.f), 1.f) * 255.f);
}

__device__ unsigned
ir_pack_color(float4 c, unsigned format)
{
   if (format == IR_COLOR_B5G6R5) {
      unsigned r = __float2uint_rn(fminf(fmaxf(c.x, 0.f), 1.f) * 31.f);
      unsigned g = __float2uint_rn(fminf(fmaxf(c.y, 0.f), 1.f) * 63.f);
      unsigned b = __float2uint_rn(fminf(fmaxf(c.z, 0.f), 1.f) * 31.f);
      return (r << 11) | (g << 5) | b;
   }

   unsigned r = ir_unorm8(c.x);
   unsigned g = ir_unorm8(c.y);
   unsigned b = ir_unorm8(c.z);
   unsigned a = ir_unorm8(c.w);
   if (format & 1)
      return b | (g << 8) | (r << 16) | (a << 24);
   return r | (g << 8) | (b << 16) | (a << 24);
}

__device__ unsigned
ir_color_write_mask(unsigned color_mask, unsigned format)
{
   if (format == IR_COLOR_B5G6R5)
      return ((color_mask & 1) ? 0xf800u : 0) |
             ((color_mask & 2) ? 0x07e0u : 0) |
             ((color_mask & 4) ? 0x001fu : 0);

   bool bgra = format & 1;
   unsigned mask = 0;
   if (color_mask & 1)
      mask |= bgra ? 0x00ff0000u : 0x000000ffu;
   if (color_mask & 2)
      mask |= 0x0000ff00u;
   if (color_mask & 4)
      mask |= bgra ? 0x000000ffu : 0x00ff0000u;
   if (color_mask & 8)
      mask |= 0xff000000u;
   return mask;
}

__device__ bool
ir_state_valid(const ir_raster_state &state)
{
   if (state.position_slot >= 64 || state.color_slot >= 64 ||
       state.depth_format > 4 || state.depth_func > 7 ||
       state.color_format > IR_COLOR_B5G6R5 || state.depth_output > 64)
      return false;

   for (unsigned slot = 0; slot < 64; slot++) {
      bool active = state.active_inputs[slot / 32] & (1u << (slot % 32));
      if (active && state.interpolation[slot] > IR_RASTER_INTERP_LINEAR)
         return false;
   }
   return true;
}

extern "C" __global__ void
ir_raster_kernel(const float4 *vertices, const unsigned *indices,
                 const unsigned char *const *ubos,
                 const ir_shader_resources *resources, unsigned char *color,
                 unsigned char *depth, ir_raster_state state, unsigned *error)
{
   unsigned x = blockIdx.x * 16 + threadIdx.x % 16;
   unsigned y = blockIdx.y * 16 + threadIdx.x / 16;
   if (x >= state.width || y >= state.height)
      return;

   if (!ir_state_valid(state)) {
      atomicOr(error, IR_RASTER_ERROR_STATE);
      return;
   }

   if (state.scissor_enable &&
       (x < state.scissor_minx || y < state.scissor_miny ||
        x >= state.scissor_maxx || y >= state.scissor_maxy))
      return;

   if (state.width > 32768 || state.height > 32768) {
      atomicOr(error, IR_RASTER_ERROR_RANGE);
      return;
   }

   /* llvmpipe replaces XY clipping with a viewport scissor for its no-depth
    * guard band.  Preserve its half-pixel rounding, including negative y scale.
    */
   if (!state.depth_format) {
      float half_height = fabsf(state.viewport_scale[1]);
      float x0 = state.viewport_translate[0] - state.viewport_scale[0];
      float y0 = state.viewport_translate[1] - half_height;
      float bounds[4] = {x0 + .499f, y0 + .499f,
                        state.viewport_scale[0] * 2.f + x0 - .501f,
                        half_height * 2.f + y0 - .501f};
      for (unsigned i = 0; i < 4; i++) {
         if (!isfinite(bounds[i])) {
            atomicOr(error, IR_RASTER_ERROR_RANGE);
            return;
         }
         bounds[i] = fminf(fmaxf(bounds[i], -1048576.f), 1048576.f);
      }
      if ((int)x < (int)bounds[0] || (int)y < (int)bounds[1] ||
          (int)x > (int)bounds[2] || (int)y > (int)bounds[3])
         return;
   }

   bool color16 = state.color_format == IR_COLOR_B5G6R5;
   unsigned char *color_ptr = color ?
      color + y * (size_t)state.color_stride + x * (color16 ? 2 : 4) : nullptr;

   unsigned char *depth_ptr = nullptr;
   if (depth && state.depth_format)
      depth_ptr = depth + y * (size_t)state.depth_stride +
                  x * (size_t)ir_depth_bytes(state.depth_format);

   unsigned dst = color_ptr ? (color16 ? *(const unsigned short *)color_ptr :
                                       *(const unsigned *)color_ptr) : 0;
   float dst_z =
       depth_ptr ? ir_load_depth(depth_ptr, state.depth_format) : 1.f;
   bool color_dirty = false;
   bool depth_dirty = false;

   for (unsigned t = 0; t < state.triangle_count; t++) {
      size_t first = (size_t)t * 3;
      unsigned ids[3] = { indices[first], indices[first + 1],
                          indices[first + 2] };
      if (ids[0] >= state.vertex_count || ids[1] >= state.vertex_count ||
          ids[2] >= state.vertex_count) {
         atomicOr(error, IR_RASTER_ERROR_INDEX);
         continue;
      }

      unsigned provoking = ids[state.flatshade_first ? 0 : 2];
      float4 original[3];
      for (unsigned j = 0; j < 3; j++)
         original[j] = vertices[(size_t)ids[j] * 64 + state.position_slot];

      ir_clip_vertex polygon[9];
      unsigned count = ir_clip_triangle(original, polygon, state, error);
      for (unsigned k = 1; k + 1 < count; k++) {
         ir_clip_vertex v[3] = {polygon[0], polygon[k], polygon[k + 1]};
         float4 p[3] = {v[0].position, v[1].position, v[2].position};
         float sx[3], sy[3], sz[3], iw[3];
         int ix[3], iy[3];
         bool out_of_range = false;
         for (unsigned j = 0; j < 3; j++) {
            iw[j] = 1.f / p[j].w;
            sx[j] = p[j].x * iw[j] * state.viewport_scale[0] +
                    state.viewport_translate[0];
            sy[j] = p[j].y * iw[j] * state.viewport_scale[1] +
                    state.viewport_translate[1];
            sz[j] = p[j].z * iw[j] * state.viewport_scale[2] +
                    state.viewport_translate[2];
            if (!isfinite(iw[j]) || !isfinite(sx[j]) ||
                !isfinite(sy[j]) || !isfinite(sz[j]) ||
                fabsf(sx[j]) > 1048576.f || fabsf(sy[j]) > 1048576.f) {
               out_of_range = true;
               break;
            }
            ix[j] = __float2int_rn(sx[j] * 256.f);
            iy[j] = __float2int_rn(sy[j] * 256.f);
         }
         if (out_of_range) {
            atomicOr(error, IR_RASTER_ERROR_RANGE);
            continue;
         }

         long long area = ir_edge(ix[0], iy[0], ix[1], iy[1], ix[2], iy[2]);
         if (!area)
            continue;

         bool front = (area > 0) == (state.front_ccw != 0);
         if ((front && (state.cull_face & 1)) ||
             (!front && (state.cull_face & 2)))
            continue;

         if (area < 0) {
            ir_swap(v[1], v[2]);
            ir_swap(ix[1], ix[2]);
            ir_swap(iy[1], iy[2]);
            ir_swap(sx[1], sx[2]);
            ir_swap(sy[1], sy[2]);
            ir_swap(sz[1], sz[2]);
            ir_swap(iw[1], iw[2]);
         }

         int px = x * 256 + 128;
         int py = y * 256 + 128;
         long long e0 = ir_edge(ix[1], iy[1], ix[2], iy[2], px, py);
         long long e1 = ir_edge(ix[2], iy[2], ix[0], iy[0], px, py);
         long long e2 = ir_edge(ix[0], iy[0], ix[1], iy[1], px, py);
         if (!ir_edge_covers(e0, ix[1], iy[1], ix[2], iy[2]) ||
             !ir_edge_covers(e1, ix[2], iy[2], ix[0], iy[0]) ||
             !ir_edge_covers(e2, ix[0], iy[0], ix[1], iy[1]))
            continue;

         float fx = x + .5f;
         float fy = y + .5f;
         float denom = (sx[1] - sx[0]) * (sy[2] - sy[0]) -
                       (sy[1] - sy[0]) * (sx[2] - sx[0]);
         if (denom == 0.f)
            continue;

         float b0 =
             ((sx[2] - sx[1]) * (fy - sy[1]) - (sy[2] - sy[1]) * (fx - sx[1])) /
             denom;
         float b1 =
             ((sx[0] - sx[2]) * (fy - sy[2]) - (sy[0] - sy[2]) * (fx - sx[2])) /
             denom;
         float b2 = 1.f - b0 - b1;
         float frag_z = b0 * sz[0] + b1 * sz[1] + b2 * sz[2];
         float z = ir_quantize_depth(frag_z, state.depth_format);
         if (!state.depth_output && depth_ptr && state.depth_test &&
             !ir_depth_compare(z, dst_z, state.depth_func))
            continue;

         float reciprocal_w = b0 * iw[0] + b1 * iw[1] + b2 * iw[2];
         if (!isfinite(reciprocal_w) || reciprocal_w <= 0.f) {
            atomicOr(error, IR_RASTER_ERROR_RANGE);
            continue;
         }
         float3 weight = make_float3(
            b0 * iw[0] * v[0].weight.x + b1 * iw[1] * v[1].weight.x +
            b2 * iw[2] * v[2].weight.x,
            b0 * iw[0] * v[0].weight.y + b1 * iw[1] * v[1].weight.y +
            b2 * iw[2] * v[2].weight.y,
            b0 * iw[0] * v[0].weight.z + b1 * iw[1] * v[1].weight.z +
            b2 * iw[2] * v[2].weight.z);
         float4 input[64] = {};
         float4 output[64] = {};
         for (unsigned slot = 0; slot < 64; slot++) {
            if (!(state.active_inputs[slot / 32] & (1u << (slot % 32))))
               continue;

            if (state.interpolation[slot] == IR_RASTER_INTERP_FLAT) {
               input[slot] = vertices[(size_t)provoking * 64 + slot];
               continue;
            }

            float4 a = vertices[(size_t)ids[0] * 64 + slot];
            float4 b = vertices[(size_t)ids[1] * 64 + slot];
            float4 c = vertices[(size_t)ids[2] * 64 + slot];
            float w0 = weight.x, w1 = weight.y, w2 = weight.z;
            if (state.interpolation[slot] == IR_RASTER_INTERP_SMOOTH) {
               w0 /= reciprocal_w;
               w1 /= reciprocal_w;
               w2 /= reciprocal_w;
            } else {
               /* Screen-linear clipping weights are homogeneous weights times
                * the original w divided by the generated vertex w.
                */
               w0 *= original[0].w;
               w1 *= original[1].w;
               w2 *= original[2].w;
            }
            input[slot] = make_float4(
                a.x * w0 + b.x * w1 + c.x * w2, a.y * w0 + b.y * w1 + c.y * w2,
                a.z * w0 + b.z * w1 + c.z * w2, a.w * w0 + b.w * w1 + c.w * w2);
         }
         input[state.position_slot] = make_float4(fx, fy, frag_z, reciprocal_w);

         if (!ir_fs(input, output, ubos, resources, 0, 0))
            continue;

         if (state.depth_output) {
            z = ir_quantize_depth(output[state.depth_output - 1].x,
                                  state.depth_format);
            if (depth_ptr && state.depth_test &&
                !ir_depth_compare(z, dst_z, state.depth_func))
               continue;
         }

         if (color_ptr) {
            unsigned value =
                ir_pack_color(output[state.color_slot], state.color_format);
            unsigned mask =
                ir_color_write_mask(state.color_mask, state.color_format);
            dst = (dst & ~mask) | (value & mask);
            color_dirty = true;
         }
         if (depth_ptr && state.depth_test && state.depth_write) {
            dst_z = z;
            depth_dirty = true;
         }
      }
   }

   if (color_ptr && color_dirty) {
      if (color16)
         *(unsigned short *)color_ptr = dst;
      else {
         if (state.color_format == IR_COLOR_RGBX8 ||
             state.color_format == IR_COLOR_BGRX8)
            dst |= 0xff000000u;
         *(unsigned *)color_ptr = dst;
      }
   }
   if (depth_ptr && depth_dirty)
      ir_store_depth(depth_ptr, state.depth_format, dst_z);
}
