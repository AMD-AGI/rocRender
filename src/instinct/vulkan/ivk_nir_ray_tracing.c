/*
 * Copyright © 2021 Google
 * Copyright © 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "ivk_nir.h"
#include "ivk_acceleration_structure.h"
#include "ir_debug.h"


#include "compiler/spirv/spirv.h"

#include <float.h>
#include <math.h>

nir_def *
ivk_mul_vec3_mat(nir_builder *b, nir_def *vec, nir_def *matrix[], bool translation)
{
   /* Traversal and object-ray queries must agree bit-for-bit on the
    * object-space ray. Leaving the products contractable lets the backend fuse
    * them differently per call site and per surrounding code, moving hit
    * distances by a few ULP between otherwise identical traversals. */
   nir_fp_math_control saved_fp = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;
   nir_def *result_components[3] = {
      nir_channel(b, matrix[0], 3),
      nir_channel(b, matrix[1], 3),
      nir_channel(b, matrix[2], 3),
   };
   for (unsigned i = 0; i < 3; ++i) {
      for (unsigned j = 0; j < 3; ++j) {
         nir_def *v =
            nir_fmul(b, nir_channels(b, vec, 1 << j), nir_channels(b, matrix[i], 1 << j));
         result_components[i] = (translation || j) ? nir_fadd(b, result_components[i], v) : v;
      }
   }
   b->fp_math_ctrl = saved_fp;
   return nir_vec(b, result_components, 3);
}

nir_def *
ivk_load_instance_custom_index(nir_builder *b, nir_def *instance_addr)
{
   nir_def *custom_instance_and_mask = nir_load_global(
      b, 1, 32,
      nir_iadd_imm(b, instance_addr, offsetof(struct ivk_bvh_instance_node, custom_instance_and_mask)));
   return nir_iand_imm(b, custom_instance_and_mask, IVK_INSTANCE_CUSTOM_INDEX_MASK);
}

nir_def *
ivk_load_instance_id(nir_builder *b, nir_def *instance_addr)
{
   return nir_load_global(
      b, 1, 32, nir_iadd_imm(b, instance_addr, offsetof(struct ivk_bvh_instance_node, instance_id)));
}

nir_def *
ivk_load_instance_otw_column(nir_builder *b, nir_def *instance_addr, unsigned column)
{
   nir_def *rows[3];
   for (unsigned r = 0; r < 3; ++r)
      rows[r] = nir_load_global(
         b, 4, 32,
         nir_iadd_imm(b, instance_addr, offsetof(struct ivk_bvh_instance_node, otw_matrix) + r * 16));
   return nir_vec3(b, nir_channel(b, rows[0], column), nir_channel(b, rows[1], column),
                   nir_channel(b, rows[2], column));
}

nir_def *
ivk_load_instance_wto_column(nir_builder *b, nir_def *instance_addr, unsigned column)
{
   nir_def *wto_matrix[3];
   ivk_load_wto_matrix(b, instance_addr, NULL, wto_matrix);
   nir_def *vals[3];
   for (unsigned i = 0; i < 3; ++i)
      vals[i] = nir_channel(b, wto_matrix[i], column);
   return nir_vec(b, vals, 3);
}

/* Bytes loaded at every traversal step (one batch, before any use). */
static unsigned
ivk_node_prefetch_size(void)
{
   return ivk_bvh4() ? IVK_BVH4_NODE_PREFETCH_SIZE : IVK_BVH_NODE_PREFETCH_SIZE;
}

static nir_def *
ivk_load_node_data(nir_builder *b, nir_def *addr, nir_def **node_data, uint32_t offset)
{
   if (offset < ivk_node_prefetch_size() && node_data)
      return node_data[offset / 4];

   return nir_load_global(b, 1, 32, nir_iadd_imm(b, addr, offset));
}

void
ivk_load_wto_matrix(nir_builder *b, nir_def *instance_addr, nir_def **node_data, nir_def **out)
{
   unsigned offset = offsetof(struct ivk_bvh_instance_node, wto_matrix);
   for (unsigned i = 0; i < 3; ++i) {
      unsigned row_offset = offset + i * 16;
      if (!node_data) {
         out[i] = nir_load_global(b, 4, 32, nir_iadd_imm(b, instance_addr, row_offset),
                                 .align_mul = 8);
      } else {
         nir_def *components[4];
         unsigned cached = MIN2(4, (ivk_node_prefetch_size() - row_offset) / 4);
         for (unsigned c = 0; c < cached; c++)
            components[c] = node_data[row_offset / 4 + c];
         if (cached < 4) {
            nir_def *tail = nir_load_global(b, 4 - cached, 32,
                                           nir_iadd_imm(b, instance_addr, row_offset + cached * 4),
                                           .align_mul = 8);
            for (unsigned c = cached; c < 4; c++)
               components[c] = nir_channel(b, tail, c - cached);
         }
         out[i] = nir_vec(b, components, 4);
      }
   }
}

nir_def *
ivk_load_vertex_position(nir_builder *b, nir_def *primitive_addr, uint32_t index)
{
   unsigned offset = index * 3 * sizeof(float);
   return nir_load_global(b, 3, 32, nir_iadd_imm(b, primitive_addr, offset),
                          .align_mul = 8, .align_offset = offset % 8);
}

static nir_def *
ivk_box_inv_dir(nir_builder *b, nir_def *dir, nir_def *inv_dir)
{
   return nir_bcsel(b, nir_feq_imm(b, dir, 0), nir_imm_float(b, FLT_MAX), inv_dir);
}

/* dir == NULL: inv_dir is already ivk_box_inv_dir(). */
static nir_def *
ivk_build_intersect_ray_box(nir_builder *b, nir_def **node_data, nir_def *ray_tmax,
                            nir_def *origin, nir_def *dir, nir_def *inv_dir, bool ordered)
{
   const struct glsl_type *vec2_type = glsl_vector_type(GLSL_TYPE_FLOAT, 2);
   const struct glsl_type *uvec2_type = glsl_vector_type(GLSL_TYPE_UINT, 2);

   nir_variable *distances =
      nir_variable_create(b->shader, nir_var_shader_temp, vec2_type, "distances");
   nir_store_var(b, distances, nir_imm_vec2(b, INFINITY, INFINITY), 0xf);

   nir_variable *child_indices =
      nir_variable_create(b->shader, nir_var_shader_temp, uvec2_type, "child_indices");
   nir_store_var(b, child_indices, nir_imm_ivec2(b, 0xffffffffu, 0xffffffffu), 0xf);

   if (dir)
      inv_dir = ivk_box_inv_dir(b, dir, inv_dir);

   /* Box entry distances and triangle hit distances round differently, so a
    * box can report an entry a few ULP beyond the committed hit of a triangle
    * it contains. Cull against a slightly widened distance: this only visits
    * more boxes, and triangles still compare against the exact tmax. The fmax
    * keeps the bound no tighter than tmax even if a denormal tmax flushes. */
   nir_def *cull_tmax = nir_fmax(b, nir_fmul_imm(b, ray_tmax, 1.0 + 0x1p-20), ray_tmax);

   for (int i = 0; i < 2; i++) {
      const uint32_t child_offset = offsetof(struct ivk_bvh_box_node, children[i]);
      const uint32_t coord_offsets[2] = {
         offsetof(struct ivk_bvh_box_node, bounds[i].min.x),
         offsetof(struct ivk_bvh_box_node, bounds[i].max.x),
      };

      nir_def *child_index = ivk_load_node_data(b, NULL, node_data, child_offset);

      nir_def *node_coords[2] = {
         nir_vec3(b,
            ivk_load_node_data(b, NULL, node_data, coord_offsets[0] + 0),
            ivk_load_node_data(b, NULL, node_data, coord_offsets[0] + 4),
            ivk_load_node_data(b, NULL, node_data, coord_offsets[0] + 8)
         ),
         nir_vec3(b,
            ivk_load_node_data(b, NULL, node_data, coord_offsets[1] + 0),
            ivk_load_node_data(b, NULL, node_data, coord_offsets[1] + 4),
            ivk_load_node_data(b, NULL, node_data, coord_offsets[1] + 8)
         ),
      };

      /* If x of the aabb min is NaN, then this is an inactive aabb.
       * We don't need to care about any other components being NaN as that is UB.
       * https://docs.vulkan.org/spec/latest/chapters/accelstructures.html#acceleration-structure-inactive-prims
       */
      nir_def *min_x = nir_channel(b, node_coords[0], 0);
      nir_def *min_x_is_not_nan =
         nir_inot(b, nir_fneu(b, min_x, min_x)); /* NaN != NaN -> true */

      /* The slab test must stay conservative: a contracted (bound - origin) *
       * inv_dir can shrink the interval and miss boxes a grazing ray's
       * triangle still hits. Evaluate it exactly, like the triangle test. */
      nir_fp_math_control saved_fp = b->fp_math_ctrl;
      b->fp_math_ctrl = nir_fp_exact;
      nir_def *bound0 = nir_fmul(b, nir_fsub(b, node_coords[0], origin), inv_dir);
      nir_def *bound1 = nir_fmul(b, nir_fsub(b, node_coords[1], origin), inv_dir);

      nir_def *tmin =
         nir_fmax(b,
                  nir_fmax(b, nir_fmin(b, nir_channel(b, bound0, 0), nir_channel(b, bound1, 0)),
                           nir_fmin(b, nir_channel(b, bound0, 1), nir_channel(b, bound1, 1))),
                  nir_fmin(b, nir_channel(b, bound0, 2), nir_channel(b, bound1, 2)));

      nir_def *tmax =
         nir_fmin(b,
                  nir_fmin(b, nir_fmax(b, nir_channel(b, bound0, 0), nir_channel(b, bound1, 0)),
                           nir_fmax(b, nir_channel(b, bound0, 1), nir_channel(b, bound1, 1))),
                  nir_fmax(b, nir_channel(b, bound0, 2), nir_channel(b, bound1, 2)));
      b->fp_math_ctrl = saved_fp;

      nir_push_if(b,
                  nir_iand(b, min_x_is_not_nan,
                           nir_iand(b, nir_fge(b, tmax, nir_fmax(b, nir_imm_float(b, 0.0f), tmin)),
                                    nir_flt(b, tmin, cull_tmax))));
      {
         nir_def *new_child_indices[2] = {child_index, child_index};
         nir_store_var(b, child_indices, nir_vec(b, new_child_indices, 2), 1u << i);

         nir_def *new_distances[2] = {tmin, tmin};
         nir_store_var(b, distances, nir_vec(b, new_distances, 2), 1u << i);
      }
      nir_pop_if(b, NULL);
   }

   if (!ordered) {
      /* Any-hit walks: visit order cannot change the answer. Descend the
       * first hit child, push the second. */
      nir_def *ssa_indices = nir_load_var(b, child_indices);
      nir_def *first = nir_channel(b, ssa_indices, 0);
      nir_def *second = nir_channel(b, ssa_indices, 1);
      nir_def *none = nir_ieq_imm(b, first, IVK_BVH_INVALID_NODE);
      return nir_vec2(b, nir_bcsel(b, none, second, first),
                      nir_bcsel(b, none, nir_imm_int(b, IVK_BVH_INVALID_NODE), second));
   }

   nir_def *ssa_distances = nir_load_var(b, distances);
   nir_def *ssa_indices = nir_load_var(b, child_indices);
   nir_push_if(b, nir_flt(b, nir_channel(b, ssa_distances, 1), nir_channel(b, ssa_distances, 0)));
   {
      nir_store_var(b, child_indices,
                    nir_vec2(b, nir_channel(b, ssa_indices, 1), nir_channel(b, ssa_indices, 0)),
                    0b11);
   }
   nir_pop_if(b, NULL);

   return nir_load_var(b, child_indices);
}

static nir_def *
ivk_build_intersect_edge(nir_builder *b, nir_def *v0_x, nir_def *v0_y, nir_def *v1_x, nir_def *v1_y)
{
   /* Test (1 0 0) direction: t = <v1-v0, (1 0 0)> */
   nir_def *t_x = nir_fsub(b, v1_x, v0_x);
   nir_def *test_y = nir_feq_imm(b, t_x, 0.0);
   /* Test (0 1 0) direction: t = <v1-v0, (0 1 0)> */
   nir_def *t_y = nir_fsub(b, v1_y, v0_y);

   return nir_bcsel(b, test_y, nir_flt_imm(b, t_y, 0.0), nir_flt_imm(b, t_x, 0.0));
}

static nir_def *
ivk_build_intersect_vertex(nir_builder *b, nir_def *v0_x, nir_def *v1_x, nir_def *v2_x)
{
   /* Choose n=(1 0 0) to simplify the dot product. */
   nir_def *edge0 = nir_fsub(b, v1_x, v0_x);
   nir_def *edge1 = nir_fsub(b, v2_x, v0_x);
   return nir_iand(b, nir_fle_imm(b, edge0, 0.0), nir_fgt_imm(b, edge1, 0.0));
}

struct ivk_triangle_numerators {
   nir_def *t, *det, *v, *w;
   nir_def *valid;
};

struct ivk_tri_setup {
   nir_def *kx, *ky, *kz, *sx, *sy, *sz;
};

/* The per-ray part of the watertight test, in its exact arithmetic. */
/* inv_dir (optional): 1/dir, exact; its kz component is the scale sz. */
static struct ivk_tri_setup
ivk_build_tri_setup(nir_builder *b, nir_def *dir, nir_def *inv_dir)
{
   nir_fp_math_control saved_fp = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;
   /* Calculate the dimension where the ray direction is largest */
   nir_def *abs_dir = nir_fabs(b, dir);

   nir_def *abs_dirs[3] = {
      nir_channel(b, abs_dir, 0),
      nir_channel(b, abs_dir, 1),
      nir_channel(b, abs_dir, 2),
   };
   /* Find index of greatest value of abs_dir and put that as kz. */
   nir_def *kz = nir_bcsel(
      b, nir_fge(b, abs_dirs[0], abs_dirs[1]),
      nir_bcsel(b, nir_fge(b, abs_dirs[0], abs_dirs[2]), nir_imm_int(b, 0), nir_imm_int(b, 2)),
      nir_bcsel(b, nir_fge(b, abs_dirs[1], abs_dirs[2]), nir_imm_int(b, 1), nir_imm_int(b, 2)));
   nir_def *kx = nir_imod_imm(b, nir_iadd_imm(b, kz, 1), 3);
   nir_def *ky = nir_imod_imm(b, nir_iadd_imm(b, kx, 1), 3);
   nir_def *k_indices[3] = {kx, ky, kz};
   nir_def *k = nir_vec(b, k_indices, 3);

   /* Swap kx and ky dimensions to preserve winding order */
   unsigned swap_xy_swizzle[4] = {1, 0, 2, 3};
   k = nir_bcsel(b, nir_flt_imm(b, nir_vector_extract(b, dir, kz), 0.0f),
                 nir_swizzle(b, k, swap_xy_swizzle, 3), k);

   kx = nir_channel(b, k, 0);
   ky = nir_channel(b, k, 1);
   kz = nir_channel(b, k, 2);

   /* Calculate shear constants */
   nir_def *sz = inv_dir ? nir_vector_extract(b, inv_dir, kz) : nir_frcp(b, nir_vector_extract(b, dir, kz));
   nir_def *sx = nir_fmul(b, nir_vector_extract(b, dir, kx), sz);
   nir_def *sy = nir_fmul(b, nir_vector_extract(b, dir, ky), sz);

   b->fp_math_ctrl = saved_fp;
   return (struct ivk_tri_setup){kx, ky, kz, sx, sy, sz};
}

/* pre == NULL: compute the per-ray setup from dir here. */
static struct ivk_triangle_numerators
ivk_build_intersect_ray_tri(nir_builder *b, nir_def **node_data,
                            nir_def *origin, nir_def *dir, const struct ivk_tri_setup *pre)
{
   nir_fp_math_control saved_fp = b->fp_math_ctrl;
   /* Shared edges must evaluate opposite products identically. Contracting
    * just one product of the difference destroys the watertight edge test. */
   b->fp_math_ctrl = nir_fp_exact;

   const uint32_t coord_offsets[3] = {
      offsetof(struct ivk_bvh_triangle_node, coords[0]),
      offsetof(struct ivk_bvh_triangle_node, coords[1]),
      offsetof(struct ivk_bvh_triangle_node, coords[2]),
   };

   nir_def *node_coords[3] = {
      nir_vec3(b,
         ivk_load_node_data(b, NULL, node_data, coord_offsets[0] + 0),
         ivk_load_node_data(b, NULL, node_data, coord_offsets[0] + 4),
         ivk_load_node_data(b, NULL, node_data, coord_offsets[0] + 8)
      ),
      nir_vec3(b,
         ivk_load_node_data(b, NULL, node_data, coord_offsets[1] + 0),
         ivk_load_node_data(b, NULL, node_data, coord_offsets[1] + 4),
         ivk_load_node_data(b, NULL, node_data, coord_offsets[1] + 8)
      ),
      nir_vec3(b,
         ivk_load_node_data(b, NULL, node_data, coord_offsets[2] + 0),
         ivk_load_node_data(b, NULL, node_data, coord_offsets[2] + 4),
         ivk_load_node_data(b, NULL, node_data, coord_offsets[2] + 8)
      ),
   };

   /* Based on watertight Ray/Triangle intersection from
    * http://jcgt.org/published/0002/01/05/paper.pdf */

   struct ivk_tri_setup setup = pre ? *pre : ivk_build_tri_setup(b, dir, NULL);
   nir_def *kx = setup.kx, *ky = setup.ky, *kz = setup.kz;
   nir_def *sx = setup.sx, *sy = setup.sy, *sz = setup.sz;

   /* Calculate vertices relative to ray origin */
   nir_def *v_a = nir_fsub(b, node_coords[0], origin);
   nir_def *v_b = nir_fsub(b, node_coords[1], origin);
   nir_def *v_c = nir_fsub(b, node_coords[2], origin);

   /* Perform shear and scale */
   nir_def *ax =
      nir_fsub(b, nir_vector_extract(b, v_a, kx), nir_fmul(b, sx, nir_vector_extract(b, v_a, kz)));
   nir_def *ay =
      nir_fsub(b, nir_vector_extract(b, v_a, ky), nir_fmul(b, sy, nir_vector_extract(b, v_a, kz)));
   nir_def *bx =
      nir_fsub(b, nir_vector_extract(b, v_b, kx), nir_fmul(b, sx, nir_vector_extract(b, v_b, kz)));
   nir_def *by =
      nir_fsub(b, nir_vector_extract(b, v_b, ky), nir_fmul(b, sy, nir_vector_extract(b, v_b, kz)));
   nir_def *cx =
      nir_fsub(b, nir_vector_extract(b, v_c, kx), nir_fmul(b, sx, nir_vector_extract(b, v_c, kz)));
   nir_def *cy =
      nir_fsub(b, nir_vector_extract(b, v_c, ky), nir_fmul(b, sy, nir_vector_extract(b, v_c, kz)));

   nir_def *u = nir_fsub(b, nir_fmul(b, cx, by), nir_fmul(b, cy, bx));
   nir_def *v = nir_fsub(b, nir_fmul(b, ax, cy), nir_fmul(b, ay, cx));
   nir_def *w = nir_fsub(b, nir_fmul(b, bx, ay), nir_fmul(b, by, ax));

   /* Perform edge tests. */
   nir_def *cond_back = nir_ior(b, nir_ior(b, nir_flt_imm(b, u, 0.0f), nir_flt_imm(b, v, 0.0f)),
                                    nir_flt_imm(b, w, 0.0f));

   nir_def *cond_front = nir_ior(
      b, nir_ior(b, nir_fgt_imm(b, u, 0.0f), nir_fgt_imm(b, v, 0.0f)), nir_fgt_imm(b, w, 0.0f));

   nir_def *cond = nir_inot(b, nir_iand(b, cond_back, cond_front));

   /* When an edge is hit, we have to ensure that it is not hit twice in case it is shared.
    *
    * Vulkan 1.4.322, Section 40.1.1 Watertightness:
    *
    *    Any set of two triangles with two shared vertices that were specified in the same
    *    winding order in each triangle have a shared edge defined by those vertices.
    *
    * This means we can decide which triangle should intersect by comparing the shared edge
    * to two arbitrary directions because the shared edges are antiparallel. The triangle
    * vertices are transformed so the ray direction is (0 0 1). Therefore it makes sense to
    * choose (1 0 0) and (0 1 0) as reference directions.
    *
    * Hitting edges is extremely rare so an if should be worth.
    */
   nir_def *is_edge_a = nir_feq_imm(b, u, 0.0f);
   nir_def *is_edge_b = nir_feq_imm(b, v, 0.0f);
   nir_def *is_edge_c = nir_feq_imm(b, w, 0.0f);
   nir_def *cond_edge = nir_ior(b, is_edge_a, nir_ior(b, is_edge_b, is_edge_c));
   nir_def *intersect_edge = cond;
   nir_push_if(b, cond_edge);
   {
      nir_def *intersect_edge_a = nir_iand(b, is_edge_a, ivk_build_intersect_edge(b, bx, by, cx, cy));
      nir_def *intersect_edge_b = nir_iand(b, is_edge_b, ivk_build_intersect_edge(b, cx, cy, ax, ay));
      nir_def *intersect_edge_c = nir_iand(b, is_edge_c, ivk_build_intersect_edge(b, ax, ay, bx, by));
      intersect_edge = nir_iand(b, intersect_edge, nir_ior(b, nir_ior(b, intersect_edge_a, intersect_edge_b), intersect_edge_c));

      /* For vertices, special handling is needed to avoid double hits. The spec defines
       * shared vertices as follows (Vulkan 1.4.322, Section 40.1.1 Watertightness):
       *
       *    Any set of two or more triangles where all triangles have one vertex with an
       *    identical position value, that vertex is a shared vertex.
       *
       * Since the no double hit/miss requirement of a shared vertex is only formulated for
       * closed fans
       *
       *    Implementations should not double-hit or miss when a ray intersects a shared edge,
       *    or a shared vertex of a closed fan.
       *
       * it is possible to choose an arbitrary direction n that defines which triangle in the
       * closed fan should intersect the shared vertex with the ray.
       *
       *    All edges that include the above vertex are shared edges.
       *
       * Implies that all triangles have the same winding order. It is therefore sufficiant
       * to choose the triangle where the other vertices are on both sides of a plane
       * perpendicular to n (relying on winding order to get one instead of two triangles
       * that meet said condition).
       */
      nir_def *is_vertex_a = nir_iand(b, is_edge_b, is_edge_c);
      nir_def *is_vertex_b = nir_iand(b, is_edge_a, is_edge_c);
      nir_def *is_vertex_c = nir_iand(b, is_edge_a, is_edge_b);
      nir_def *intersect_vertex_a = nir_iand(b, is_vertex_a, ivk_build_intersect_vertex(b, ax, bx, cx));
      nir_def *intersect_vertex_b = nir_iand(b, is_vertex_b, ivk_build_intersect_vertex(b, bx, cx, ax));
      nir_def *intersect_vertex_c = nir_iand(b, is_vertex_c, ivk_build_intersect_vertex(b, cx, ax, bx));
      nir_def *is_vertex = nir_ior(b, nir_ior(b, is_vertex_a, is_vertex_b), is_vertex_c);
      nir_def *intersect_vertex = nir_ior(b, nir_ior(b, intersect_vertex_a, intersect_vertex_b), intersect_vertex_c);
      intersect_vertex = nir_ior(b, nir_inot(b, is_vertex), intersect_vertex);
      intersect_edge = nir_iand(b, intersect_edge, intersect_vertex);
   }
   nir_pop_if(b, NULL);
   cond = nir_if_phi(b, intersect_edge, cond);

   nir_def *det = nir_fadd(b, u, nir_fadd(b, v, w));

   nir_def *az = nir_fmul(b, sz, nir_vector_extract(b, v_a, kz));
   nir_def *bz = nir_fmul(b, sz, nir_vector_extract(b, v_b, kz));
   nir_def *cz = nir_fmul(b, sz, nir_vector_extract(b, v_c, kz));

   nir_def *t =
      nir_fadd(b, nir_fadd(b, nir_fmul(b, u, az), nir_fmul(b, v, bz)), nir_fmul(b, w, cz));
   /* A negative t/det needs no test of its own: every user divides and
    * requires tmin < t, and tmin is non-negative. */
   nir_def *valid = cond;
   if (ir_debug(IR_DEBUG_RT_TRI_SIGN)) {
      nir_def *t_signed = nir_fmul(b, nir_fsign(b, det), t);
      valid = nir_iand(b, cond, nir_inot(b, nir_flt_imm(b, t_signed, 0.0f)));
   }

   /* Keep numerators in SSA; divide only at their uses, not across result phis. */
   b->fp_math_ctrl = saved_fp;
   return (struct ivk_triangle_numerators){t, det, v, w, valid};
}

static nir_def *
ivk_build_hit_is_opaque(nir_builder *b, nir_def *sbt_offset_and_flags,
                        const struct ivk_ray_flags *ray_flags, nir_def *geometry_id_and_flags)
{
   nir_def *opaque = nir_uge_imm(b, nir_ior(b, geometry_id_and_flags, sbt_offset_and_flags),
                                     IVK_INSTANCE_FORCE_OPAQUE | IVK_INSTANCE_NO_FORCE_NOT_OPAQUE);
   opaque = nir_bcsel(b, ray_flags->force_opaque, nir_imm_true(b), opaque);
   opaque = nir_bcsel(b, ray_flags->force_not_opaque, nir_imm_false(b), opaque);
   return opaque;
}

/* Candidate left to the outer loop of a deferred-callback traversal. */
struct ivk_deferred_hit {
   nir_variable *kind; /* 0 none, 1 triangle, 2 AABB */
   nir_variable *t, *frontface, *node_addr, *primitive_id, *geometry_id_and_flags, *barycentrics;
};

/* Report a triangle candidate: the callback, or, deferring callbacks,
 * the callback for an opaque hit and otherwise leave the node loop with
 * the candidate. */
static void
ivk_report_triangle(nir_builder *b, const struct ivk_ray_traversal_args *args,
                    const struct ivk_ray_flags *ray_flags, struct ivk_triangle_intersection *intersection)
{
   const struct ivk_deferred_hit *deferred = args->deferred;
   if (!deferred) {
      args->triangle_cb(b, intersection, args, ray_flags);
      return;
   }
   /* Opaque hits commit here without any-hit code; others leave. */
   nir_def *opaque = intersection->base.opaque;
   nir_push_if(b, opaque);
   intersection->base.opaque = nir_imm_true(b);
   args->triangle_cb(b, intersection, args, ray_flags);
   intersection->base.opaque = opaque;
   nir_push_else(b, NULL);
   nir_store_var(b, deferred->kind, nir_imm_int(b, 1), 1);
   nir_store_var(b, deferred->t, intersection->t, 1);
   nir_store_var(b, deferred->frontface, intersection->frontface, 1);
   nir_store_var(b, deferred->node_addr, intersection->base.node_addr, 1);
   nir_store_var(b, deferred->primitive_id, intersection->base.primitive_id, 1);
   nir_store_var(b, deferred->geometry_id_and_flags, intersection->base.geometry_id_and_flags, 1);
   nir_store_var(b, deferred->barycentrics, intersection->barycentrics, 3);
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, NULL);
}

static void
ivk_build_triangle_case(nir_builder *b, const struct ivk_ray_traversal_args *args,
                        const struct ivk_ray_flags *ray_flags,
                        const struct ivk_triangle_numerators *result,
                        nir_def *node_addr, nir_def **node_data)
{
   if (!args->triangle_cb)
      return;

   struct ivk_triangle_intersection intersection;
   nir_fp_math_control saved_fp = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;
   intersection.t = nir_bcsel(b, result->valid, nir_fdiv(b, result->t, result->det),
                             nir_imm_float(b, INFINITY));
   b->fp_math_ctrl = saved_fp;

   nir_push_if(b, nir_flt(b, intersection.t, nir_load_deref(b, args->vars.tmax)));
   {
      intersection.frontface = nir_fgt_imm(b, result->det, 0);
      nir_def *switch_ccw = nir_test_mask(b, nir_load_deref(b, args->vars.sbt_offset_and_flags),
                                              IVK_INSTANCE_TRIANGLE_FLIP_FACING);
      intersection.frontface = nir_ixor(b, intersection.frontface, switch_ccw);

      nir_def *not_cull = ray_flags->no_skip_triangles;
      nir_def *not_facing_cull =
         nir_bcsel(b, intersection.frontface, ray_flags->no_cull_front, ray_flags->no_cull_back);

      not_cull =
         nir_iand(b, not_cull,
                  nir_ior(b, not_facing_cull,
                          nir_test_mask(b, nir_load_deref(b, args->vars.sbt_offset_and_flags),
                                        IVK_INSTANCE_TRIANGLE_FACING_CULL_DISABLE)));

      nir_push_if(b, nir_iand(b, nir_flt(b, args->tmin, intersection.t), not_cull));
      {
         intersection.base.node_addr = node_addr;
         intersection.base.primitive_id =
            ivk_load_node_data(b, node_addr, node_data, offsetof(struct ivk_bvh_triangle_node, primitive_id));
         intersection.base.geometry_id_and_flags =
            ivk_load_node_data(b, node_addr, node_data, offsetof(struct ivk_bvh_triangle_node, geometry_id_and_flags));
         intersection.base.opaque =
            ivk_build_hit_is_opaque(b, nir_load_deref(b, args->vars.sbt_offset_and_flags), ray_flags,
                                    intersection.base.geometry_id_and_flags);

         not_cull = nir_bcsel(b, intersection.base.opaque, ray_flags->no_cull_opaque,
                              ray_flags->no_cull_no_opaque);
         nir_push_if(b, not_cull);
         if (args->found) {
            /* Only hit/miss is observable: the first accepted triangle decides.
             * A cooperative walk reports it to the owner at the next round;
             * otherwise leave through the loop's own exit (empty stack, no node). */
            nir_store_deref(b, args->found_now ? args->found_now : args->found, nir_imm_true(b), 1);
            if (!args->found_now) {
               nir_store_deref(b, args->vars.stack_ptr, nir_imm_int(b, 0), 1);
               nir_store_deref(b, args->vars.current_node, nir_imm_int(b, IVK_BVH_INVALID_NODE), 1);
            }
         } else {
            /* Both RT and ray-query callbacks consume finalized barycentrics. */
            b->fp_math_ctrl = nir_fp_exact;
            intersection.barycentrics = nir_vec2(b, nir_fdiv(b, result->v, result->det),
                                                 nir_fdiv(b, result->w, result->det));
            b->fp_math_ctrl = saved_fp;
            ivk_report_triangle(b, args, ray_flags, &intersection);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);
}

static void
ivk_build_aabb_case(nir_builder *b, const struct ivk_ray_traversal_args *args,
                           const struct ivk_ray_flags *ray_flags, nir_def *node_addr,
                           nir_def **node_data)
{
   if (!args->aabb_cb)
      return;

   struct ivk_leaf_intersection intersection;
   intersection.node_addr = node_addr;
   intersection.primitive_id =
      ivk_load_node_data(b, node_addr, node_data, offsetof(struct ivk_bvh_aabb_node, primitive_id));
   intersection.geometry_id_and_flags =
      ivk_load_node_data(b, node_addr, node_data, offsetof(struct ivk_bvh_aabb_node, geometry_id_and_flags));
   intersection.opaque = ivk_build_hit_is_opaque(b, nir_load_deref(b, args->vars.sbt_offset_and_flags),
                                                 ray_flags, intersection.geometry_id_and_flags);

   nir_def *not_cull =
      nir_bcsel(b, intersection.opaque, ray_flags->no_cull_opaque, ray_flags->no_cull_no_opaque);
   not_cull = nir_iand(b, not_cull, ray_flags->no_skip_aabbs);
   nir_push_if(b, not_cull);
   if (args->deferred) {
      nir_store_var(b, args->deferred->kind, nir_imm_int(b, 2), 1);
      nir_store_var(b, args->deferred->node_addr, node_addr, 1);
      nir_store_var(b, args->deferred->primitive_id, intersection.primitive_id, 1);
      nir_store_var(b, args->deferred->geometry_id_and_flags, intersection.geometry_id_and_flags, 1);
      nir_jump(b, nir_jump_break);
   } else {
      args->aabb_cb(b, &intersection, args, ray_flags);
   }
   nir_pop_if(b, NULL);
}

nir_variable *
ivk_rt_create_lds_stack(nir_shader *shader)
{
   return nir_variable_create(shader, nir_var_mem_shared,
      glsl_array_type(glsl_uint_type(), 32 * IVK_RT_WORKGROUP_LANES, 0),
      IVK_RT_LDS_STACK_NAME);
}

static nir_def *
ivk_rt_lds_entries(nir_builder *b, nir_deref_instr *stack)
{
   /* A private marker, replaced by the per-variant budget pass before IO
    * lowering. This is not a run-time array-length query. */
   return nir_deref_implicit_array_length(b, 32, &stack->def);
}

static nir_deref_instr *
ivk_rt_lds_slot(nir_builder *b, nir_deref_instr *stack, nir_def *sp, nir_def *n)
{
   nir_def *slot = nir_umod(b, sp, n);
   /* Slots are strided by the workgroup's invocations, as ivk_rt_specialize_lds defines them (lane + i * lanes).
    * Traversals are also built in stage shaders that are later inlined into the megakernel, so the stride is the
    * workgroup-size system value, which becomes the megakernel's constant size when lowered. */
   nir_def *size = nir_load_workgroup_size(b);
   nir_def *lanes = nir_imul(b, nir_imul(b, nir_channel(b, size, 0), nir_channel(b, size, 1)), nir_channel(b, size, 2));
   nir_def *index = nir_iadd(b, nir_imul(b, slot, lanes),
                            nir_load_local_invocation_index(b));
   return nir_build_deref_array(b, stack, index);
}

/* Invariant: [max(0, sp-N), sp) is in LDS at i mod N; everything
 * older is in scratch[i]. Push evicts sp-N before overwriting its slot.
 * Pop reads sp-1 before refilling that same slot with sp-1-N. Thus every
 * operation preserves the invariant, including alternating pushes/pops,
 * without changing logical indices, BLAS markers, order, or the 128-entry
 * scratch definition. Shallow push/pop needs only one LDS store/load.
 * Slots are lane-interleaved dwords and owned by one invocation: no barrier.
 */
static void
ivk_build_push_stack(nir_builder *b, const struct ivk_ray_traversal_args *args, nir_def *node)
{
   nir_def *sp = nir_load_deref(b, args->vars.stack_ptr);
   if (args->vars.lds_stack) {
      nir_def *n = ivk_rt_lds_entries(b, args->vars.lds_stack);
      nir_push_if(b, nir_ine(b, n, nir_imm_int(b, 0)));
      nir_deref_instr *slot = ivk_rt_lds_slot(b, args->vars.lds_stack, sp, n);
      nir_push_if(b, nir_uge(b, sp, n));
      nir_def *old = nir_isub(b, sp, n);
      nir_store_deref(b, nir_build_deref_array(b, args->vars.stack, old),
                      nir_load_deref(b, slot), 1);
      nir_pop_if(b, NULL);
      nir_store_deref(b, slot, node, 1);
      nir_push_else(b, NULL);
   }
   nir_store_deref(b, nir_build_deref_array(b, args->vars.stack, sp), node, 1);
   if (args->vars.lds_stack)
      nir_pop_if(b, NULL);
   nir_store_deref(b, args->vars.stack_ptr, nir_iadd_imm(b, sp, 1), 1);
}

static nir_def *
ivk_build_pop_stack(nir_builder *b, const struct ivk_ray_traversal_args *args)
{
   nir_def *sp = nir_iadd_imm(b, nir_load_deref(b, args->vars.stack_ptr), -1);
   nir_store_deref(b, args->vars.stack_ptr, sp, 1);
   if (!args->vars.lds_stack)
      return nir_load_deref(b, nir_build_deref_array(b, args->vars.stack, sp));
   nir_def *n = ivk_rt_lds_entries(b, args->vars.lds_stack);
   nir_push_if(b, nir_ine(b, n, nir_imm_int(b, 0)));
   nir_deref_instr *slot = ivk_rt_lds_slot(b, args->vars.lds_stack, sp, n);
   /* The slot is in bounds and dword aligned (sp mod n < n): a plain LDS
    * read, without the generic shared-memory checks and their exec branches. */
   nir_def *node = nir_load_deref_with_access(b, slot, ir_debug(IR_DEBUG_RT_LDS_CHECKED) ? 0 : ACCESS_IN_BOUNDS);
   nir_push_if(b, nir_uge(b, sp, n));
   nir_def *old = nir_isub(b, sp, n);
   nir_store_deref(b, slot,
      nir_load_deref(b, nir_build_deref_array(b, args->vars.stack, old)), 1);
   nir_pop_if(b, NULL);
   nir_push_else(b, NULL);
   nir_def *scratch = nir_load_deref(b, nir_build_deref_array(b, args->vars.stack, sp));
   nir_pop_if(b, NULL);
   return nir_if_phi(b, node, scratch);
}

struct ivk_ray_setup_vars {
   nir_variable *inv_dir, *k, *s;
};

/* A TLAS holds no triangles: leaving a BLAS restores only the box setup, and
 * the next instance entry recomputes the triangle setup before any use. */
static void
ivk_store_ray_setup(nir_builder *b, const struct ivk_ray_setup_vars *h, nir_def *dir, nir_def *inv_dir,
                    bool triangles)
{
   if (!h->inv_dir)
      return;
   nir_store_var(b, h->inv_dir, ivk_box_inv_dir(b, dir, inv_dir), 0x7);
   if (!triangles)
      return;
   struct ivk_tri_setup t = ivk_build_tri_setup(b, dir, ir_debug(IR_DEBUG_RT_TLAS_RECIP) ? NULL : inv_dir);
   nir_store_var(b, h->k, nir_vec3(b, t.kx, t.ky, t.kz), 0x7);
   nir_store_var(b, h->s, nir_vec3(b, t.sx, t.sy, t.sz), 0x7);
}

void
ivk_rt_stat_add(nir_builder *b, nir_deref_instr *counter, nir_def *value)
{
   if (counter)
      nir_store_deref(b, counter, nir_iadd(b, nir_load_deref(b, counter), value), 1);
}

/* Pending entry at logical index i of this lane's stack (see the push/pop
 * invariant above: [max(0, sp-N), sp) is in LDS, older entries in scratch). */
static nir_def *
ivk_build_read_stack(nir_builder *b, const struct ivk_ray_traversal_args *args, nir_def *sp, nir_def *i)
{
   if (!args->vars.lds_stack)
      return nir_load_deref(b, nir_build_deref_array(b, args->vars.stack, i));
   nir_def *n = ivk_rt_lds_entries(b, args->vars.lds_stack);
   nir_push_if(b, nir_iand(b, nir_ine_imm(b, n, 0), nir_ige(b, i, nir_isub(b, sp, n))));
   nir_def *lds = nir_load_deref(b, ivk_rt_lds_slot(b, args->vars.lds_stack, i, n));
   nir_push_else(b, NULL);
   nir_def *scratch = nir_load_deref(b, nir_build_deref_array(b, args->vars.stack, i));
   nir_pop_if(b, NULL);
   return nir_if_phi(b, lds, scratch);
}

static nir_def *
ivk_ballot64(nir_builder *b, nir_def *cond)
{
   return nir_pack_64_2x32(b, nir_ballot(b, 2, 32, cond));
}

static nir_def *
ivk_popcount64(nir_builder *b, nir_def *m)
{
   return nir_iadd(b, nir_bit_count(b, nir_unpack_64_2x32_split_x(b, m)),
                   nir_bit_count(b, nir_unpack_64_2x32_split_y(b, m)));
}

static nir_def *
ivk_lsb64(nir_builder *b, nir_def *m)
{
   nir_def *lo = nir_unpack_64_2x32_split_x(b, m);
   return nir_bcsel(b, nir_ine_imm(b, lo, 0), nir_find_lsb(b, lo),
                    nir_iadd_imm(b, nir_find_lsb(b, nir_unpack_64_2x32_split_y(b, m)), 32));
}

/* Position of the r-th (from 0) set bit of m; r < popcount(m). */
static nir_def *
ivk_nth_bit64(nir_builder *b, nir_def *m, nir_def *r)
{
   nir_def *pos = nir_imm_int(b, 0);
   for (unsigned w = 32; w; w >>= 1) {
      nir_def *c = ivk_popcount64(b, nir_iand_imm(b, m, (UINT64_C(1) << w) - 1));
      nir_def *skip = nir_uge(b, r, c);
      r = nir_bcsel(b, skip, nir_isub(b, r, c), r);
      m = nir_bcsel(b, skip, nir_ushr_imm(b, m, w), m);
      pos = nir_bcsel(b, skip, nir_iadd_imm(b, pos, w), pos);
   }
   return pos;
}

static nir_def *
ivk_shfl(nir_builder *b, nir_def *v, nir_def *lane)
{
   if (v->bit_size == 1)
      return nir_ine_imm(b, nir_shuffle(b, nir_b2i32(b, v), lane), 0);
   if (v->bit_size == 64)
      return nir_pack_64_2x32(b, nir_shuffle(b, nir_unpack_64_2x32(b, v), lane));
   return nir_shuffle(b, v, lane);
}

/* Wave-cooperative any-hit walk (args->cooperative), after RTPT's phase B.
 * Each lane works on one context: its own ray, or a BLAS subtree of another
 * lane's ray (owner) with bit copies of that instance-local ray and of the
 * owner's tmin/tmax. In a BLAS, [stack_base, blo) are entries given away.
 * Every iteration starts with a round in which all lanes that entered the
 * walk take part (the loop ends only when the whole wave is idle):
 *  - an accepted triangle of the last step decides its owner's ray
 *    (wave-uniform mask) and every context of a decided ray stops;
 *  - each idle lane is paired with a lane holding spare BLAS entries and
 *    takes its bottom (oldest, typically largest) pending one.
 * The answer is order independent: the pruning bound (tmax) never moves in an
 * any-hit walk, so the union of all contexts visits exactly the boxes and
 * triangles the serial walk would visit until the first acceptance.
 * An AABB candidate whose intersection shader may run is not tested: the
 * shader must run as its owner's invocation, so once the wave is idle the
 * owners of such rays (if still undecided) walk again alone ("serial", never
 * a donor) and call it themselves; each intersection runs once. */
struct ivk_coop_walk {
   nir_variable *blo, *owner, *serial, *occluded, *redo, *found_now, *redo_now, *tmin, *tmax;
   /* the lane's own ray (args->tmin is reloaded per iteration) */
   nir_def *own_tmin;
   nir_deref_instr *own_tmax;
   const struct ivk_ray_setup_vars *hoist;
};

static void
ivk_coop_aabb(nir_builder *b, struct ivk_leaf_intersection *intersection,
              const struct ivk_ray_traversal_args *args, const struct ivk_ray_flags *ray_flags)
{
   nir_push_if(b, nir_load_deref(b, args->coop_serial));
   args->coop_aabb_cb(b, intersection, args, ray_flags);
   /* an acceptance decides the ray at the next round */
   nir_store_deref(b, args->found_now, nir_load_deref(b, args->found), 1);
   nir_push_else(b, NULL);
   nir_store_deref(b, args->redo_now, nir_imm_true(b), 1);
   nir_pop_if(b, NULL);
}

static void
ivk_coop_init(nir_builder *b, struct ivk_ray_traversal_args *args, struct ivk_coop_walk *cw)
{
   nir_function_impl *impl = b->impl;
   cw->blo = nir_local_variable_create(impl, glsl_int_type(), "coop blo");
   cw->owner = nir_local_variable_create(impl, glsl_uint_type(), "coop owner");
   cw->serial = nir_local_variable_create(impl, glsl_bool_type(), "coop serial");
   cw->occluded = nir_local_variable_create(impl, glsl_uint64_t_type(), "coop decided");
   cw->redo = nir_local_variable_create(impl, glsl_uint64_t_type(), "coop redo");
   cw->found_now = nir_local_variable_create(impl, glsl_bool_type(), "coop found");
   cw->redo_now = nir_local_variable_create(impl, glsl_bool_type(), "coop deferred");
   cw->tmin = nir_local_variable_create(impl, glsl_float_type(), "coop tmin");
   cw->tmax = nir_local_variable_create(impl, glsl_float_type(), "coop tmax");
   nir_store_var(b, cw->blo, nir_imm_int(b, 0), 1);
   nir_store_var(b, cw->owner, nir_load_subgroup_invocation(b), 1);
   nir_store_var(b, cw->serial, nir_imm_false(b), 1);
   nir_store_var(b, cw->occluded, nir_imm_int64(b, 0), 1);
   nir_store_var(b, cw->redo, nir_imm_int64(b, 0), 1);
   nir_store_var(b, cw->found_now, nir_imm_false(b), 1);
   nir_store_var(b, cw->redo_now, nir_imm_false(b), 1);
   nir_store_var(b, cw->tmin, args->tmin, 1);
   nir_store_var(b, cw->tmax, nir_load_deref(b, args->vars.tmax), 1);
   cw->own_tmin = args->tmin;
   cw->own_tmax = args->vars.tmax;
   args->vars.tmax = nir_build_deref_var(b, cw->tmax);
   args->found_now = nir_build_deref_var(b, cw->found_now);
   args->redo_now = nir_build_deref_var(b, cw->redo_now);
   args->coop_serial = nir_build_deref_var(b, cw->serial);
   if (args->aabb_cb) {
      args->coop_aabb_cb = args->aabb_cb;
      args->aabb_cb = ivk_coop_aabb;
   }
}

/* The lane holds work: a node, pending BLAS entries, or pending TLAS entries. */
static nir_def *
ivk_coop_busy(nir_builder *b, const struct ivk_ray_traversal_args *args, struct ivk_coop_walk *cw)
{
   const struct ivk_ray_traversal_vars *v = &args->vars;
   nir_def *sp = nir_load_deref(b, v->stack_ptr);
   nir_def *base = nir_load_deref(b, v->stack_base);
   nir_def *in_blas = nir_ige_imm(b, base, 0);
   nir_def *pending = nir_bcsel(b, in_blas,
                                nir_ior(b, nir_ilt(b, nir_load_var(b, cw->blo), sp), nir_igt_imm(b, base, 0)),
                                nir_igt_imm(b, sp, 0));
   return nir_ior(b, nir_ine_imm(b, nir_load_deref(b, v->current_node), IVK_BVH_INVALID_NODE), pending);
}

/* Emits the round at the top of an iteration; breaks the loop when the wave
 * is idle with no ray to walk again, and returns whether this lane has a node
 * step to do. */
static nir_def *
ivk_coop_round(nir_builder *b, const struct ivk_ray_traversal_args *args, struct ivk_coop_walk *cw)
{
   const struct ivk_ray_traversal_vars *v = &args->vars;
   nir_def *lane = nir_load_subgroup_invocation(b);

   /* 1. Accepted triangles of the last step decide their owners' rays;
    *    deferred AABB candidates send their owners to the serial walk. */
   nir_variable *flag_vars[2] = {cw->found_now, cw->redo_now};
   nir_variable *mask_vars[2] = {cw->occluded, cw->redo};
   for (unsigned f = 0; f < (args->coop_aabb_cb ? 2 : 1); f++) {
      nir_def *hm = ivk_ballot64(b, nir_load_var(b, flag_vars[f]));
      nir_push_if(b, nir_ine_imm(b, hm, 0));
      {
         nir_variable *pend = nir_local_variable_create(b->impl, glsl_uint64_t_type(), "coop pending");
         nir_store_var(b, pend, hm, 1);
         nir_push_loop(b);
         {
            nir_def *m = nir_load_var(b, pend);
            nir_break_if(b, nir_ieq_imm(b, m, 0));
            nir_def *o = nir_read_invocation(b, nir_load_var(b, cw->owner), ivk_lsb64(b, m));
            nir_store_var(b, mask_vars[f],
                          nir_ior(b, nir_load_var(b, mask_vars[f]), nir_ishl(b, nir_imm_int64(b, 1), o)), 1);
            nir_store_var(b, pend, nir_iand(b, m, nir_iadd_imm(b, m, -1)), 1);
         }
         nir_pop_loop(b, NULL);
      }
      nir_pop_if(b, NULL);
      nir_store_var(b, flag_vars[f], nir_imm_false(b), 1);
   }

   /* 2. Contexts of decided rays stop. */
   nir_push_if(b, nir_ine_imm(b, nir_iand_imm(b, nir_ushr(b, nir_load_var(b, cw->occluded),
                                                         nir_load_var(b, cw->owner)), 1), 0));
   {
      nir_store_deref(b, v->current_node, nir_imm_int(b, IVK_BVH_INVALID_NODE), 1);
      nir_store_deref(b, v->stack_ptr, nir_imm_int(b, 0), 1);
      nir_store_deref(b, v->stack_base, nir_imm_int(b, 0), 1);
      nir_store_var(b, cw->blo, nir_imm_int(b, 0), 1);
   }
   nir_pop_if(b, NULL);

   /* 3. Idle wave: undecided rays with deferred AABBs walk again alone. */
   if (args->coop_aabb_cb) {
      nir_push_if(b, nir_ieq_imm(b, ivk_ballot64(b, ivk_coop_busy(b, args, cw)), 0));
      {
         nir_def *rm = nir_iand(b, nir_load_var(b, cw->redo), nir_inot(b, nir_load_var(b, cw->occluded)));
         nir_break_if(b, nir_ieq_imm(b, rm, 0));
         nir_store_var(b, cw->redo, nir_imm_int64(b, 0), 1);
         nir_push_if(b, nir_ine_imm(b, nir_iand_imm(b, nir_ushr(b, rm, lane), 1), 0));
         {
            nir_store_var(b, cw->serial, nir_imm_true(b), 1);
            nir_store_var(b, cw->owner, lane, 1);
            nir_store_var(b, cw->blo, nir_imm_int(b, 0), 1);
            nir_store_var(b, cw->tmin, cw->own_tmin, 1);
            nir_store_var(b, cw->tmax, nir_load_deref(b, cw->own_tmax), 1);
            nir_store_deref(b, v->current_node, nir_imm_int(b, ivk_bvh_root_node()), 1);
            nir_store_deref(b, v->stack_ptr, nir_imm_int(b, 0), 1);
            nir_store_deref(b, v->stack_base, nir_imm_int(b, -1), 1);
            nir_store_deref(b, v->bvh_base, args->root_bvh_base, 1);
            nir_store_deref(b, v->origin, args->origin, 7);
            nir_store_deref(b, v->dir, args->dir, 7);
            nir_def *inv_dir = nir_fdiv(b, nir_imm_vec3(b, 1.0, 1.0, 1.0), args->dir);
            nir_store_deref(b, v->inv_dir, inv_dir, 7);
            ivk_store_ray_setup(b, cw->hoist, args->dir, inv_dir, false);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);
   }

   /* 4. Pair idle lanes with lanes holding spare BLAS entries. */
   nir_def *busy = ivk_coop_busy(b, args, cw);
   nir_break_if(b, nir_ieq_imm(b, ivk_ballot64(b, busy), 0));
   nir_def *sp = nir_load_deref(b, v->stack_ptr);
   nir_def *blo = nir_load_var(b, cw->blo);
   nir_def *has_node = nir_ine_imm(b, nir_load_deref(b, v->current_node), IVK_BVH_INVALID_NODE);
   /* A donor keeps work: one entry if it is on a node, two otherwise. */
   nir_def *donor = nir_iand(b, nir_iand(b, nir_ige_imm(b, nir_load_deref(b, v->stack_base), 0),
                                         nir_inot(b, nir_load_var(b, cw->serial))),
                             nir_ige(b, nir_isub(b, sp, blo),
                                     nir_bcsel(b, has_node, nir_imm_int(b, 1), nir_imm_int(b, 2))));
   nir_def *im = ivk_ballot64(b, nir_inot(b, busy));
   nir_def *dm = ivk_ballot64(b, donor);
   nir_push_if(b, nir_iand(b, nir_ine_imm(b, im, 0), nir_ine_imm(b, dm, 0)));
   nir_def *take;
   {
      nir_def *lt = nir_iadd_imm(b, nir_ishl(b, nir_imm_int64(b, 1), lane), -1);
      nir_def *r = ivk_popcount64(b, nir_iand(b, im, lt));
      nir_def *q = ivk_popcount64(b, nir_iand(b, dm, lt));
      nir_def *give = nir_iand(b, donor, nir_ult(b, q, ivk_popcount64(b, im)));
      take = nir_iand(b, nir_inot(b, busy), nir_ult(b, r, ivk_popcount64(b, dm)));
      nir_def *src = ivk_nth_bit64(b, dm, r);

      nir_push_if(b, give);
      nir_def *entry = ivk_build_read_stack(b, args, sp, blo);
      nir_store_var(b, cw->blo, nir_iadd_imm(b, blo, 1), 1);
      nir_push_else(b, NULL);
      nir_def *no_entry = nir_imm_int(b, IVK_BVH_INVALID_NODE);
      nir_pop_if(b, NULL);
      entry = nir_if_phi(b, entry, no_entry);

      nir_def *g_entry = ivk_shfl(b, entry, src);
      nir_def *g_owner = ivk_shfl(b, nir_load_var(b, cw->owner), src);
      nir_def *g_origin = ivk_shfl(b, nir_load_deref(b, v->origin), src);
      nir_def *g_dir = ivk_shfl(b, nir_load_deref(b, v->dir), src);
      nir_def *g_bvh = ivk_shfl(b, nir_load_deref(b, v->bvh_base), src);
      nir_def *g_sbt = ivk_shfl(b, nir_load_deref(b, v->sbt_offset_and_flags), src);
      nir_def *g_tmin = ivk_shfl(b, nir_load_var(b, cw->tmin), src);
      nir_def *g_tmax = ivk_shfl(b, nir_load_var(b, cw->tmax), src);

      nir_push_if(b, take);
      {
         /* stack_base 0: the context ends with this BLAS subtree. */
         nir_store_deref(b, v->current_node, g_entry, 1);
         nir_store_deref(b, v->stack_ptr, nir_imm_int(b, 0), 1);
         nir_store_deref(b, v->stack_base, nir_imm_int(b, 0), 1);
         nir_store_var(b, cw->blo, nir_imm_int(b, 0), 1);
         nir_store_var(b, cw->owner, g_owner, 1);
         nir_store_var(b, cw->tmin, g_tmin, 1);
         nir_store_var(b, cw->tmax, g_tmax, 1);
         nir_store_deref(b, v->origin, g_origin, 7);
         nir_store_deref(b, v->dir, g_dir, 7);
         /* the instance entry computes it the same way */
         nir_def *inv_dir = nir_fdiv(b, nir_imm_vec3(b, 1.0, 1.0, 1.0), g_dir);
         nir_store_deref(b, v->inv_dir, inv_dir, 7);
         ivk_store_ray_setup(b, cw->hoist, g_dir, inv_dir, true);
         nir_store_deref(b, v->bvh_base, g_bvh, 1);
         nir_store_deref(b, v->sbt_offset_and_flags, g_sbt, 1);
      }
      nir_pop_if(b, NULL);
   }
   nir_push_else(b, NULL);
   nir_def *no_take = nir_imm_false(b);
   nir_pop_if(b, NULL);
   take = nir_if_phi(b, take, no_take);
   return nir_ior(b, busy, take);
}

void
ivk_rt_outline_marker(nir_builder *b, bool end)
{
   nir_barrier(b, .execution_scope = SCOPE_NONE, .memory_scope = SCOPE_NONE, .memory_semantics = 0,
               .memory_modes = end ? nir_var_mem_task_payload : nir_var_mem_push_const);
}

/* ---- 4-wide nodes (struct ivk_bvh4_node) ---- */

static void
ivk_cmp_swap(nir_builder *b, nir_def **key, nir_def **ref, unsigned i, unsigned j)
{
   nir_def *swap = nir_flt(b, key[j], key[i]);
   nir_def *ki = key[i], *ri = ref[i];
   key[i] = nir_bcsel(b, swap, key[j], ki);
   ref[i] = nir_bcsel(b, swap, ref[j], ri);
   key[j] = nir_bcsel(b, swap, ki, key[j]);
   ref[j] = nir_bcsel(b, swap, ri, ref[j]);
}

/* Slab test of the four children, bit-identical per child to
 * ivk_build_intersect_ray_box (the per-axis products run on child pairs, so
 * they can issue as packed FP32). refs[] returns the intersected children
 * nearest first, then IVK_BVH_INVALID_NODE. dir == NULL: inv_dir is already
 * ivk_box_inv_dir(). */
/* Stable partition step on validity only: a valid ref moves ahead of an
 * invalid one (lane-mask logic plus two selects, no float compare). */
static void
ivk_valid_swap(nir_builder *b, nir_def **valid, nir_def **ref, unsigned i, unsigned j)
{
   nir_def *swap = nir_iand(b, nir_inot(b, valid[i]), valid[j]);
   nir_def *ri = ref[i];
   ref[i] = nir_bcsel(b, swap, ref[j], ri);
   ref[j] = nir_bcsel(b, swap, ri, ref[j]);
   nir_def *vi = valid[i];
   valid[i] = nir_ior(b, vi, valid[j]);
   valid[j] = nir_iand(b, vi, valid[j]);
}

static void
ivk_build_intersect_ray_box4(nir_builder *b, nir_def **node_data, nir_def *ray_tmax,
                             nir_def *origin, nir_def *dir, nir_def *inv_dir, nir_def **refs,
                             bool ordered)
{
   if (dir)
      inv_dir = ivk_box_inv_dir(b, dir, inv_dir);
   nir_def *cull_tmax = nir_fmax(b, nir_fmul_imm(b, ray_tmax, 1.0 + 0x1p-20), ray_tmax);
   nir_def *key[4], *valid[4];
   for (unsigned pair = 0; pair < 2; pair++) {
      nir_fp_math_control saved_fp = b->fp_math_ctrl;
      b->fp_math_ctrl = nir_fp_exact;
      nir_def *near[3], *far[3];
      for (unsigned c = 0; c < 3; c++) {
         nir_def *o = nir_channel(b, origin, c);
         nir_def *inv = nir_channel(b, inv_dir, c);
         nir_def *o2 = nir_vec2(b, o, o), *inv2 = nir_vec2(b, inv, inv);
         nir_def *lo = nir_vec2(b, node_data[c * 4 + pair * 2], node_data[c * 4 + pair * 2 + 1]);
         nir_def *hi = nir_vec2(b, node_data[12 + c * 4 + pair * 2], node_data[12 + c * 4 + pair * 2 + 1]);
         nir_def *t0 = nir_fmul(b, nir_fsub(b, lo, o2), inv2);
         nir_def *t1 = nir_fmul(b, nir_fsub(b, hi, o2), inv2);
         near[c] = nir_fmin(b, t0, t1);
         far[c] = nir_fmax(b, t0, t1);
      }
      nir_def *tmin = nir_fmax(b, nir_fmax(b, near[0], near[1]), near[2]);
      nir_def *tmax = nir_fmin(b, nir_fmin(b, far[0], far[1]), far[2]);
      b->fp_math_ctrl = saved_fp;
      for (unsigned k = 0; k < 2; k++) {
         unsigned i = pair * 2 + k;
         nir_def *t_near = nir_channel(b, tmin, k), *t_far = nir_channel(b, tmax, k);
         nir_def *min_x = node_data[i];
         /* NaN min.x: unused child (or inactive AABB) */
         nir_def *hit = nir_iand(b, nir_feq(b, min_x, min_x),
                                 nir_iand(b, nir_fge(b, t_far, nir_fmax(b, nir_imm_float(b, 0.0f), t_near)),
                                          nir_flt(b, t_near, cull_tmax)));
         valid[i] = hit;
         key[i] = nir_bcsel(b, hit, t_near, nir_imm_float(b, INFINITY));
         refs[i] = nir_bcsel(b, hit, node_data[24 + i], nir_imm_int(b, IVK_BVH_INVALID_NODE));
      }
   }
   if (!ordered) {
      /* Any-hit walks: visit order cannot change the answer. Only move the
       * hit children to the front (refs[0] descended, the rest pushed). */
      ivk_valid_swap(b, valid, refs, 0, 1);
      ivk_valid_swap(b, valid, refs, 2, 3);
      ivk_valid_swap(b, valid, refs, 0, 2);
      ivk_valid_swap(b, valid, refs, 1, 3);
      ivk_valid_swap(b, valid, refs, 1, 2);
      return;
   }
   /* A hit's entry distance is below cull_tmax <= +inf: hits sort first. */
   ivk_cmp_swap(b, key, refs, 0, 1);
   ivk_cmp_swap(b, key, refs, 2, 3);
   ivk_cmp_swap(b, key, refs, 0, 2);
   ivk_cmp_swap(b, key, refs, 1, 3);
   ivk_cmp_swap(b, key, refs, 1, 2);
}

/* Push refs[3], refs[2], refs[1] (each if valid; valid ones are a prefix of
 * refs[1..3]) so that refs[1] is on top. One stack-pointer update; the
 * LDS/scratch invariant of ivk_build_push_stack holds for every new entry:
 * all evictions of the overwritten LDS slots happen before the stores. */
static void
ivk_build_push_stack3(nir_builder *b, const struct ivk_ray_traversal_args *args, nir_def **refs)
{
   nir_def *sp = nir_load_deref(b, args->vars.stack_ptr);
   nir_def *valid[4];
   nir_def *count = nir_imm_int(b, 0);
   for (unsigned k = 1; k < 4; k++) {
      valid[k] = nir_ine_imm(b, refs[k], IVK_BVH_INVALID_NODE);
      count = nir_iadd(b, count, nir_b2i32(b, valid[k]));
   }
   nir_def *top = nir_iadd(b, sp, count);
   if (args->vars.lds_stack) {
      nir_def *n = ivk_rt_lds_entries(b, args->vars.lds_stack);
      nir_push_if(b, nir_ine(b, n, nir_imm_int(b, 0)));
      {
         nir_push_if(b, nir_ult(b, n, top));
         for (unsigned j = 0; j < 3; j++) {
            nir_def *p = nir_iadd_imm(b, sp, j);
            nir_push_if(b, nir_iand(b, nir_ult(b, p, top), nir_uge(b, p, n)));
            nir_store_deref(b, nir_build_deref_array(b, args->vars.stack, nir_isub(b, p, n)),
                            nir_load_deref(b, ivk_rt_lds_slot(b, args->vars.lds_stack, p, n)), 1);
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);
         for (unsigned k = 1; k < 4; k++) {
            nir_push_if(b, valid[k]);
            nir_store_deref(b, ivk_rt_lds_slot(b, args->vars.lds_stack, nir_iadd_imm(b, top, -(int)k), n),
                            refs[k], 1);
            nir_pop_if(b, NULL);
         }
      }
      nir_push_else(b, NULL);
   }
   for (unsigned k = 1; k < 4; k++) {
      nir_push_if(b, valid[k]);
      nir_store_deref(b, nir_build_deref_array(b, args->vars.stack, nir_iadd_imm(b, top, -(int)k)), refs[k], 1);
      nir_pop_if(b, NULL);
   }
   if (args->vars.lds_stack)
      nir_pop_if(b, NULL);
   nir_store_deref(b, args->vars.stack_ptr, top, 1);
}

struct ivk_tri_candidate {
   nir_def *pass, *t, *frontface, *opaque, *primitive_id, *geometry_id_and_flags;
   struct ivk_triangle_numerators num;
};

/* Every test of ivk_build_triangle_case ahead of its callback, side-effect
 * free, for the triangle record whose dwords start at data. */
static struct ivk_tri_candidate
ivk_build_tri_candidate(nir_builder *b, const struct ivk_ray_traversal_args *args,
                        const struct ivk_ray_flags *ray_flags, nir_def **data,
                        const struct ivk_tri_setup *pre)
{
   struct ivk_tri_candidate c;
   c.num = ivk_build_intersect_ray_tri(b, data, nir_load_deref(b, args->vars.origin),
                                       nir_load_deref(b, args->vars.dir), pre);
   nir_fp_math_control saved_fp = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;
   c.t = nir_bcsel(b, c.num.valid, nir_fdiv(b, c.num.t, c.num.det), nir_imm_float(b, INFINITY));
   b->fp_math_ctrl = saved_fp;
   nir_def *sbt_flags = nir_load_deref(b, args->vars.sbt_offset_and_flags);
   c.frontface = nir_ixor(b, nir_fgt_imm(b, c.num.det, 0),
                          nir_test_mask(b, sbt_flags, IVK_INSTANCE_TRIANGLE_FLIP_FACING));
   nir_def *not_facing_cull = nir_bcsel(b, c.frontface, ray_flags->no_cull_front, ray_flags->no_cull_back);
   nir_def *not_cull = nir_iand(b, ray_flags->no_skip_triangles,
                                nir_ior(b, not_facing_cull,
                                        nir_test_mask(b, sbt_flags, IVK_INSTANCE_TRIANGLE_FACING_CULL_DISABLE)));
   c.primitive_id = data[offsetof(struct ivk_bvh_triangle_node, primitive_id) / 4];
   c.geometry_id_and_flags = data[offsetof(struct ivk_bvh_triangle_node, geometry_id_and_flags) / 4];
   c.opaque = ivk_build_hit_is_opaque(b, sbt_flags, ray_flags, c.geometry_id_and_flags);
   not_cull = nir_iand(b, not_cull, nir_bcsel(b, c.opaque, ray_flags->no_cull_opaque, ray_flags->no_cull_no_opaque));
   c.pass = nir_iand(b, nir_iand(b, nir_flt(b, c.t, nir_load_deref(b, args->vars.tmax)), nir_flt(b, args->tmin, c.t)),
                     not_cull);
   return c;
}

/* Triangle leaf of 1-8 contiguous records: one step tests the first two
 * (both are in the 128-byte batch) and continues with the rest as the
 * current node (the id of the record two further, count - 2). At most one
 * candidate is reported per step, so a callback that leaves the loop (ray
 * queries) or ends the traversal sees a consistent continuation: if both
 * pass, the first is reported and the continuation starts at the second,
 * which is tested again against the then current tmax. No candidate is
 * reported twice. */
static void
ivk_build_triangle_leaf4(nir_builder *b, const struct ivk_ray_traversal_args *args,
                         const struct ivk_ray_flags *ray_flags, nir_def *node, nir_def *node_addr,
                         nir_def **node_data, const struct ivk_tri_setup *pre)
{
   nir_def *count = nir_iadd_imm(b, nir_iand_imm(b, nir_ushr_imm(b, node, 2), 7), 1);
   const int record = 1 << IVK_BVH4_TRIANGLE_SHIFT, one = 1 << 2;
   nir_def *rest = nir_bcsel(b, nir_ugt_imm(b, count, 2), nir_iadd_imm(b, node, 2 * record - 2 * one),
                             nir_imm_int(b, IVK_BVH_INVALID_NODE));
   if (!args->triangle_cb)
      return;
   const unsigned stride = sizeof(struct ivk_bvh_triangle_node) / 4;
   struct ivk_tri_candidate c0 = ivk_build_tri_candidate(b, args, ray_flags, node_data, pre);
   struct ivk_tri_candidate c1 = ivk_build_tri_candidate(b, args, ray_flags, node_data + stride, pre);
   c1.pass = nir_iand(b, c1.pass, nir_uge_imm(b, count, 2));
   nir_def *any = nir_ior(b, c0.pass, c1.pass);

   if (args->found) {
      nir_store_deref(b, args->vars.current_node, rest, 1);
      nir_push_if(b, any);
      nir_store_deref(b, args->found_now ? args->found_now : args->found, nir_imm_true(b), 1);
      if (!args->found_now) {
         nir_store_deref(b, args->vars.stack_ptr, nir_imm_int(b, 0), 1);
         nir_store_deref(b, args->vars.current_node, nir_imm_int(b, IVK_BVH_INVALID_NODE), 1);
      }
      nir_pop_if(b, NULL);
      return;
   }

   nir_def *first = c0.pass;
   nir_def *both = nir_iand(b, c0.pass, c1.pass);
   /* the second record onward: offset + 48, count - 1 */
   nir_store_deref(b, args->vars.current_node,
                   nir_bcsel(b, both, nir_iadd_imm(b, node, record - one), rest), 1);
   nir_push_if(b, any);
   {
      struct ivk_triangle_intersection intersection;
#define SEL(f) nir_bcsel(b, first, c0.f, c1.f)
      intersection.t = SEL(t);
      intersection.frontface = SEL(frontface);
      intersection.base.opaque = SEL(opaque);
      intersection.base.primitive_id = SEL(primitive_id);
      intersection.base.geometry_id_and_flags = SEL(geometry_id_and_flags);
      intersection.base.node_addr = nir_bcsel(b, first, node_addr, nir_iadd_imm(b, node_addr, 48));
      nir_def *v = SEL(num.v), *w = SEL(num.w), *det = SEL(num.det);
#undef SEL
      nir_fp_math_control saved_fp = b->fp_math_ctrl;
      b->fp_math_ctrl = nir_fp_exact;
      intersection.barycentrics = nir_vec2(b, nir_fdiv(b, v, det), nir_fdiv(b, w, det));
      b->fp_math_ctrl = saved_fp;
      /* the continuation is stored: leaving the loop here resumes after
       * this candidate */
      ivk_report_triangle(b, args, ray_flags, &intersection);
   }
   nir_pop_if(b, NULL);
}

nir_def *
ivk_build_ray_traversal(nir_builder *b, const struct ivk_ray_traversal_args *in_args)
{
   /* The cooperative walk reloads tmin (its context's) each iteration. */
   struct ivk_ray_traversal_args a = *in_args;
   struct ivk_ray_traversal_args *args = &a;
   const bool coop = a.found && a.cooperative;
   const bool ordered = !(a.found && a.unordered);
   const bool bvh4 = ivk_bvh4();
   assert(!coop || !a.suspend_below);
   nir_variable *incomplete = nir_local_variable_create(b->impl, glsl_bool_type(), "incomplete");
   nir_store_var(b, incomplete, nir_imm_true(b), 0x1);

   nir_def *vec3ones = nir_imm_vec3(b, 1.0, 1.0, 1.0);

   struct ivk_ray_flags ray_flags = {
      .force_opaque = nir_test_mask(b, args->flags, SpvRayFlagsOpaqueKHRMask),
      .force_not_opaque = nir_test_mask(b, args->flags, SpvRayFlagsNoOpaqueKHRMask),
      .terminate_on_first_hit =
         nir_test_mask(b, args->flags, SpvRayFlagsTerminateOnFirstHitKHRMask),
      .no_cull_front = nir_ieq_imm(
         b, nir_iand_imm(b, args->flags, SpvRayFlagsCullFrontFacingTrianglesKHRMask), 0),
      .no_cull_back =
         nir_ieq_imm(b, nir_iand_imm(b, args->flags, SpvRayFlagsCullBackFacingTrianglesKHRMask), 0),
      .no_cull_opaque =
         nir_ieq_imm(b, nir_iand_imm(b, args->flags, SpvRayFlagsCullOpaqueKHRMask), 0),
      .no_cull_no_opaque =
         nir_ieq_imm(b, nir_iand_imm(b, args->flags, SpvRayFlagsCullNoOpaqueKHRMask), 0),
      .no_skip_triangles =
         nir_ieq_imm(b, nir_iand_imm(b, args->flags, SpvRayFlagsSkipTrianglesKHRMask), 0),
      .no_skip_aabbs = nir_ieq_imm(b, nir_iand_imm(b, args->flags, SpvRayFlagsSkipAABBsKHRMask), 0),
   };

   /* Per-ray setup for the current (world or object space) ray. The vars may
    * hold a resumed traversal's object-space ray. */
   struct ivk_ray_setup_vars hoist = {0};
   if (args->hoist_ray_setup) {
      hoist.inv_dir = nir_local_variable_create(b->impl, glsl_vec_type(3), "traversal.box_inv_dir");
      hoist.k = nir_local_variable_create(b->impl, glsl_vector_type(GLSL_TYPE_INT, 3), "traversal.tri_k");
      hoist.s = nir_local_variable_create(b->impl, glsl_vec_type(3), "traversal.tri_s");
      ivk_store_ray_setup(b, &hoist, nir_load_deref(b, args->vars.dir), nir_load_deref(b, args->vars.inv_dir), true);
   }

   /* Leaving a BLAS restores the world ray: its reciprocal (and box form)
    * is computed once here, not at every return to the TLAS. */
   nir_def *world_inv_dir = NULL, *world_box_inv_dir = NULL;
   if (!ir_debug(IR_DEBUG_RT_TLAS_RECIP)) {
      world_inv_dir = nir_fdiv(b, vec3ones, args->dir);
      world_box_inv_dir = ivk_box_inv_dir(b, args->dir, world_inv_dir);
   }

   struct ivk_coop_walk cw = {.hoist = &hoist};
   if (coop)
      ivk_coop_init(b, args, &cw);

   /* Deferred callbacks: an outer loop runs the any-hit/intersection
    * shader of each candidate the node loop leaves with. */
   struct ivk_deferred_hit d = {0};
   nir_loop *outer = NULL;
   /* Outline the whole deferred traversal (candidates and their any-hit
    * shaders included), not just the node loop: one call per trace. */
   bool outline_all = false;
   if (args->defer_callbacks && !args->found && (args->triangle_cb || args->aabb_cb)) {
      outline_all = args->outline;
      if (outline_all)
         ivk_rt_outline_marker(b, false);
      d.kind = nir_local_variable_create(b->impl, glsl_uint_type(), "deferred.kind");
      d.t = nir_local_variable_create(b->impl, glsl_float_type(), "deferred.t");
      d.frontface = nir_local_variable_create(b->impl, glsl_bool_type(), "deferred.frontface");
      d.node_addr = nir_local_variable_create(b->impl, glsl_uint64_t_type(), "deferred.node_addr");
      d.primitive_id = nir_local_variable_create(b->impl, glsl_uint_type(), "deferred.primitive_id");
      d.geometry_id_and_flags = nir_local_variable_create(b->impl, glsl_uint_type(), "deferred.geometry_id_and_flags");
      d.barycentrics = nir_local_variable_create(b->impl, glsl_vec_type(2), "deferred.barycentrics");
      a.deferred = &d;
      outer = nir_push_loop(b);
      nir_store_var(b, d.kind, nir_imm_int(b, 0), 1);
   }

   if (args->outline && !outline_all)
      ivk_rt_outline_marker(b, false);
   nir_loop *loop = nir_push_loop(b);
   {
      nir_loop_add_continue_construct(loop);
      if (args->loop)
         *args->loop = loop;

      if (coop) {
         nir_push_if(b, ivk_coop_round(b, args, &cw));
         a.tmin = nir_load_var(b, cw.tmin);
      }

      if (args->suspend_below) {
         nir_def *mask = nir_ballot(b, 2, 32, nir_imm_true(b));
         nir_def *active = nir_iadd(b, nir_bit_count(b, nir_channel(b, mask, 0)), nir_bit_count(b, nir_channel(b, mask, 1)));
         nir_push_if(b, nir_ult(b, active, args->suspend_below));
         nir_store_deref(b, args->suspended, nir_imm_true(b), 1);
         nir_jump(b, nir_jump_break);
         nir_pop_if(b, NULL);
      }

      nir_push_if(b, nir_ieq_imm(b, nir_load_deref(b, args->vars.current_node), IVK_BVH_INVALID_NODE));
      {
         /* A cooperative lane is only active with pending work. Once its BLAS
          * entries left are all given away, it drops them (popping keeps the
          * LDS/scratch invariant) and returns to its TLAS entries. */
         if (coop) {
            nir_def *base = nir_load_deref(b, args->vars.stack_base);
            nir_push_if(b, nir_iand(b, nir_ige_imm(b, base, 0),
                                    nir_ieq(b, nir_load_deref(b, args->vars.stack_ptr), nir_load_var(b, cw.blo))));
            nir_push_loop(b);
            nir_break_if(b, nir_ige(b, base, nir_load_deref(b, args->vars.stack_ptr)));
            ivk_build_pop_stack(b, args);
            nir_pop_loop(b, NULL);
            nir_pop_if(b, NULL);
         } else {
            nir_push_if(b, nir_ieq_imm(b, nir_load_deref(b, args->vars.stack_ptr), 0));
            {
               nir_store_var(b, incomplete, nir_imm_false(b), 0x1);
               nir_jump(b, nir_jump_break);
            }
            nir_pop_if(b, NULL);
         }

         nir_push_if(b, nir_ige(b, nir_load_deref(b, args->vars.stack_base), nir_load_deref(b, args->vars.stack_ptr)));
         {
            nir_store_deref(b, args->vars.stack_base, nir_imm_int(b, -1), 1);

            nir_store_deref(b, args->vars.bvh_base, args->root_bvh_base, 1);
            nir_store_deref(b, args->vars.origin, args->origin, 7);
            nir_store_deref(b, args->vars.dir, args->dir, 7);
            if (world_inv_dir) {
               nir_store_deref(b, args->vars.inv_dir, world_inv_dir, 7);
               if (hoist.inv_dir)
                  nir_store_var(b, hoist.inv_dir, world_box_inv_dir, 0x7);
            } else {
               nir_def *inv_dir = nir_fdiv(b, vec3ones, args->dir);
               nir_store_deref(b, args->vars.inv_dir, inv_dir, 7);
               ivk_store_ray_setup(b, &hoist, args->dir, inv_dir, false);
            }
         }
         nir_pop_if(b, NULL);

         nir_store_deref(b, args->vars.current_node, ivk_build_pop_stack(b, args), 0x1);
      }
      nir_pop_if(b, NULL);

      nir_def *bvh_node = nir_load_deref(b, args->vars.current_node);
      nir_store_deref(b, args->vars.current_node, nir_imm_int(b, IVK_BVH_INVALID_NODE), 0x1);
      ivk_rt_stat_add(b, args->vars.stat_iters, nir_imm_int(b, 1));
      if (args->vars.stat_wave_iters)
         ivk_rt_stat_add(b, args->vars.stat_wave_iters, nir_b2i32(b, nir_elect(b, 1)));
      ivk_rt_stat_add(b, args->vars.stat_occ_iters, nir_imm_int(b, 1));
      if (args->vars.stat_occ_wave_iters)
         ivk_rt_stat_add(b, args->vars.stat_occ_wave_iters, nir_b2i32(b, nir_elect(b, 1)));
      if (args->vars.stat_box) {
         nir_def *type = nir_iand_imm(b, bvh_node, 3);
         ivk_rt_stat_add(b, args->vars.stat_box, nir_b2i32(b, nir_ieq_imm(b, type, ivk_bvh_node_internal)));
         ivk_rt_stat_add(b, args->vars.stat_inst, nir_b2i32(b, nir_ieq_imm(b, type, ivk_bvh_node_instance)));
         ivk_rt_stat_add(b, args->vars.stat_leaf, nir_b2i32(b, nir_ior(b, nir_ieq_imm(b, type, ivk_bvh_node_triangle),
                                                                       nir_ieq_imm(b, type, ivk_bvh_node_aabb))));
      }

      nir_def *node_offset = nir_iand_imm(b, bvh_node, ~3u);
      /* 4-wide: a triangle leaf id is a record index and a count. */
      if (bvh4)
         node_offset = nir_bcsel(b, nir_test_mask(b, bvh_node, 3), node_offset,
                                 nir_iadd_imm(b, nir_imul_imm(b, nir_ushr_imm(b, bvh_node, IVK_BVH4_TRIANGLE_SHIFT),
                                                              sizeof(struct ivk_bvh_triangle_node)),
                                              IVK_BVH4_LEAF_OFFSET));
      nir_def *node_addr = nir_iadd(b, nir_load_deref(b, args->vars.bvh_base), nir_u2u64(b, node_offset));

      nir_def *node_data[IVK_BVH4_NODE_PREFETCH_SIZE / 4];
      /* Header (40 B) and all encoded node strides (56/48/32/120 B)
       * are multiples of eight, not sixteen; see ivk_bvh_encode.comp.
       * 4-wide: 128 B at any node or leaf record, padded at the end.
       */
      const unsigned node_dwords = ivk_node_prefetch_size() / 4;
      for (uint32_t i = 0; i < node_dwords; i += 4) {
         unsigned count = MIN2(4, node_dwords - i);
         nir_def *data = nir_load_global(b, count, 32, nir_iadd_imm(b, node_addr, i * 4),
                                        .align_mul = 8);
         for (unsigned c = 0; c < count; c++)
            node_data[i + c] = nir_channel(b, data, c);
      }

      nir_def *tmax = nir_load_deref(b, args->vars.tmax);

      nir_def *node_type = nir_iand_imm(b, bvh_node, 3);
      nir_push_if(b, nir_uge_imm(b, node_type, ivk_bvh_node_internal));
      {
         nir_push_if(b, nir_uge_imm(b, node_type, ivk_bvh_node_instance));
         {
            nir_push_if(b, nir_ieq_imm(b, node_type, ivk_bvh_node_aabb));
            {
               ivk_build_aabb_case(b, args, &ray_flags, node_addr, node_data);
            }
            nir_push_else(b, NULL);
            {
               /* instance */
               nir_store_deref(b, args->vars.instance_addr, node_addr, 1);

               nir_def *wto_matrix[3];
               ivk_load_wto_matrix(b, node_addr, node_data, wto_matrix);

               nir_store_deref(b, args->vars.sbt_offset_and_flags, node_data[3],
                               1);

               nir_def *instance_and_mask = node_data[2];
               nir_push_if(b, nir_ult(b, nir_iand(b, instance_and_mask, args->cull_mask),
                                      nir_imm_int(b, 1 << 24)));
               {
                  nir_jump(b, nir_jump_continue);
               }
               nir_pop_if(b, NULL);

               nir_store_deref(b, args->vars.bvh_base,
                               nir_pack_64_2x32_split(b, node_data[0], node_data[1]), 1);

               nir_store_deref(b, args->vars.stack_base, nir_load_deref(b, args->vars.stack_ptr), 0x1);
               if (coop)
                  nir_store_var(b, cw.blo, nir_load_deref(b, args->vars.stack_ptr), 1);

               /* Push the instance root node onto the stack */
               nir_store_deref(b, args->vars.current_node, nir_imm_int(b, ivk_bvh_root_node()), 0x1);

               /* Transform the ray into object space */
               nir_store_deref(b, args->vars.origin,
                               ivk_mul_vec3_mat(b, args->origin, wto_matrix, true), 7);
               nir_store_deref(b, args->vars.dir,
                               ivk_mul_vec3_mat(b, args->dir, wto_matrix, false), 7);
               nir_def *obj_dir = nir_load_deref(b, args->vars.dir);
               nir_def *obj_inv_dir = nir_fdiv(b, vec3ones, obj_dir);
               nir_store_deref(b, args->vars.inv_dir, obj_inv_dir, 7);
               ivk_store_ray_setup(b, &hoist, obj_dir, obj_inv_dir, true);
            }
            nir_pop_if(b, NULL);
         }
         nir_push_else(b, NULL);
         if (bvh4) {
            nir_def *refs[4];
            ivk_build_intersect_ray_box4(
               b, node_data, tmax, nir_load_deref(b, args->vars.origin),
               hoist.inv_dir ? NULL : nir_load_deref(b, args->vars.dir),
               hoist.inv_dir ? nir_load_var(b, hoist.inv_dir) : nir_load_deref(b, args->vars.inv_dir), refs,
               ordered || ir_debug(IR_DEBUG_RT_SORTED_ANYHIT));
            /* nearest descended, the others pushed far to near */
            nir_store_deref(b, args->vars.current_node, refs[0], 0x1);
            ivk_build_push_stack3(b, args, refs);
         } else {
            nir_def *result = ivk_build_intersect_ray_box(
               b, node_data, tmax, nir_load_deref(b, args->vars.origin),
               hoist.inv_dir ? NULL : nir_load_deref(b, args->vars.dir),
               hoist.inv_dir ? nir_load_var(b, hoist.inv_dir) : nir_load_deref(b, args->vars.inv_dir), ordered);

            nir_store_deref(b, args->vars.current_node, nir_channel(b, result, 0), 0x1);

            nir_push_if(b, nir_ine_imm(b, nir_channel(b, result, 1), IVK_BVH_INVALID_NODE));
            {
               ivk_build_push_stack(b, args, nir_channel(b, result, 1));
            }
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);
      }
      nir_push_else(b, NULL);
      if (bvh4) {
         struct ivk_tri_setup pre;
         if (hoist.k) {
            nir_def *k = nir_load_var(b, hoist.k), *sh = nir_load_var(b, hoist.s);
            pre = (struct ivk_tri_setup){nir_channel(b, k, 0), nir_channel(b, k, 1), nir_channel(b, k, 2),
                                         nir_channel(b, sh, 0), nir_channel(b, sh, 1), nir_channel(b, sh, 2)};
         }
         ivk_build_triangle_leaf4(b, args, &ray_flags, bvh_node, node_addr, node_data, hoist.k ? &pre : NULL);
      } else {
         struct ivk_tri_setup pre;
         if (hoist.k) {
            nir_def *k = nir_load_var(b, hoist.k), *sh = nir_load_var(b, hoist.s);
            pre = (struct ivk_tri_setup){nir_channel(b, k, 0), nir_channel(b, k, 1), nir_channel(b, k, 2),
                                         nir_channel(b, sh, 0), nir_channel(b, sh, 1), nir_channel(b, sh, 2)};
         }
         struct ivk_triangle_numerators result = ivk_build_intersect_ray_tri(
            b, node_data, nir_load_deref(b, args->vars.origin),
            nir_load_deref(b, args->vars.dir), hoist.k ? &pre : NULL);

         ivk_build_triangle_case(b, args, &ray_flags, &result, node_addr, node_data);
      }
      nir_pop_if(b, NULL);

      if (coop)
         nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, loop);
   if (args->outline && !outline_all)
      ivk_rt_outline_marker(b, true);

   if (outer) {
      nir_def *kind = nir_load_var(b, d.kind);
      /* Finished, terminated or suspended: no candidate is pending. */
      nir_break_if(b, nir_ieq_imm(b, kind, 0));
      nir_def *primitive_id = nir_load_var(b, d.primitive_id);
      nir_def *geometry_id_and_flags = nir_load_var(b, d.geometry_id_and_flags);
      nir_def *node_addr = nir_load_var(b, d.node_addr);
      a.deferred = NULL;
      nir_push_if(b, nir_ieq_imm(b, kind, 1));
      if (args->triangle_cb) {
         struct ivk_triangle_intersection intersection = {
            .base = {
               .node_addr = node_addr, .primitive_id = primitive_id,
               .geometry_id_and_flags = geometry_id_and_flags, .opaque = nir_imm_false(b),
            },
            .t = nir_load_var(b, d.t),
            .frontface = nir_load_var(b, d.frontface),
            .barycentrics = nir_load_var(b, d.barycentrics),
         };
         args->triangle_cb(b, &intersection, args, &ray_flags);
      }
      nir_push_else(b, NULL);
      if (args->aabb_cb) {
         struct ivk_leaf_intersection intersection = {
            .node_addr = node_addr, .primitive_id = primitive_id,
            .geometry_id_and_flags = geometry_id_and_flags,
            .opaque = ivk_build_hit_is_opaque(b, nir_load_deref(b, args->vars.sbt_offset_and_flags), &ray_flags,
                                              geometry_id_and_flags),
         };
         args->aabb_cb(b, &intersection, args, &ray_flags);
      }
      nir_pop_if(b, NULL);
      nir_pop_loop(b, outer);
      if (outline_all)
         ivk_rt_outline_marker(b, true);
      if (args->loop)
         *args->loop = outer;
   }

   if (coop) {
      /* Every lane's own ray is decided once the whole wave is idle (or it
       * left the loop on an accepted intersection, which set *found). */
      nir_def *lane = nir_load_subgroup_invocation(b);
      nir_def *decided = nir_ine_imm(b, nir_iand_imm(b, nir_ushr(b, nir_load_var(b, cw.occluded), lane), 1), 0);
      nir_store_deref(b, in_args->found, nir_ior(b, nir_load_deref(b, in_args->found), decided), 1);
      nir_store_var(b, incomplete, nir_imm_false(b), 0x1);
   }

   return nir_load_var(b, incomplete);
}
