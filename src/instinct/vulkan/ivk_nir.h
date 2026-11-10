/*
 * Copyright © 2021 Google
 * Copyright © 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#ifndef IVK_NIR_RAY_TRACING_H
#define IVK_NIR_RAY_TRACING_H

#include "nir/nir.h"
#include "nir/nir_builder.h"

#include <vulkan/vulkan_core.h>



nir_def *ivk_mul_vec3_mat(nir_builder *b, nir_def *vec, nir_def *matrix[], bool translation);

void ivk_load_wto_matrix(nir_builder *b, nir_def *instance_addr, nir_def **node_data, nir_def **out);

nir_def *ivk_load_instance_custom_index(nir_builder *b, nir_def *instance_addr);

nir_def *ivk_load_instance_id(nir_builder *b, nir_def *instance_addr);

nir_def *ivk_load_instance_otw_column(nir_builder *b, nir_def *instance_addr, unsigned column);

nir_def *ivk_load_instance_wto_column(nir_builder *b, nir_def *instance_addr, unsigned column);

nir_def *ivk_load_vertex_position(nir_builder *b, nir_def *primitive_addr, uint32_t index);

struct ivk_ray_traversal_args;
struct ivk_deferred_hit;

struct ivk_ray_flags {
   nir_def *force_opaque;
   nir_def *force_not_opaque;
   nir_def *terminate_on_first_hit;
   nir_def *no_cull_front;
   nir_def *no_cull_back;
   nir_def *no_cull_opaque;
   nir_def *no_cull_no_opaque;
   nir_def *no_skip_triangles;
   nir_def *no_skip_aabbs;
};

struct ivk_leaf_intersection {
   nir_def *node_addr;
   nir_def *primitive_id;
   nir_def *geometry_id_and_flags;
   nir_def *opaque;
};

typedef void (*ivk_aabb_intersection_cb)(nir_builder *b, struct ivk_leaf_intersection *intersection,
                                         const struct ivk_ray_traversal_args *args,
                                         const struct ivk_ray_flags *ray_flags);

struct ivk_triangle_intersection {
   struct ivk_leaf_intersection base;

   nir_def *t;
   nir_def *frontface;
   nir_def *barycentrics;
};

typedef void (*ivk_triangle_intersection_cb)(nir_builder *b,
                                             struct ivk_triangle_intersection *intersection,
                                             const struct ivk_ray_traversal_args *args,
                                             const struct ivk_ray_flags *ray_flags);

/* All RT megakernel variants use this workgroup size (not a device limit). */
#define IVK_RT_WORKGROUP_LANES 64
#define IVK_RT_LDS_STACK_NAME "rt traversal LDS tier"
/* Deferred tier size is resolved after stage inlining, separately per variant. */
nir_variable *ivk_rt_create_lds_stack(nir_shader *shader);

struct ivk_ray_traversal_vars {
   /* For each accepted hit, tmax will be set to the t value. This allows for automatic intersection
    * culling.
    */
   nir_deref_instr *tmax;

   /* Those variables change when entering and exiting BLASes. */
   nir_deref_instr *origin;
   nir_deref_instr *dir;
   nir_deref_instr *inv_dir;

   /* The base address of the current TLAS/BLAS. */
   nir_deref_instr *bvh_base;

   nir_deref_instr *current_node;

   nir_deref_instr *stack_base;
   nir_deref_instr *stack_ptr;
   nir_deref_instr *stack;
   nir_deref_instr *lds_stack;

   /* Information about the current instance used for culling. */
   nir_deref_instr *instance_addr;
   nir_deref_instr *sbt_offset_and_flags;

   /* Optional INSTINCT_DEBUG=rtstats counters (lane-local uint): loop iterations,
    * box nodes, leaf (triangle/AABB) nodes, instance entries, wave iterations (elected lane). */
   nir_deref_instr *stat_iters, *stat_box, *stat_leaf, *stat_inst, *stat_wave_iters;
   /* optional second iteration / wave-iteration pair (occlusion walks) */
   nir_deref_instr *stat_occ_iters, *stat_occ_wave_iters;
};

struct ivk_ray_traversal_args {
   nir_def *root_bvh_base;
   nir_def *flags;
   nir_def *cull_mask;
   nir_def *origin;
   nir_def *tmin;
   nir_def *dir;

   struct ivk_ray_traversal_vars vars;

   ivk_aabb_intersection_cb aabb_cb;
   ivk_triangle_intersection_cb triangle_cb;

   /* Optional suspension (RT pipelines): at the top of an iteration, if fewer
    * than suspend_below lanes of the wave are still traversing, every
    * remaining lane sets *suspended and leaves with its traversal state
    * intact; calling again without re-initializing the vars resumes it. */
   nir_def *suspend_below;
   nir_deref_instr *suspended;

   /* Compute the slab-test reciprocal fixup and the watertight triangle
    * shear constants when the ray or its object-space transform changes,
    * not at every node. Bit-identical results. */
   bool hoist_ray_setup;

   /* Optional output: the traversal loop. */
   nir_loop **loop;

   /* Optional any-hit walk, for traces whose only observable result is
    * hit/miss (no closest-hit or any-hit shader can run): the first accepted
    * triangle sets *found and ends the walk; triangle_cb is not
    * called (non-NULL only enables triangles). A non-NULL aabb_cb (an
    * intersection shader may run) must set *found and end the walk on acceptance;
    * the cooperative walk calls it only from the ray's own lane (see
    * ivk_coop_walk). vars.tmax is read, never
    * written. Since the answer does not depend on the visit order, children
    * may be visited unordered. */
   nir_deref_instr *found;
   bool unordered;
   /* With found: the lanes of a wave walk until all of them are done; a lane
    * without work adopts the bottom pending BLAS stack entry of another lane
    * (and that instance-local ray), and an accepted triangle decides its
    * owner's ray. */
   bool cooperative;
   /* internal state of the cooperative walk */
   nir_deref_instr *found_now, *redo_now, *coop_serial;
   ivk_aabb_intersection_cb coop_aabb_cb;

   /* RT pipelines: bracket the node loop with ivk_rt_outline_marker. */
   bool outline;
   /* RT pipelines: the node loop commits opaque triangle hits itself but
    * leaves to run the callback of a non-opaque triangle or an AABB
    * candidate (any-hit/intersection shaders) in an outer loop, then
    * resumes. A wave then runs those shaders for all its lanes together,
    * and they stay out of the (outlined) node loop. */
   bool defer_callbacks;
   /* internal state of a deferred-callback traversal */
   const struct ivk_deferred_hit *deferred;

   void *data;
};

/* Builds the ray traversal loop and returns whether traversal is incomplete, similar to
 * rayQueryProceedEXT. Traversal will only be considered incomplete, if one of the specified
 * callbacks breaks out of the traversal loop.
 */
nir_def *ivk_build_ray_traversal(nir_builder *b, const struct ivk_ray_traversal_args *args);
/* Brackets an RT megakernel region (a barrier without execution or memory
 * scope): the HIP emitter outlines the bracketed code into a separate
 * function (ir_nir_plan_regions), or ignores the markers. */
void ivk_rt_outline_marker(nir_builder *b, bool end);
void ivk_rt_stat_add(nir_builder *b, nir_deref_instr *counter, nir_def *value);

bool ivk_nir_lower_ray_queries(nir_shader *shader);
#endif
