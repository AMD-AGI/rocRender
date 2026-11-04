
/*
 * Copyright © 2021 Google
 * Copyright © 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#ifndef IVK_ACCELERATION_STRUCTURE_H
#define IVK_ACCELERATION_STRUCTURE_H

#ifndef VULKAN
#include <vulkan/vulkan_core.h>
#endif
#include "vulkan/runtime/bvh/vk_bvh_defines.h"

#define IVK_GEOMETRY_OPAQUE (1u << 31)

#define IVK_SBVH_BUDGET 2u
#define IVK_SBVH_THRESHOLD 10.0
#define IVK_SBVH_MIN_PRIMITIVES 1024u
#define IVK_SBVH_SCAN_SIZE 64u

/* The first 24 bytes are VkAabbPositionsKHR. Mesa retains the proxy index in
 * vk_ir_aabb_node.primitive_id; the remaining words recover the original leaf. */
struct ivk_sbvh_proxy {
   vk_aabb bounds;
   uint32_t triangle;
   uint32_t padding;
};

#define IVK_INSTANCE_FORCE_OPAQUE                 (1u << 31)
#define IVK_INSTANCE_NO_FORCE_NOT_OPAQUE          (1u << 30)
#define IVK_INSTANCE_TRIANGLE_FACING_CULL_DISABLE (1u << 29)
#define IVK_INSTANCE_TRIANGLE_FLIP_FACING         (1u << 28)

#define ivk_bvh_node_triangle 0
#define ivk_bvh_node_internal 1
#define ivk_bvh_node_instance 2
#define ivk_bvh_node_aabb     3

/* 48 bytes */
struct ivk_bvh_triangle_node {
   float coords[3][3];

   uint32_t padding;

   uint32_t primitive_id;
   /* flags in upper 4 bits */
   uint32_t geometry_id_and_flags;
};

/* 32 bytes */
struct ivk_bvh_aabb_node {
   vk_aabb bounds;

   uint32_t primitive_id;
   /* flags in upper 4 bits */
   uint32_t geometry_id_and_flags;
};

/* 120 bytes */
struct ivk_bvh_instance_node {
   uint64_t bvh_ptr;

   /* lower 24 bits are the custom instance index, upper 8 bits are the visibility mask */
   uint32_t custom_instance_and_mask;
   /* lower 24 bits are the sbt offset, upper 8 bits are VkGeometryInstanceFlagsKHR */
   uint32_t sbt_offset_and_flags;

   mat3x4 wto_matrix;
   uint32_t padding;

   uint32_t instance_id;

   /* Object to world matrix transposed from the initial transform. */
   mat3x4 otw_matrix;
};

/* 56 bytes */
struct ivk_bvh_box_node {
   vk_aabb bounds[2];
   uint32_t children[2];
};

#define IVK_BVH_NODE_PREFETCH_SIZE 56

struct ivk_bvh_header {
   vk_aabb bounds;

   uint32_t compacted_size;
   uint32_t serialization_size;
   uint32_t instance_count;
   uint32_t leaf_nodes_offset;
};

struct ivk_accel_struct_serialization_header {
   uint8_t driver_uuid[VK_UUID_SIZE];
   uint8_t accel_struct_compat[VK_UUID_SIZE];
   uint64_t serialization_size;
   uint64_t compacted_size;
   uint64_t instance_count;
#ifndef VULKAN
   uint64_t instances[];
#endif
};

/* The root node is the first node after the header. */
#define IVK_BVH_ROOT_NODE_OFFSET (sizeof(struct ivk_bvh_header))
#define IVK_BVH_ROOT_NODE        (IVK_BVH_ROOT_NODE_OFFSET | ivk_bvh_node_internal)
#define IVK_BVH_INVALID_NODE     0xFFFFFFFF

#define IVK_MAX_TLAS_DEPTH 64
#define IVK_MAX_BLAS_DEPTH 64
/* Encode guarantees per-hierarchy depth < IVK_MAX_*_DEPTH; any traversal
 * stack design must keep at least this many entries. */
#define IVK_BVH_STACK_ENTRIES (IVK_MAX_TLAS_DEPTH + IVK_MAX_BLAS_DEPTH)
#define IVK_RAY_HIT_ATTRIBS_SIZE 32
#define IVK_RAY_TRACING_GROUP_HANDLE_SIZE 32

#ifndef VULKAN
#include "nir.h"
#include "nir_builder.h"
#include "vk_acceleration_structure.h"
struct ivk_device;
VkResult ivk_device_init_accel_struct_state(struct ivk_device *device);
void ivk_device_finish_accel_struct_state(struct ivk_device *device);
#endif
#endif
