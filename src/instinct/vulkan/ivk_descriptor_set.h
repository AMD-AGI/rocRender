/* SPDX-License-Identifier: MIT */
#ifndef IVK_DESCRIPTOR_SET_H
#define IVK_DESCRIPTOR_SET_H
#include "ivk_private.h"
#include "ir_descriptor.h"
#include "vk_descriptor_set_layout.h"
#include "vk_shader.h"
#include "util/vma.h"

struct ivk_descriptor_binding {
   VkDescriptorType type;
   uint32_t offset, stride, count, dynamic_index, immutable_offset;
   uint32_t plane_count, ycbcr_offset;
   VkShaderStageFlags stages;
   VkDescriptorBindingFlags flags;
   uint32_t mutable_types;
};
struct ivk_descriptor_set_layout {
   struct vk_descriptor_set_layout vk;
   uint32_t size, binding_count;
   struct ivk_descriptor_binding bindings[];
};
struct ivk_descriptor_pool {
   struct vk_object_base base;
   struct list_head sets;
   struct util_vma_heap heap;
   void *host;
   ir_address address;
   uint32_t max_sets, set_count;
};
struct ivk_descriptor_set {
   struct vk_object_base base;
   struct list_head link;
   struct ivk_descriptor_pool *pool;
   struct ivk_descriptor_set_layout *layout;
   ir_address address;
   void *host;
   uint32_t size, variable_count;
};
VK_DEFINE_NONDISP_HANDLE_CASTS(ivk_descriptor_set_layout, vk.base,
                              VkDescriptorSetLayout, VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT)
VK_DEFINE_NONDISP_HANDLE_CASTS(ivk_descriptor_pool, base,
                              VkDescriptorPool, VK_OBJECT_TYPE_DESCRIPTOR_POOL)
VK_DEFINE_NONDISP_HANDLE_CASTS(ivk_descriptor_set, base,
                              VkDescriptorSet, VK_OBJECT_TYPE_DESCRIPTOR_SET)

static_assert(IVK_MAX_SETS == IR_MAX_DESCRIPTOR_SETS &&
              IVK_MAX_DYNAMIC_BUFFERS == IR_MAX_DYNAMIC_BUFFERS &&
              IVK_MAX_PUSH_SIZE == IR_MAX_PUSH_CONSTANTS, "descriptor root limits");
uint32_t ivk_descriptor_stride(VkDescriptorType type);
bool ivk_nir_lower_descriptors(nir_shader *nir, const struct vk_shader_compile_info *info);
#endif
