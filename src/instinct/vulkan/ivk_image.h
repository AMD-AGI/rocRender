/* SPDX-License-Identifier: MIT */
#ifndef IVK_IMAGE_H
#define IVK_IMAGE_H
#include "ivk_private.h"
#include "ir_texture.h"
#include "vk_image.h"

struct ivk_image_level {
   uint64_t offset, row_stride, layer_stride;
};
struct ivk_image {
   struct vk_image vk;
   ir_address address;
   uint64_t size;
   struct ivk_image_level levels[IR_MAX_TEXTURE_LEVELS];
   struct ivk_image_level chroma_levels[2][IR_MAX_TEXTURE_LEVELS];
};
struct ivk_image_view {
   struct vk_image_view vk;
   struct ir_texture texture;
   struct ir_texture chroma[2];
   uint32_t plane_count;
};
VK_DEFINE_NONDISP_HANDLE_CASTS(ivk_image, vk.base, VkImage, VK_OBJECT_TYPE_IMAGE)
VK_DEFINE_NONDISP_HANDLE_CASTS(ivk_image_view, vk.base, VkImageView, VK_OBJECT_TYPE_IMAGE_VIEW)

/* Pixel-interleaved samples, shared by raster, fetch, clear and transfer. */
#define IVK_SAMPLE_COUNTS (VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | \
                           VK_SAMPLE_COUNT_4_BIT | VK_SAMPLE_COUNT_8_BIT)
bool ivk_image_layout(struct ivk_image *image);
VkSampleCountFlags ivk_image_sample_counts(VkFormat format, VkImageType type,
                                           VkImageTiling tiling, VkImageUsageFlags usage,
                                           VkImageCreateFlags flags);
static inline struct ivk_image_level *
ivk_image_plane_level(struct ivk_image *image, unsigned plane, unsigned level)
{
   return plane ? &image->chroma_levels[plane - 1][level] : &image->levels[level];
}

static inline const struct ivk_image_level *
ivk_image_plane_level_const(const struct ivk_image *image, unsigned plane, unsigned level)
{
   return plane ? &image->chroma_levels[plane - 1][level] : &image->levels[level];
}

uint32_t ivk_format_to_ir(VkFormat format);
VkFormatFeatureFlags2 ivk_format_features(VkFormat format);
bool ivk_image_usage_supported(VkFormat format, VkImageUsageFlags usage,
                               VkImageCreateFlags flags, const void *pNext);
ir_address ivk_image_address(const struct ivk_image *image, unsigned level,
                             unsigned layer, const VkOffset3D *offset);
ir_address ivk_image_plane_address(const struct ivk_image *image, unsigned plane,
                                   unsigned level, unsigned layer, const VkOffset3D *offset);
unsigned ivk_image_aspect_plane(const struct ivk_image *image, VkImageAspectFlags aspect);
#endif
