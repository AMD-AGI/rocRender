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
};
struct ivk_image_view {
   struct vk_image_view vk;
   struct ir_texture texture;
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
uint32_t ivk_format_to_ir(VkFormat format);
VkFormatFeatureFlags2 ivk_format_features(VkFormat format);
ir_address ivk_image_address(const struct ivk_image *image, unsigned level,
                             unsigned layer, const VkOffset3D *offset);
#endif
