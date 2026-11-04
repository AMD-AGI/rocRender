/* SPDX-License-Identifier: MIT */
#include "ivk_image.h"
#include "ivk_memory.h"
#include "ivk_entrypoints.h"
#include "vk_format.h"
#include "vk_format_info.h"
#include "util/format/u_format.h"
#include "vulkan/wsi/wsi_common.h"

uint32_t
ivk_format_to_ir(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
   case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
   case VK_FORMAT_R8G8B8A8_SRGB: return IR_TEXTURE_RGBA8;
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_SRGB: return IR_TEXTURE_BGRA8;
   case VK_FORMAT_R5G6B5_UNORM_PACK16: return IR_TEXTURE_B5G6R5;
   case VK_FORMAT_B5G6R5_UNORM_PACK16: return IR_FORMAT_BGR565;
   case VK_FORMAT_R4G4B4A4_UNORM_PACK16: return IR_FORMAT_RGBA4444;
   case VK_FORMAT_B4G4R4A4_UNORM_PACK16: return IR_FORMAT_BGRA4444;
   case VK_FORMAT_A4R4G4B4_UNORM_PACK16: return IR_TEXTURE_B4G4R4A4;
   case VK_FORMAT_A4B4G4R4_UNORM_PACK16: return IR_FORMAT_ABGR4444;
   case VK_FORMAT_A1B5G5R5_UNORM_PACK16: return IR_FORMAT_ABGR1555;
   case VK_FORMAT_A8_UNORM: return IR_FORMAT_ALPHA8;
   case VK_FORMAT_A1R5G5B5_UNORM_PACK16: return IR_TEXTURE_B5G5R5A1;
   case VK_FORMAT_R5G5B5A1_UNORM_PACK16: return IR_FORMAT_RGBA5551;
   case VK_FORMAT_B5G5R5A1_UNORM_PACK16: return IR_FORMAT_BGRA5551;
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return IR_FORMAT_RGB10A2;
   case VK_FORMAT_A2B10G10R10_UINT_PACK32: return IR_FORMAT_RGB10A2UI;
   case VK_FORMAT_A2R10G10B10_UNORM_PACK32: return IR_FORMAT_BGR10A2;
   case VK_FORMAT_A2R10G10B10_UINT_PACK32: return IR_FORMAT_BGR10A2UI;
   case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return IR_FORMAT_R11G11B10F;
   case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: return IR_FORMAT_RGB9E5;
   case VK_FORMAT_BC1_RGB_UNORM_BLOCK: return IR_FORMAT_BC | 0u;
   case VK_FORMAT_BC1_RGB_SRGB_BLOCK: return IR_FORMAT_BC | 0u;
   case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: return IR_FORMAT_BC | 1u;
   case VK_FORMAT_BC1_RGBA_SRGB_BLOCK: return IR_FORMAT_BC | 1u;
   case VK_FORMAT_BC2_UNORM_BLOCK: return IR_FORMAT_BC | 2u;
   case VK_FORMAT_BC2_SRGB_BLOCK: return IR_FORMAT_BC | 2u;
   case VK_FORMAT_BC3_UNORM_BLOCK: return IR_FORMAT_BC | 3u;
   case VK_FORMAT_BC3_SRGB_BLOCK: return IR_FORMAT_BC | 3u;
   case VK_FORMAT_BC4_UNORM_BLOCK: return IR_FORMAT_BC | 4u;
   case VK_FORMAT_BC4_SNORM_BLOCK: return IR_FORMAT_BC | 5u | IR_TEXTURE_BUFFER_SNORM;
   case VK_FORMAT_BC5_UNORM_BLOCK: return IR_FORMAT_BC | 6u;
   case VK_FORMAT_BC5_SNORM_BLOCK: return IR_FORMAT_BC | 7u | IR_TEXTURE_BUFFER_SNORM;
   case VK_FORMAT_BC6H_UFLOAT_BLOCK: return IR_FORMAT_BC | 8u;
   case VK_FORMAT_BC6H_SFLOAT_BLOCK: return IR_FORMAT_BC | 9u;
   case VK_FORMAT_BC7_UNORM_BLOCK: return IR_FORMAT_BC | 10u;
   case VK_FORMAT_BC7_SRGB_BLOCK: return IR_FORMAT_BC | 10u;
   case VK_FORMAT_D16_UNORM: return IR_TEXTURE_Z16;
   case VK_FORMAT_X8_D24_UNORM_PACK32:
   case VK_FORMAT_D24_UNORM_S8_UINT: return IR_TEXTURE_Z24;
   case VK_FORMAT_D32_SFLOAT:
   case VK_FORMAT_D32_SFLOAT_S8_UINT: return IR_TEXTURE_Z32F;
   case VK_FORMAT_S8_UINT: return IR_TEXTURE_STENCIL;
   case VK_FORMAT_R64_UINT: return IR_FORMAT_R64UI;
   case VK_FORMAT_R64_SINT: return IR_FORMAT_R64I;
   default: break;
   }
   const struct util_format_description *desc = vk_format_description(format);
   if (!desc || desc->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       desc->colorspace != UTIL_FORMAT_COLORSPACE_RGB ||
       !desc->nr_channels || desc->nr_channels > 4)
      return UINT32_MAX;
   const struct util_format_channel_description *ch = &desc->channel[0];
   if ((ch->size != 8 && ch->size != 16 && ch->size != 32) ||
       desc->block.bits != ch->size * desc->nr_channels)
      return UINT32_MAX;
   unsigned type;
   if (ch->type == UTIL_FORMAT_TYPE_FLOAT && ch->size >= 16)
      type = IR_TEXTURE_BUFFER_FLOAT;
   else if (ch->pure_integer && ch->type == UTIL_FORMAT_TYPE_UNSIGNED)
      type = IR_TEXTURE_BUFFER_UINT;
   else if (ch->pure_integer && ch->type == UTIL_FORMAT_TYPE_SIGNED)
      type = IR_TEXTURE_BUFFER_SINT;
   else if (ch->normalized && ch->type == UTIL_FORMAT_TYPE_UNSIGNED && ch->size <= 16)
      type = 0;
   else if (ch->normalized && ch->type == UTIL_FORMAT_TYPE_SIGNED && ch->size <= 16)
      type = IR_TEXTURE_BUFFER_SNORM;
   else
      return UINT32_MAX;
   for (unsigned i = 0; i < desc->nr_channels; i++) {
      const struct util_format_channel_description *c = &desc->channel[i];
      if (c->size != ch->size || c->type != ch->type || c->shift != i * ch->size ||
          c->pure_integer != ch->pure_integer || c->normalized != ch->normalized)
         return UINT32_MAX;
   }
   bool bgr = desc->nr_channels >= 3 && desc->swizzle[0] == PIPE_SWIZZLE_Z &&
      desc->swizzle[1] == PIPE_SWIZZLE_Y && desc->swizzle[2] == PIPE_SWIZZLE_X &&
      desc->swizzle[3] == (desc->nr_channels == 4 ? PIPE_SWIZZLE_W : PIPE_SWIZZLE_1);
   return IR_TEXTURE_BUFFER | type | (bgr ? IR_TEXTURE_BUFFER_BGR : 0) |
          (desc->nr_channels << 4) | (ch->size / 8);
}

VkFormatFeatureFlags2
ivk_format_features(VkFormat format)
{
   if (format == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM ||
       format == VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM)
      return VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
             VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT | VK_FORMAT_FEATURE_2_COSITED_CHROMA_SAMPLES_BIT |
             VK_FORMAT_FEATURE_2_MIDPOINT_CHROMA_SAMPLES_BIT |
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT |
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_SEPARATE_RECONSTRUCTION_FILTER_BIT;
   if (ivk_format_to_ir(format) == UINT32_MAX)
      return 0;
   /* Attachment and transfer paths share the same storage codecs. */
   unsigned ir_format = ivk_format_to_ir(format);
   /* Compressed blocks have fetch codecs, not storage or attachment codecs. */
   if (ir_format & IR_FORMAT_BC)
      return VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_2_BLIT_SRC_BIT |
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
   /* R64 integer images are raw storage/atomic texels without codecs. */
   if (ir_format == IR_FORMAT_R64UI || ir_format == IR_FORMAT_R64I)
      return VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
             VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT |
             VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
             VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
   /* RGB9E5 has a shared-exponent decoder, but no device store codec. */
   if (ir_format == IR_FORMAT_RGB9E5)
      return VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_2_BLIT_SRC_BIT |
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
   if (vk_format_is_depth_or_stencil(format))
      return VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT |
             (vk_format_has_depth(format) ? VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT : 0) |
             (format == VK_FORMAT_D16_UNORM || format == VK_FORMAT_D32_SFLOAT ?
                VK_FORMAT_FEATURE_2_BLIT_SRC_BIT | VK_FORMAT_FEATURE_2_BLIT_DST_BIT : 0);
   bool filterable = !IR_TEXTURE_IS_INTEGER(ir_format);
   const struct util_format_description *desc = vk_format_description(format);
   bool storage = !vk_format_is_srgb(format) &&
      ((ir_format & IR_TEXTURE_BUFFER) ?
       (desc->swizzle[0] == PIPE_SWIZZLE_X || (ir_format & IR_TEXTURE_BUFFER_BGR)) :
       ir_format <= IR_TEXTURE_BGRX8 || ir_format == IR_FORMAT_R11G11B10F ||
       ir_format == IR_FORMAT_RGB10A2 || ir_format == IR_FORMAT_RGB10A2UI ||
       ir_format == IR_FORMAT_BGR10A2 || ir_format == IR_FORMAT_BGR10A2UI);
   /* Plain BGR codecs expose logical channels, including attachment masks. */
   bool attachment = !(ir_format & IR_TEXTURE_BUFFER) ||
      desc->swizzle[0] == PIPE_SWIZZLE_X || (ir_format & IR_TEXTURE_BUFFER_BGR);
   return VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
          (attachment ? VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT : 0) |
          (attachment && filterable ? VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT : 0) |
          VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
          ((ir_format & IR_TEXTURE_BUFFER) || ir_format <= IR_TEXTURE_B5G5R5A1 ||
           ir_format >= IR_FORMAT_R11G11B10F ?
           VK_FORMAT_FEATURE_2_BLIT_SRC_BIT | VK_FORMAT_FEATURE_2_BLIT_DST_BIT : 0) |
          (filterable ? VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT : 0) |
          (storage ? VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
                     VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
                     VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT : 0) |
          (format == VK_FORMAT_R32_UINT || format == VK_FORMAT_R32_SINT ?
           VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT : 0);
}

bool
ivk_image_usage_supported(VkFormat format, VkImageUsageFlags usage,
                           VkImageCreateFlags flags, const void *pNext)
{
   VkFormatFeatureFlags2 features = ivk_format_features(format);
   if (!features)
      return false;
   if (flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) {
      const VkImageFormatListCreateInfo *list = vk_find_struct_const(pNext, IMAGE_FORMAT_LIST_CREATE_INFO);
      const struct vk_format_class_info *class = vk_format_get_class_info(format);
      const VkFormat *formats = list && list->viewFormatCount ? list->pViewFormats : class->formats;
      unsigned count = list && list->viewFormatCount ? list->viewFormatCount : class->format_count;
      if (flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) {
         features = 0;
         for (unsigned i = 0; i < count; i++)
            features |= ivk_format_features(formats[i]);
      }
      if (vk_format_is_compressed(format) && (flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT)) {
         const struct vk_format_class_info *uncompressed = vk_format_class_get_info(
            vk_format_get_blocksizebits(format) == 64 ? MESA_VK_FORMAT_CLASS_64_BIT : MESA_VK_FORMAT_CLASS_128_BIT);
         if (!list || !list->viewFormatCount)
            for (unsigned i = 0; i < uncompressed->format_count; i++)
               features |= ivk_format_features(uncompressed->formats[i]);
      }
   }
   VkFormatFeatureFlags2 required = 0;
   if (usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) required |= VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT;
   if (usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) required |= VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;
   if (usage & VK_IMAGE_USAGE_SAMPLED_BIT) required |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT;
   if (usage & VK_IMAGE_USAGE_STORAGE_BIT) required |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT;
   if (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) required |= VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT;
   if (usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) required |= VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT;
   if ((usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) &&
       !(features & (VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT)))
      return false;
   return features && (features & required) == required &&
      !(usage & ~(VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT));
}

VkSampleCountFlags
ivk_image_sample_counts(VkFormat format, VkImageType type, VkImageTiling tiling,
                        VkImageUsageFlags usage, VkImageCreateFlags flags)
{
   /* RGB9E5 is sampled/transfer-only and R64 is storage/transfer-only; their
    * optional multisample paths are not validated. Required support is 1x. */
   if (vk_format_is_compressed(format) || vk_format_get_plane_count(format) > 1 ||
       format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 ||
       format == VK_FORMAT_R64_UINT || format == VK_FORMAT_R64_SINT ||
       type != VK_IMAGE_TYPE_2D || tiling != VK_IMAGE_TILING_OPTIMAL ||
       (flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) ||
       (usage & VK_IMAGE_USAGE_STORAGE_BIT))
      return VK_SAMPLE_COUNT_1_BIT;
   return IVK_SAMPLE_COUNTS;
}

bool
ivk_image_layout(struct ivk_image *image)
{
   if (!ivk_format_features(image->vk.format) || image->vk.mip_levels > IR_MAX_TEXTURE_LEVELS ||
       !(image->vk.samples & ivk_image_sample_counts(image->vk.format, image->vk.image_type,
          image->vk.tiling, image->vk.usage, image->vk.create_flags)) ||
       (image->vk.samples > 1 && image->vk.mip_levels != 1))
      return false;
   unsigned planes = vk_format_get_plane_count(image->vk.format);
   if (planes > 1 && (image->vk.image_type != VK_IMAGE_TYPE_2D ||
                      (image->vk.create_flags & VK_IMAGE_CREATE_DISJOINT_BIT)))
      return false;
   uint64_t size = 0;
   for (unsigned plane = 0; plane < planes; plane++) {
      const struct util_format_description *desc =
         vk_format_description(vk_format_get_plane_format(image->vk.format, plane));
      unsigned bytes = desc->block.bits / 8;
      for (unsigned level = 0; level < image->vk.mip_levels; level++) {
         VkExtent3D extent = vk_image_mip_level_extent(&image->vk, level);
         struct ivk_image_level *l = ivk_image_plane_level(image, plane, level);
         unsigned width = MAX2(vk_format_get_plane_width(image->vk.format, plane, extent.width), 1);
         unsigned height = MAX2(vk_format_get_plane_height(image->vk.format, plane, extent.height), 1);
         l->offset = align64(size, 64);
         l->row_stride = align64((uint64_t)DIV_ROUND_UP(width, desc->block.width) *
                                 bytes * image->vk.samples, 64);
         l->layer_stride = l->row_stride * DIV_ROUND_UP(height, desc->block.height);
         size = l->offset + l->layer_stride * extent.depth * image->vk.array_layers;
      }
   }
   image->size = align64(size, 64);
   return true;
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_CreateImage(VkDevice _device, const VkImageCreateInfo *pInfo,
                const VkAllocationCallbacks *pAllocator, VkImage *pImage)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   if (wsi_common_is_swapchain_image(pInfo))
      return wsi_common_create_swapchain_image(device->vk.physical->wsi_device, pInfo, pImage);
   struct ivk_image *image = vk_image_create(&device->vk, pInfo, pAllocator, sizeof(*image));
   if (!image)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   if (!ivk_image_layout(image) || !ivk_image_usage_supported(image->vk.format, image->vk.usage, image->vk.create_flags, pInfo->pNext)) {
      vk_image_destroy(&device->vk, pAllocator, &image->vk);
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }
   *pImage = ivk_image_to_handle(image);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ivk_DestroyImage(VkDevice _device, VkImage _image, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   VK_FROM_HANDLE(ivk_image, image, _image);
   if (image)
      vk_image_destroy(&device->vk, pAllocator, &image->vk);
}

static unsigned
ivk_swizzle(VkComponentSwizzle swizzle)
{
   switch (swizzle) {
   case VK_COMPONENT_SWIZZLE_R: return 0;
   case VK_COMPONENT_SWIZZLE_G: return 1;
   case VK_COMPONENT_SWIZZLE_B: return 2;
   case VK_COMPONENT_SWIZZLE_A: return 3;
   case VK_COMPONENT_SWIZZLE_ZERO: return 4;
   case VK_COMPONENT_SWIZZLE_ONE: return 5;
   default: UNREACHABLE("normalized component swizzle");
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_CreateImageView(VkDevice _device, const VkImageViewCreateInfo *pInfo,
                    const VkAllocationCallbacks *pAllocator, VkImageView *pView)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   struct ivk_image_view *view = vk_image_view_create(&device->vk, pInfo, pAllocator, sizeof(*view));
   if (!view)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   struct ivk_image *image = container_of(view->vk.image, struct ivk_image, vk);
   unsigned image_planes = vk_format_get_plane_count(image->vk.format);
   unsigned base_plane = image_planes > 1 ?
      __builtin_ctz((unsigned)view->vk.aspects) - __builtin_ctz(VK_IMAGE_ASPECT_PLANE_0_BIT) : 0;
   unsigned planes = vk_format_get_plane_count(view->vk.view_format);
   VkFormat first_format = planes > 1 ? vk_format_get_plane_format(view->vk.view_format, 0) :
                                       view->vk.view_format;
   uint32_t format = ivk_format_to_ir(first_format);
   if (format == UINT32_MAX || base_plane + planes > image_planes ||
       (image_planes == 1 && vk_format_get_blocksize(view->vk.format) !=
                             vk_format_get_blocksize(image->vk.format))) {
      vk_image_view_destroy(&device->vk, pAllocator, &view->vk);
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }
   if (view->vk.aspects == VK_IMAGE_ASPECT_STENCIL_BIT) {
      unsigned offset = image->vk.format == VK_FORMAT_D24_UNORM_S8_UINT ? 3 :
                        image->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT ? 4 : 0;
      format = IR_TEXTURE_STENCIL | offset;
   }
   unsigned dimension = view->vk.view_type == VK_IMAGE_VIEW_TYPE_1D ||
                        view->vk.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY ? 1 :
                        view->vk.view_type == VK_IMAGE_VIEW_TYPE_3D ? 3 : 2;
   view->texture = (struct ir_texture){
      .last_level = view->vk.level_count - 1, .layers = view->vk.layer_count,
      .dimension = dimension,
      .cube = view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE ||
              view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY,
      .srgb = vk_format_is_srgb(view->vk.view_format),
      .sample_count = image->vk.samples, .format = format,
      .bytes = vk_format_get_blocksize(image->vk.format),
      .swizzle = {ivk_swizzle(view->vk.swizzle.r), ivk_swizzle(view->vk.swizzle.g),
                  ivk_swizzle(view->vk.swizzle.b), ivk_swizzle(view->vk.swizzle.a)},
   };
   /* Plain BGR codecs already return logical RGB. Preserve format-defined
    * absent channels while composing the application's sampled-view swizzle. */
   if (format & IR_TEXTURE_BUFFER) {
      const struct util_format_description *desc = vk_format_description(view->vk.view_format);
      for (unsigned c = 0; c < 4; c++) {
         unsigned channel = view->texture.swizzle[c];
         if (channel < 4)
            view->texture.swizzle[c] = (format & IR_TEXTURE_BUFFER_BGR) &&
               desc->swizzle[channel] < PIPE_SWIZZLE_0 ? channel : desc->swizzle[channel];
      }
   }
   if (vk_format_is_depth_or_stencil(view->vk.view_format)) {
      for (unsigned c = 0; c < 4; c++) {
         unsigned channel = view->texture.swizzle[c];
         if (channel == 1 || channel == 2)
            view->texture.swizzle[c] = 4;
         else if (channel == 3)
            view->texture.swizzle[c] = 5;
      }
   }
   /* Packed codecs already return logical channels. Complete absent channels
    * in the view mapping so border colors receive the same format expansion. */
   if (format == IR_FORMAT_ALPHA8)
      for (unsigned c = 0; c < 4; c++)
         if (view->texture.swizzle[c] < 3)
            view->texture.swizzle[c] = 4;
   if (format == IR_FORMAT_R11G11B10F || format == IR_FORMAT_RGB9E5 ||
       format == IR_TEXTURE_B5G6R5 || format == IR_FORMAT_BGR565)
      for (unsigned c = 0; c < 4; c++)
         if (view->texture.swizzle[c] == 3)
            view->texture.swizzle[c] = 5;
   if (format & IR_FORMAT_BC) {
      const struct util_format_description *desc = vk_format_description(first_format);
      for (unsigned c = 0; c < 4; c++)
         if (view->texture.swizzle[c] < 4 && desc->swizzle[view->texture.swizzle[c]] >= PIPE_SWIZZLE_0)
            view->texture.swizzle[c] = desc->swizzle[view->texture.swizzle[c]];
   }
   view->plane_count = planes;
   for (unsigned p = 0; p < planes; p++) {
      struct ir_texture *texture = p ? &view->chroma[p - 1] : &view->texture;
      if (p)
         *texture = view->texture;
      unsigned plane = base_plane + p;
      if (image_planes > 1) {
         VkFormat plane_format = planes == 1 ? view->vk.view_format :
            vk_format_get_plane_format(image->vk.format, plane);
         texture->format = ivk_format_to_ir(plane_format);
         if (planes > 1 && p)
            texture->format |= IR_TEXTURE_FILTER_FLOAT;
         texture->bytes = vk_format_get_blocksize(plane_format);
         texture->srgb = false;
         /* The established packed16 codec uses A-high ARGB storage; this
          * plane-compatible format instead has R-high RGBA storage. */
         if (plane_format == VK_FORMAT_R4G4B4A4_UNORM_PACK16 &&
             texture->format == IR_TEXTURE_B4G4R4A4) {
            static const uint8_t channels[6] = {3, 0, 1, 2, 4, 5};
            for (unsigned c = 0; c < 4; c++)
               texture->swizzle[c] = channels[texture->swizzle[c]];
         }
      }
      for (unsigned i = 0; i < view->vk.level_count; i++) {
         unsigned level = view->vk.base_mip_level + i;
         VkExtent3D extent = vk_image_mip_level_extent(&image->vk, level);
         const struct ivk_image_level *l = ivk_image_plane_level_const(image, plane, level);
         if (image_planes == 1 && vk_format_is_compressed(image->vk.format) &&
             !vk_format_is_compressed(view->vk.view_format)) {
            const struct util_format_description *desc = vk_format_description(image->vk.format);
            extent.width = DIV_ROUND_UP(extent.width, desc->block.width);
            extent.height = DIV_ROUND_UP(extent.height, desc->block.height);
         }
         texture->levels[i] = (struct ir_texture_level){
            .address = image->address + l->offset + view->vk.base_array_layer * l->layer_stride,
            .width = MAX2(vk_format_get_plane_width(image->vk.format, plane, extent.width), 1),
            .height = MAX2(vk_format_get_plane_height(image->vk.format, plane, extent.height), 1),
            .depth = dimension == 3 ? extent.depth : 1,
            .stride = l->row_stride, .layer_stride = l->layer_stride,
         };
      }
   }
   *pView = ivk_image_view_to_handle(view);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ivk_DestroyImageView(VkDevice _device, VkImageView _view, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   VK_FROM_HANDLE(ivk_image_view, view, _view);
   if (view)
      vk_image_view_destroy(&device->vk, pAllocator, &view->vk);
}

VKAPI_ATTR void VKAPI_CALL
ivk_GetImageMemoryRequirements2(VkDevice device, const VkImageMemoryRequirementsInfo2 *pInfo,
                                VkMemoryRequirements2 *pRequirements)
{
   VK_FROM_HANDLE(ivk_image, image, pInfo->image);
   pRequirements->memoryRequirements = (VkMemoryRequirements){
      .size = image->size, .alignment = 64, .memoryTypeBits = image->vk.external_handle_types ? 1 : 3,
   };
   vk_foreach_struct(ext, pRequirements->pNext) {
      if (ext->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
         VkMemoryDedicatedRequirements *d = (void *)ext;
         d->prefersDedicatedAllocation = false;
         d->requiresDedicatedAllocation = false;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
ivk_GetDeviceImageMemoryRequirements(VkDevice device, const VkDeviceImageMemoryRequirements *pInfo,
                                     VkMemoryRequirements2 *pRequirements)
{
   VK_FROM_HANDLE(ivk_device, dev, device);
   struct ivk_image image = {0};
   vk_image_init(&dev->vk, &image.vk, pInfo->pCreateInfo);
   bool supported = ivk_image_layout(&image);
   pRequirements->memoryRequirements = (VkMemoryRequirements){
      .size = supported ? image.size : 0, .alignment = 64,
      .memoryTypeBits = image.vk.external_handle_types ? 1 : 3,
   };
   vk_foreach_struct(ext, pRequirements->pNext) {
      if (ext->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
         VkMemoryDedicatedRequirements *d = (void *)ext;
         d->prefersDedicatedAllocation = false;
         d->requiresDedicatedAllocation = false;
      }
   }
   vk_image_finish(&image.vk);
}

VKAPI_ATTR void VKAPI_CALL
ivk_GetImageSparseMemoryRequirements2(VkDevice device, const VkImageSparseMemoryRequirementsInfo2 *pInfo,
                                      uint32_t *pCount, VkSparseImageMemoryRequirements2 *pRequirements)
{
   *pCount = 0;
}

VKAPI_ATTR void VKAPI_CALL
ivk_GetDeviceImageSparseMemoryRequirements(VkDevice device, const VkDeviceImageMemoryRequirements *pInfo,
                                           uint32_t *pCount, VkSparseImageMemoryRequirements2 *pRequirements)
{
   *pCount = 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_BindImageMemory2(VkDevice device, uint32_t bindInfoCount, const VkBindImageMemoryInfo *pBindInfos)
{
   for (unsigned i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(ivk_image, image, pBindInfos[i].image);
      VK_FROM_HANDLE(ivk_device_memory, memory, pBindInfos[i].memory);
      VkDeviceSize offset = pBindInfos[i].memoryOffset;
      if (!memory) {
         const VkBindImageMemorySwapchainInfoKHR *swapchain =
            vk_find_struct_const(pBindInfos[i].pNext, BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR);
         assert(swapchain && swapchain->swapchain != VK_NULL_HANDLE);
         memory = ivk_device_memory_from_handle(wsi_common_get_memory(swapchain->swapchain,
                                                                     swapchain->imageIndex));
         offset = 0;
      }
      image->address = memory->address + offset;
      const VkBindMemoryStatus *status = vk_find_struct_const(pBindInfos[i].pNext, BIND_MEMORY_STATUS);
      if (status)
         *status->pResult = VK_SUCCESS;
   }
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ivk_GetImageSubresourceLayout(VkDevice device, VkImage _image,
                              const VkImageSubresource *pSubresource, VkSubresourceLayout *pLayout)
{
   VK_FROM_HANDLE(ivk_image, image, _image);
   unsigned plane = ivk_image_aspect_plane(image, pSubresource->aspectMask);
   const struct ivk_image_level *l = ivk_image_plane_level_const(image, plane, pSubresource->mipLevel);
   VkExtent3D extent = vk_image_mip_level_extent(&image->vk, pSubresource->mipLevel);
   *pLayout = (VkSubresourceLayout){.offset = l->offset + l->layer_stride * pSubresource->arrayLayer,
                                   .size = l->layer_stride * extent.depth,
                                   .rowPitch = l->row_stride, .arrayPitch = l->layer_stride,
                                   .depthPitch = l->layer_stride};
}

VKAPI_ATTR void VKAPI_CALL
ivk_GetImageSubresourceLayout2(VkDevice device, VkImage image,
                               const VkImageSubresource2 *subresource, VkSubresourceLayout2 *layout)
{
   ivk_GetImageSubresourceLayout(device, image, &subresource->imageSubresource,
                                &layout->subresourceLayout);
}

VKAPI_ATTR void VKAPI_CALL
ivk_GetDeviceImageSubresourceLayout(VkDevice _device,
                                    const VkDeviceImageSubresourceInfo *info,
                                    VkSubresourceLayout2 *layout)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   struct ivk_image image = {0};
   vk_image_init(&device->vk, &image.vk, info->pCreateInfo);
   if (ivk_image_layout(&image))
      ivk_GetImageSubresourceLayout(_device, ivk_image_to_handle(&image),
                                   &info->pSubresource->imageSubresource,
                                   &layout->subresourceLayout);
   else
      layout->subresourceLayout = (VkSubresourceLayout){0};
   vk_image_finish(&image.vk);
}

VKAPI_ATTR void VKAPI_CALL
ivk_GetRenderingAreaGranularity(VkDevice device, const VkRenderingAreaInfo *info,
                                VkExtent2D *granularity)
{
   *granularity = (VkExtent2D){1, 1};
}

unsigned
ivk_image_aspect_plane(const struct ivk_image *image, VkImageAspectFlags aspect)
{
   if (vk_format_get_plane_count(image->vk.format) == 1)
      return 0;
   assert(aspect == VK_IMAGE_ASPECT_PLANE_0_BIT || aspect == VK_IMAGE_ASPECT_PLANE_1_BIT ||
          aspect == VK_IMAGE_ASPECT_PLANE_2_BIT);
   return __builtin_ctz((unsigned)aspect) - __builtin_ctz(VK_IMAGE_ASPECT_PLANE_0_BIT);
}

ir_address
ivk_image_plane_address(const struct ivk_image *image, unsigned plane, unsigned level,
                         unsigned layer, const VkOffset3D *offset)
{
   const struct ivk_image_level *l = ivk_image_plane_level_const(image, plane, level);
   const struct util_format_description *desc =
      vk_format_description(vk_format_get_plane_format(image->vk.format, plane));
   return image->address + l->offset + l->layer_stride * (layer + offset->z) +
          l->row_stride * (offset->y / desc->block.height) +
          (uint64_t)(offset->x / desc->block.width) * image->vk.samples * (desc->block.bits / 8);
}

ir_address
ivk_image_address(const struct ivk_image *image, unsigned level, unsigned layer, const VkOffset3D *offset)
{
   return ivk_image_plane_address(image, 0, level, layer, offset);
}
