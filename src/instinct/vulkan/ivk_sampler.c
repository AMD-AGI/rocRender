/* SPDX-License-Identifier: MIT */
#include "ivk_sampler.h"
#include "ivk_entrypoints.h"
#include "ir_state.h"

static_assert((unsigned)VK_COMPARE_OP_NEVER == IR_FUNC_NEVER &&
              (unsigned)VK_COMPARE_OP_LESS == IR_FUNC_LESS &&
              (unsigned)VK_COMPARE_OP_EQUAL == IR_FUNC_EQUAL &&
              (unsigned)VK_COMPARE_OP_LESS_OR_EQUAL == IR_FUNC_LEQUAL &&
              (unsigned)VK_COMPARE_OP_GREATER == IR_FUNC_GREATER &&
              (unsigned)VK_COMPARE_OP_NOT_EQUAL == IR_FUNC_NOTEQUAL &&
              (unsigned)VK_COMPARE_OP_GREATER_OR_EQUAL == IR_FUNC_GEQUAL &&
              (unsigned)VK_COMPARE_OP_ALWAYS == IR_FUNC_ALWAYS, "sampler comparison ABI");

static unsigned
ivk_wrap(VkSamplerAddressMode mode)
{
   switch (mode) {
   case VK_SAMPLER_ADDRESS_MODE_REPEAT: return IR_WRAP_REPEAT;
   case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT: return IR_WRAP_MIRROR;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE: return IR_WRAP_EDGE;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER: return IR_WRAP_BORDER;
   case VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE: return IR_WRAP_MIRROR_EDGE;
   default: UNREACHABLE("sampler address mode");
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_CreateSampler(VkDevice _device, const VkSamplerCreateInfo *pInfo,
                   const VkAllocationCallbacks *pAllocator, VkSampler *pSampler)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   struct ivk_sampler *sampler = vk_sampler_create(&device->vk, pInfo, pAllocator, sizeof(*sampler));
   if (!sampler)
      return vk_error(&device->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   sampler->descriptor = (struct ir_sampler){
      .wrap_s = ivk_wrap(pInfo->addressModeU), .wrap_t = ivk_wrap(pInfo->addressModeV),
      .wrap_r = ivk_wrap(pInfo->addressModeW),
      .min_linear = pInfo->minFilter == VK_FILTER_LINEAR,
      .mag_linear = pInfo->magFilter == VK_FILTER_LINEAR,
      .mip_filter = pInfo->mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR ? IR_MIP_LINEAR : IR_MIP_NEAREST,
      .unnormalized = pInfo->unnormalizedCoordinates,
      .compare = pInfo->compareEnable, .compare_func = pInfo->compareOp,
      .seamless_cube = true, .lod_bias = pInfo->mipLodBias,
      .min_lod = pInfo->minLod, .max_lod = pInfo->maxLod,
      .max_anisotropy = pInfo->anisotropyEnable ? pInfo->maxAnisotropy : 1.0f,
   };
   memcpy(sampler->descriptor.border, sampler->vk.border_color_value.float32,
          sizeof(sampler->descriptor.border));
   *pSampler = ivk_sampler_to_handle(sampler);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ivk_DestroySampler(VkDevice _device, VkSampler _sampler, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(ivk_device, device, _device);
   VK_FROM_HANDLE(ivk_sampler, sampler, _sampler);
   if (sampler)
      vk_sampler_destroy(&device->vk, pAllocator, &sampler->vk);
}
