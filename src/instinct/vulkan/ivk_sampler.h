/* SPDX-License-Identifier: MIT */
#ifndef IVK_SAMPLER_H
#define IVK_SAMPLER_H
#include "ivk_private.h"
#include "ir_texture.h"
#include "vk_sampler.h"
struct ivk_sampler {
   struct vk_sampler vk;
   struct ir_sampler descriptor;
};
VK_DEFINE_NONDISP_HANDLE_CASTS(ivk_sampler, vk.base, VkSampler, VK_OBJECT_TYPE_SAMPLER)
#endif
