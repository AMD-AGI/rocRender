/* SPDX-License-Identifier: MIT */
#ifndef IVK_SHADER_H
#define IVK_SHADER_H
#include "ivk_private.h"
#include "vk_shader.h"
struct ivk_shader {
   struct vk_shader vk;
   struct ir_shader *core;
   uint32_t block[3];
};
extern const struct vk_device_shader_ops ivk_device_shader_ops;
#endif
