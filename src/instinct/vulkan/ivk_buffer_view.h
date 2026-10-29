/* SPDX-License-Identifier: MIT */
#ifndef IVK_BUFFER_VIEW_H
#define IVK_BUFFER_VIEW_H
#include "ivk_private.h"
#include "vk_buffer_view.h"
#include "ir_texture.h"
struct ivk_buffer_view {
   struct vk_buffer_view vk;
   struct ir_texture texture;
};
VK_DEFINE_NONDISP_HANDLE_CASTS(ivk_buffer_view, vk.base, VkBufferView, VK_OBJECT_TYPE_BUFFER_VIEW)
#endif
