/* SPDX-License-Identifier: MIT */
#ifndef IR_BLIT_H
#define IR_BLIT_H
struct ir_blit_params {
   struct ir_texture src, dst;
   int src_offset[2][3], dst_offset[2][3];
   unsigned src_layer, dst_layer, layer_count, linear, dst_srgb;
   unsigned char dst_swizzle[4];
};
struct ir_resolve_params {
   struct ir_texture src, dst;
   unsigned src_offset[3], dst_offset[3], extent[3];
   unsigned mode, aspects, srgb;
};
#endif
