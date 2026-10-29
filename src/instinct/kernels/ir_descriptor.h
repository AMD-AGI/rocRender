/* SPDX-License-Identifier: MIT */
#ifndef IR_DESCRIPTOR_H
#define IR_DESCRIPTOR_H
#include "ir_texture.h"

/* Frontend-neutral root passed as uniform block zero after descriptor lowering.
 * Set addresses are opaque device tables; dynamic buffers have offsets applied
 * at record time and retain the original robust range. Graphics reuses this
 * header and lowering; graphics state is not part of the descriptor ABI.
 */
#define IR_MAX_DESCRIPTOR_SETS 8
#define IR_MAX_DYNAMIC_BUFFERS 32
#define IR_MAX_PUSH_CONSTANTS 256
struct ir_descriptor_root {
   unsigned long long sets[IR_MAX_DESCRIPTOR_SETS];
   struct ir_shader_buffer dynamic_buffers[IR_MAX_DYNAMIC_BUFFERS];
   unsigned char push[IR_MAX_PUSH_CONSTANTS];
};
#ifdef __cplusplus
static_assert(sizeof(ir_descriptor_root) == 832, "root descriptor ABI");
#else
_Static_assert(sizeof(struct ir_descriptor_root) == 832, "root descriptor ABI");
#endif
#endif
