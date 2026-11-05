/* SPDX-License-Identifier: MIT */
#ifndef IR_DEBUG_H
#define IR_DEBUG_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum ir_debug_flags {
   IR_DEBUG_COMPILE = 1u << 0,  /* compile/module logs */
   IR_DEBUG_PROFILE = 1u << 1,  /* per-frame profile */
   IR_DEBUG_GENERIC = 1u << 2,  /* generic-module usage report */
   IR_DEBUG_RT      = 1u << 3,  /* RT stack/LDS/sample-split report */
   IR_DEBUG_NIR     = 1u << 4,  /* print RT megakernel NIR */
};

uint32_t ir_debug_flags(void);

static inline bool
ir_debug(enum ir_debug_flags f)
{
   return ir_debug_flags() & f;
}

#ifdef __cplusplus
}
#endif
#endif
