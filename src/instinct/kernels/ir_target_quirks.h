/* SPDX-License-Identifier: MIT */
#ifndef IR_TARGET_QUIRKS_H
#define IR_TARGET_QUIRKS_H

#ifndef IR_LLVM_MAJOR
#define IR_LLVM_MAJOR __clang_major__
#endif
/* Retain packed integer transport specialization on the affected processor
 * and on untested target/compiler combinations. No validated off entry yet. */
#if defined(__gfx950__) && IR_LLVM_MAJOR <= 22
#define IR_QUIRK_PACKED_DECODE 1
#elif defined(__gfx90a__) || defined(__gfx942__)
#define IR_QUIRK_PACKED_DECODE 1
#else
#define IR_QUIRK_PACKED_DECODE 1
#endif

#endif
