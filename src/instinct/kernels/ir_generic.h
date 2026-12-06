/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

#ifndef IR_GENERIC_H
#define IR_GENERIC_H

/* A deliberately bounded straight-line32 shader evaluator. Unsupported NIR
 * remains on the exact specialized path; these are admission, not GL limits. */
#define IR_GENERIC_REGISTERS 256
#define IR_GENERIC_INSTRUCTIONS 2048
#define IR_GENERIC_ALU 0x10000u
#define IR_GENERIC_TEXTURE 0x20000u
#define IR_GENERIC_IMAGE 0x40000u
#define IR_GENERIC_CONTROL 0x30000u
#define IR_GENERIC_STACK 32

enum ir_generic_op {
   IR_GENERIC_CONST,
   IR_GENERIC_INPUT,
   IR_GENERIC_OUTPUT_LOAD,
   IR_GENERIC_OUTPUT_STORE,
   IR_GENERIC_UBO,
   IR_GENERIC_VERTEX_ID,
   IR_GENERIC_VERTEX_ZERO_ID,
   IR_GENERIC_INSTANCE_ID,
   IR_GENERIC_BASE_VERTEX,
   IR_GENERIC_BASE_INSTANCE,
   IR_GENERIC_SAMPLE_ID,
   IR_GENERIC_SAMPLE_POS,
   IR_GENERIC_SAMPLE_MASK,
   IR_GENERIC_FRONT,
   IR_GENERIC_POINT,
   IR_GENERIC_ZERO,
   IR_GENERIC_HELPER,
   IR_GENERIC_DEMOTE,
   IR_GENERIC_DEMOTE_IF,
   /* Keep existing opcode values for bytecode compatibility. Termination is
    * Mesa demote plus the permanent RETURN/halt mask transition. */
   IR_GENERIC_DDX = IR_GENERIC_DEMOTE_IF + 3,
   IR_GENERIC_DDY,
   IR_GENERIC_DDX_COARSE,
   IR_GENERIC_DDY_COARSE,
   IR_GENERIC_GS_INPUT = 64,
   IR_GENERIC_GS_EMIT_POINT, IR_GENERIC_GS_EMIT_LINE, IR_GENERIC_GS_EMIT_TRIANGLE,
   IR_GENERIC_GS_PRIMITIVE, IR_GENERIC_GS_INVOCATION, IR_GENERIC_GS_COUNTER,
   IR_GENERIC_CS_LOAD = 80,
   IR_GENERIC_CS_STORE,
   IR_GENERIC_CS_SIZE,
   IR_GENERIC_CS_LOCAL_ID,
   IR_GENERIC_CS_GROUP_ID,
   IR_GENERIC_CS_GROUP_COUNT,
   IR_GENERIC_CS_GROUP_SIZE,
   IR_GENERIC_CS_BASE_GROUP,
   IR_GENERIC_CS_LOCAL_INDEX,
   IR_GENERIC_CS_SHARED_LOAD = 89,
   IR_GENERIC_CS_SHARED_STORE,
   IR_GENERIC_CS_MEMORY_BARRIER,
   IR_GENERIC_CS_WORKGROUP_BARRIER,
   IR_GENERIC_CS_ATOMIC = 96,
   IR_GENERIC_CS_SHARED_ATOMIC = 128,
   IR_GENERIC_TESS_PARAM = 160, IR_GENERIC_TESS_VERTEX_PARAM, IR_GENERIC_TESS_VS_OUTPUTS,
   IR_GENERIC_TESS_GLOBAL_LOAD, IR_GENERIC_TESS_GLOBAL_CONSTANT, IR_GENERIC_TESS_GLOBAL_STORE,
   IR_GENERIC_TESS_PATCH_ID, IR_GENERIC_TESS_BASE_PATCH, IR_GENERIC_TESS_DOMAIN_ID,
   IR_GENERIC_TESS_MEMORY_BARRIER, IR_GENERIC_TESS_SUBGROUP_BARRIER,
   IR_GENERIC_BLOCK = IR_GENERIC_CONTROL,
   IR_GENERIC_IF, IR_GENERIC_ELSE, IR_GENERIC_ENDIF,
   IR_GENERIC_LOOP, IR_GENERIC_ENDLOOP, IR_GENERIC_BREAK,
   IR_GENERIC_CONTINUE, IR_GENERIC_RETURN, IR_GENERIC_PHI, IR_GENERIC_PHI_COMMIT,
};

/* Scalar register operands are offsets in an invocation's private register
 * file, not SSA IDs. Four unsigned immediates carry typed NIR metadata.
 * Texture instructions are followed by two operand records. Each records
 * eight operand words in src/imm. The FIRST record op/dst holds texture/sampler
 * descriptor offset register indices (~0u means absent); other records op/dst
 * are reserved zero. These records are data, not executable instructions. */
struct ir_generic_instruction {
   unsigned op, dst, src[4], imm[4];
};

struct ir_generic_shader {
   unsigned instructions, registers, derivatives, sample_mask;
   unsigned broadcast, reserved;
   unsigned long long inputs;
   struct ir_generic_instruction code[];
};

#ifdef __cplusplus
static_assert(sizeof(ir_generic_instruction) == 40 && sizeof(ir_generic_shader) == 32,
              "generic shader bytecode ABI");
#else
_Static_assert(sizeof(struct ir_generic_instruction) == 40 && sizeof(struct ir_generic_shader) == 32,
               "generic shader bytecode ABI");
#endif

#endif
