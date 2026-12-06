/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

/* Emit the supported NIR subset as HIP device functions. */
#include "ir_nir.h"
#include "ir_target.h"
#include "ir_debug.h"
#include "util/log.h"
#undef MESA_LOG_TAG
#define MESA_LOG_TAG "instinct"
#include "ir_generic.h"
#include "util/u_dynarray.h"
#include "ir_texture.h"
#include "ir_vertex.h"
#include "ir_raster.h"
#include "ir_state.h"
#include "ir_epoch.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_lower_blend.h"
#include "poly/nir/poly_nir.h"
#include "compiler/glsl_types.h"
#include "util/ralloc.h"
#include "util/set.h"
#include "util/u_debug.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <inttypes.h>

struct ir_generic_descriptors {
   nir_def *texture, *sampler;
};

struct ir_nir_emitter {
   char *text;
   size_t len, capacity;
   char *error;
   bool failed;
   bool derivatives;
   bool null_descriptors;
   bool rt_megakernel, rt_occupancy, rt_lean;
   bool draw_cull;
   /* Compute shader synchronizes workgroups through device-scope barriers. */
   bool device_coherent;
   nir_shader *nir;
   const struct ir_target *target;
   unsigned scratch_pad;
   struct ir_nir_resources resources;
   unsigned texture_mask, sampler_mask;
   bool generic;
   bool generic_external_global;
   struct ir_generic_shader **generic_output;
   struct hash_table *generic_descriptors;
   struct hash_table *uniform_descriptors;
   struct hash_table *descriptor_ranges;
   const char *constants_name;
   /* RT traversal node loops outlined into noinline functions
    * (ir_nir_plan_regions); region ids are 1-based, 0 = main function. */
   struct ir_nir_region *regions;
   unsigned region_count, region_next, region_depth;
   unsigned *region_parent, *region_stack;
   unsigned *block_start_region, *block_end_region;
   const char *function_name;
   char *region_functions;
};

struct ir_nir_region {
   /* SSA values / phi temporaries the region reads from, and writes for,
    * the main function. */
   struct util_dynarray in_defs, out_defs, in_phis, out_phis, consts;
   size_t text_begin;
   /* Begun by a lazy-input marker (stage regions, not traversal loops). */
   bool lazy;
};

static void
ir_nir_fail(struct ir_nir_emitter *e, const char *fmt, ...)
{
   if (e->failed)
      return;
   va_list ap;
   va_start(ap, fmt);
   char buf[512];
   vsnprintf(buf, sizeof(buf), fmt, ap);
   va_end(ap);
   e->failed = true;
   e->error = strdup(buf);
}

static void
ir_nir_printf(struct ir_nir_emitter *e, const char *fmt, ...)
{
   if (e->failed)
      return;
   va_list ap, copy;
   va_start(ap, fmt);
   va_copy(copy, ap);
   int n = vsnprintf(NULL, 0, fmt, copy);
   va_end(copy);
   if (n < 0) {
      va_end(ap);
      ir_nir_fail(e, "source formatting failed");
      return;
   }
   if ((size_t)n > SIZE_MAX - e->len - 1) {
      va_end(ap);
      ir_nir_fail(e, "generated source too large");
      return;
   }
   if (e->len + n + 1 > e->capacity) {
      size_t required = e->len + n + 1;
      size_t cap = required <= SIZE_MAX / 2 ? required * 2 : required;
      void *p = realloc(e->text, cap);
      if (!p) {
         va_end(ap);
         ir_nir_fail(e, "source allocation failed");
         return;
      }
      e->text = p;
      e->capacity = cap;
   }
   vsnprintf(e->text + e->len, e->capacity - e->len, fmt, ap);
   va_end(ap);
   e->len += n;
}

static const char *
ir_generic_number(unsigned value)
{
   static _Thread_local char text[8][32];
   static _Thread_local unsigned next;
   char *out = text[next++ % 8];
   snprintf(out, 32, "%uu", value);
   return out;
}

static void
ir_nir_source(char *dst, size_t size, nir_src src, unsigned component,
              char type)
{
   unsigned id = src.ssa->index;
   if (src.ssa->bit_size == 16 && type == 'f')
      snprintf(dst, size, "ir_half_to_float(s%u[%u])", id, component);
   else if ((src.ssa->bit_size == 8 || src.ssa->bit_size == 16) && type == 'i')
      snprintf(dst, size, "((int)(%s)s%u[%u])", src.ssa->bit_size == 8 ? "signed char" : "short", id, component);
   else if (src.ssa->bit_size == 64 && type == 'f')
      snprintf(dst, size, "__longlong_as_double((long long)s%u[%u])", id, component);
   else if (src.ssa->bit_size == 64 && type == 'i')
      snprintf(dst, size, "((long long)s%u[%u])", id, component);
   else if (type == 'f')
      snprintf(dst, size, "__uint_as_float(s%u[%u])", id, component);
   else if (type == 'i')
      snprintf(dst, size, "((int)s%u[%u])", id, component);
   else
      snprintf(dst, size, "s%u[%u]", id, component);
}

static bool
ir_nir_op_is(const char *op, const char *name)
{
   return strcmp(op, name) == 0;
}

struct ir_alu_expression {
   const char *name;
   const char *format;
};

static bool
ir_alu_expression(const char *op, char src[4][160], char *dst, size_t size)
{
   static const struct ir_alu_expression expressions[] = {
      { "fadd", "(%s + %s)" },
      { "fmul", "(%s * %s)" },
      { "fsub", "(%s - %s)" },
      { "fdiv", "(%s / %s)" },
      { "ffma", "fmaf(%s, %s, %s)" },
      { "fmin", "fminf(%s, %s)" },
      { "fmax", "fmaxf(%s, %s)" },
      { "fsat", "fminf(fmaxf(%s, 0.0f), 1.0f)" },
      { "fneg", "(-%s)" },
      { "fabs", "fabsf(%s)" },
      { "frcp", "(1.0f / %s)" },
      { "frsq", "rsqrtf(%s)" },
      { "fsqrt", "sqrtf(%s)" },
      { "fexp2", "exp2f(%s)" },
      { "flog2", "log2f(%s)" },
      { "fsin", "sinf(%s)" },
      { "fcos", "cosf(%s)" },
      { "ffloor", "floorf(%s)" },
      { "fceil", "ceilf(%s)" },
      { "ftrunc", "truncf(%s)" },
      { "fround_even", "nearbyintf(%s)" },
      { "fpow", "powf(%s, %s)" },
      { "flt32", "-(unsigned)(%s < %s)" },
      { "fge32", "-(unsigned)(%s >= %s)" },
      { "feq32", "-(unsigned)(%s == %s)" },
      { "fneu32", "-(unsigned)(%s != %s)" },
      { "flt", "-(unsigned)(%s < %s)" },
      { "fge", "-(unsigned)(%s >= %s)" },
      { "feq", "-(unsigned)(%s == %s)" },
      { "fneu", "-(unsigned)(%s != %s)" },
      { "ilt", "-(unsigned)(%s < %s)" },
      { "ige", "-(unsigned)(%s >= %s)" },
      { "ult", "-(unsigned)(%s < %s)" },
      { "uge", "-(unsigned)(%s >= %s)" },
      { "ieq", "-(unsigned)(%s == %s)" },
      { "ine", "-(unsigned)(%s != %s)" },
      { "iand", "(%s & %s)" },
      { "ior", "(%s | %s)" },
      { "ixor", "(%s ^ %s)" },
      { "inot", "(~%s)" },
      { "b2b1", "(%s != 0u)" },
      { "b2b32", "-(unsigned)(%s != 0u)" },
      { "b2f32", "(%s ? 1.0f : 0.0f)" },
      { "b2i32", "(%s ? 1u : 0u)" },
      { "i2f32", "((float)%s)" },
      { "u2f32", "((float)%s)" },
      { "f2i32", "((int)%s)" },
      { "f2u32", "((unsigned)%s)" },
      { "imin", "min(%s, %s)" },
      { "imax", "max(%s, %s)" },
      { "umin", "min(%s, %s)" },
      { "umax", "max(%s, %s)" },
      { "usub_sat", "(unsigned)max((long long)%s - (long long)%s, 0ll)" },
      { "ishr", "(%s >> (%s & 31))" },
   };

   for (unsigned i = 0; i < sizeof(expressions) / sizeof(expressions[0]);
        i++) {
      if (strcmp(op, expressions[i].name) == 0) {
         snprintf(dst, size, expressions[i].format, src[0], src[1], src[2]);
         return true;
      }
   }
   return false;
}

/* Local unsigned operands preserve wrapping semantics without signed overflow.
 * Division guards match NIR constant folding; invalid bit ranges return zero.
 */
static bool
ir_nir_emit_integer(struct ir_nir_emitter *e, nir_alu_instr *a)
{
   static const struct ir_alu_expression expressions[] = {
      { "sdot_4x8_iadd", "(unsigned)__builtin_amdgcn_sdot4(x, y, z, false)" },
      { "udot_4x8_uadd", "__builtin_amdgcn_udot4(x, y, z, false)" },
      { "sdot_4x8_iadd_sat", "(unsigned)__builtin_amdgcn_sdot4(x, y, z, true)" },
      { "udot_4x8_uadd_sat", "__builtin_amdgcn_udot4(x, y, z, true)" },
      { "udiv", "y == 0 ? 0u : x / y" },
      { "umod", "y == 0 ? 0u : x % y" },
      { "idiv", "y == 0 || (x == 0x80000000u && y == ~0u) ? 0u : "
                "(unsigned)((int)x / (int)y)" },
      { "irem", "y == 0 || (x == 0x80000000u && y == ~0u) ? 0u : "
                "(unsigned)((int)x % (int)y)" },
      { "imod", "y == 0 || (x == 0x80000000u && y == ~0u) ? 0u : "
                "(unsigned)((int)x % (int)y) + "
                "(((int)x % (int)y != 0 && ((x ^ y) >> 31)) ? y : 0u)" },
      { "bit_count", "__popc(x)" },
      { "bitfield_reverse", "__brev(x)" },
      { "find_lsb", "(unsigned)(__ffs((int)x) - 1)" },
      { "ufind_msb", "x ? 31u - __clz(x) : ~0u" },
      { "ifind_msb", "(x ^ ((int)x < 0 ? ~0u : 0u)) ? "
                     "31u - __clz(x ^ ((int)x < 0 ? ~0u : 0u)) : ~0u" },
      { "uclz", "x ? (unsigned)__clz(x) : 32u" },
      { "bitfield_select", "(x & y) | (~x & z)" },
      { "uadd_carry", "(x + y) < x" },
      { "usub_borrow", "x < y" },
      { "umul_high", "(unsigned)(((unsigned long long)x * y) >> 32)" },
      { "imul_high", "(unsigned)((unsigned long long)((long long)(int)x * (int)y) >> 32)" },
   };
   const nir_op_info *info = &nir_op_infos[a->op];

   for (unsigned i = 0; i < ARRAY_SIZE(expressions); i++) {
      if (strcmp(info->name, expressions[i].name))
         continue;
      unsigned bits = a->def.bit_size;
      bool divide = a->op == nir_op_idiv || a->op == nir_op_udiv ||
                    a->op == nir_op_irem || a->op == nir_op_imod || a->op == nir_op_umod;
      if (bits != 32 && !(divide && (bits == 8 || bits == 16)))
         return false;
      for (unsigned j = 0; j < info->num_inputs; j++) {
         if (a->src[j].src.ssa->bit_size != bits) {
            ir_nir_fail(e, "%s requires 32-bit operands", info->name);
            return true;
         }
      }
      for (unsigned c = 0; c < a->def.num_components; c++) {
         ir_nir_printf(e, "{\n");
         for (unsigned j = 0; j < info->num_inputs; j++) {
            char src[160];
            ir_nir_source(src, sizeof(src), a->src[j].src,
                          a->src[j].swizzle[c],
                          nir_alu_type_get_base_type(info->input_types[j]) == nir_type_int ? 'i' : 'u');
            ir_nir_printf(e, "unsigned %c = %s;\n", "xyzw"[j], src);
         }
         if (i < 4 && (!e->target || !(e->target->features & IR_TARGET_DOT4))) {
            /* The generic executor includes every supported ALU case, even
             * when NIR lowered dot4 out of the application's shader. */
            bool signed_dot = info->name[0] == 's';
            bool saturate = strstr(info->name, "_sat") != NULL;
            const char *byte_type = signed_dot ? "signed char" : "unsigned char";
            ir_nir_printf(e, "long long sum = %sz;\n", signed_dot ? "(int)" : "");
            ir_nir_printf(e, "for (unsigned j = 0; j < 4; j++) "
                             "sum += (%s)(x >> (j * 8)) * (%s)(y >> (j * 8));\n",
                          byte_type, byte_type);
            if (saturate)
               ir_nir_printf(e, "sum = sum < %s ? %s : sum > %s ? %s : sum;\n",
                             signed_dot ? "-2147483648ll" : "0ll",
                             signed_dot ? "-2147483648ll" : "0ll",
                             signed_dot ? "2147483647ll" : "4294967295ll",
                             signed_dot ? "2147483647ll" : "4294967295ll");
            ir_nir_printf(e, "s%u[%u] = (unsigned)sum;\n", a->def.index, c);
         } else {
            ir_nir_printf(e, "s%u[%u] = %s;\n", a->def.index, c,
                          expressions[i].format);
         }
         if (bits < 32)
            ir_nir_printf(e, "s%u[%u] &= %uu;\n", a->def.index, c, (1u << bits) - 1);
         ir_nir_printf(e, "}\n");
      }
      return true;
   }
   return false;
}

static void
ir_nir_emit_alu(struct ir_nir_emitter *e, nir_alu_instr *a)
{
   const nir_op_info *info = &nir_op_infos[a->op];
   const char *op = info->name;
   unsigned size = a->def.bit_size;

   if ((size == 8 || size == 16 || size == 32) && ir_nir_emit_integer(e, a))
      return;

   if (size != 64 && size != 32 && size != 16 && size != 8 && size != 1) {
      ir_nir_fail(e, "ALU %s: unsupported %u-bit result", op, size);
      return;
   }
   for (unsigned j = 0; j < info->num_inputs; j++) {
      unsigned bits = a->src[j].src.ssa->bit_size;
      if (bits != 64 && bits != 32 && bits != 16 && bits != 8 && bits != 1) {
         ir_nir_fail(e, "ALU %s: unsupported %u-bit source", op, bits);
         return;
      }
   }
   for (unsigned c = 0; c < a->def.num_components; c++) {
      char v[4][160] = { { 0 } }, expr[2048] = { 0 };
      bool float_result =
          nir_alu_type_get_base_type(info->output_type) == nir_type_float;
      for (unsigned j = 0; j < info->num_inputs && j < 4; j++) {
         nir_alu_type type = nir_alu_type_get_base_type(info->input_types[j]);
         ir_nir_source(v[j], sizeof(v[j]), a->src[j].src,
                       a->src[j].swizzle[c],
                       type == nir_type_float ? 'f'
                       : type == nir_type_int ? 'i'
                                              : 'u');
      }
      bool wide_float = float_result ? size == 64 :
                        info->num_inputs && a->src[0].src.ssa->bit_size == 64 &&
                        nir_alu_type_get_base_type(info->input_types[0]) == nir_type_float;
      if (a->op == nir_op_pack_half_2x16_split) {
         snprintf(expr, sizeof(expr), "(ir_float_to_half(%s) | (ir_float_to_half(%s) << 16))", v[0], v[1]);
         float_result = false;
      } else if (a->op == nir_op_unpack_half_x_dxil) {
         snprintf(expr, sizeof(expr), "ir_half_to_float(%s & 0xffffu)", v[0]);
      } else if (a->op == nir_op_frexp_exp || a->op == nir_op_frexp_sig) {
         ir_nir_printf(e, "{ int exponent; %s value = %s(%s, &exponent); "
                          "s%u[%u] = %s; }\n",
                       wide_float ? "double" : "float", wide_float ? "frexp" : "frexpf",
                       v[0], a->def.index, c,
                       a->op == nir_op_frexp_exp ? "(unsigned)exponent" :
                       wide_float ? "(unsigned long long)__double_as_longlong(value)" :
                       size == 16 ? "ir_float_to_half(value)" : "__float_as_uint(value)");
         continue;
      } else if (a->op == nir_op_pack_32_2x16_split) {
         snprintf(expr, sizeof(expr), "(%s | (%s << 16))", v[0], v[1]);
         float_result = false;
      } else if (a->op == nir_op_unpack_32_2x16_split_x ||
                 a->op == nir_op_unpack_32_2x16_split_y) {
         snprintf(expr, sizeof(expr), "((%s >> %u) & 0xffffu)", v[0],
                  a->op == nir_op_unpack_32_2x16_split_y ? 16 : 0);
         float_result = false;
      } else if (a->op == nir_op_pack_64_2x32_split) {
         snprintf(expr, sizeof(expr), "((unsigned long long)%s | ((unsigned long long)%s << 32))", v[0], v[1]);
         float_result = false;
      } else if (a->op == nir_op_unpack_64_2x32_split_x ||
                 a->op == nir_op_unpack_64_2x32_split_y) {
         snprintf(expr, sizeof(expr), "(%s >> %u)", v[0],
                  a->op == nir_op_unpack_64_2x32_split_y ? 32 : 0);
         float_result = false;
      } else if ((a->op == nir_op_imul_high || a->op == nir_op_umul_high) &&
                 (size == 8 || size == 16)) {
         snprintf(expr, sizeof(expr), "((unsigned)((%s)%s * (%s)%s) >> %u)",
                  a->op == nir_op_imul_high ? "int" : "unsigned", v[0],
                  a->op == nir_op_imul_high ? "int" : "unsigned", v[1], size);
      } else if (a->op == nir_op_imul_2x32_64 || a->op == nir_op_umul_2x32_64) {
         snprintf(expr, sizeof(expr), a->op == nir_op_imul_2x32_64 ?
                  "((long long)%s * (long long)%s)" :
                  "((unsigned long long)%s * (unsigned long long)%s)", v[0], v[1]);
      } else if (a->op == nir_op_f2f64 || a->op == nir_op_i2f64 || a->op == nir_op_u2f64) {
         snprintf(expr, sizeof(expr), "((double)%s)", v[0]);
      } else if ((a->op == nir_op_f2f16 || a->op == nir_op_f2f16_rtne) &&
                 a->src[0].src.ssa->bit_size == 64) {
         snprintf(expr, sizeof(expr), "ir_double_to_half(%s)", v[0]);
         float_result = false;
      } else if (a->op == nir_op_f2f16_rtne) {
         snprintf(expr, sizeof(expr), "((float)%s)", v[0]);
      } else if (a->op == nir_op_i2f16 || a->op == nir_op_u2f16) {
         snprintf(expr, sizeof(expr), "((float)%s)", v[0]);
      } else if (a->op == nir_op_f2f32 || a->op == nir_op_f2f16) {
         snprintf(expr, sizeof(expr), "((float)%s)", v[0]);
      } else if (a->op == nir_op_f2i16 || a->op == nir_op_f2i8) {
         snprintf(expr, sizeof(expr), "((int)%s)", v[0]);
      } else if (a->op == nir_op_f2u16 || a->op == nir_op_f2u8) {
         snprintf(expr, sizeof(expr), "((unsigned)%s)", v[0]);
      } else if (a->op == nir_op_f2i64) {
         snprintf(expr, sizeof(expr), "((long long)%s)", v[0]);
      } else if (a->op == nir_op_f2u64) {
         snprintf(expr, sizeof(expr), "((unsigned long long)%s)", v[0]);
      } else if (a->op == nir_op_i2i64 || a->op == nir_op_u2u64 ||
                 a->op == nir_op_i2i32 || a->op == nir_op_u2u32 ||
                 a->op == nir_op_i2i16 || a->op == nir_op_u2u16 ||
                 a->op == nir_op_i2i8 || a->op == nir_op_u2u8) {
         snprintf(expr, sizeof(expr), "%s", v[0]);
      } else if (a->op == nir_op_b2f64 || a->op == nir_op_b2i64 ||
                 a->op == nir_op_b2f16 || a->op == nir_op_b2i16 || a->op == nir_op_b2i8) {
         snprintf(expr, sizeof(expr), "(%s ? 1 : 0)", v[0]);
      } else if (a->op == nir_op_usub_sat && size == 64) {
         ir_nir_source(v[0], sizeof(v[0]), a->src[0].src, a->src[0].swizzle[c], 'u');
         ir_nir_source(v[1], sizeof(v[1]), a->src[1].src, a->src[1].swizzle[c], 'u');
         snprintf(expr, sizeof(expr), "(%s < %s ? 0ull : %s - %s)", v[0], v[1], v[0], v[1]);
      } else if (a->op == nir_op_ishr) {
         snprintf(expr, sizeof(expr), "(%s >> (%s & %uu))", v[0], v[1], size - 1);
      } else if (ir_nir_op_is(op, "mov")) {
         ir_nir_source(expr, sizeof(expr), a->src[0].src,
                       a->src[0].swizzle[c], 'u');
         float_result = false;
      } else if (strncmp(op, "vec", 3) == 0 &&
                 info->num_inputs == a->def.num_components) {
         ir_nir_source(expr, sizeof(expr), a->src[c].src,
                       a->src[c].swizzle[0], 'u');
         float_result = false;
      } else if (ir_nir_op_is(op, "iadd") || ir_nir_op_is(op, "isub") ||
                 ir_nir_op_is(op, "imul") || ir_nir_op_is(op, "ishl") ||
                 ir_nir_op_is(op, "ushr")) {
         for (unsigned j = 0; j < 2; j++)
            ir_nir_source(v[j], sizeof(v[j]), a->src[j].src,
                          a->src[j].swizzle[c], 'u');
         const char *symbol = ir_nir_op_is(op, "iadd")   ? "+"
                              : ir_nir_op_is(op, "isub") ? "-"
                              : ir_nir_op_is(op, "imul") ? "*"
                              : ir_nir_op_is(op, "ishl") ? "<<"
                                                         : ">>";
         if (a->op == nir_op_ishl || a->op == nir_op_ushr)
            snprintf(expr, sizeof(expr), "(%s %s (%s & %uu))", v[0], symbol, v[1], size - 1);
         else
            snprintf(expr, sizeof(expr), "(%s %s %s)", v[0], symbol, v[1]);
      } else if (a->op == nir_op_extract_u8 || a->op == nir_op_extract_i8 ||
                 a->op == nir_op_extract_u16 || a->op == nir_op_extract_i16) {
         unsigned width = a->op == nir_op_extract_u8 || a->op == nir_op_extract_i8 ? 8 : 16;
         bool sign = a->op == nir_op_extract_i8 || a->op == nir_op_extract_i16;
         for (unsigned j = 0; j < 2; j++)
            ir_nir_source(v[j], sizeof(v[j]), a->src[j].src,
                          a->src[j].swizzle[c], 'u');
         if (sign)
            snprintf(expr, sizeof(expr), "((int)((%s >> ((%s * %uu) & 31u)) << %u) >> %u)",
                     v[0], v[1], width, 32 - width, 32 - width);
         else
            snprintf(expr, sizeof(expr), "((%s >> ((%s * %uu) & 31u)) & %uu)",
                     v[0], v[1], width, (1u << width) - 1);
      } else if (ir_nir_op_is(op, "ineg")) {
         ir_nir_source(v[0], sizeof(v[0]), a->src[0].src,
                       a->src[0].swizzle[c], 'u');
         snprintf(expr, sizeof(expr), "(0u - %s)", v[0]);
      } else if (ir_nir_op_is(op, "fsign")) {
         snprintf(expr, sizeof(expr),
                  "(isnan(%s) ? 0.0f : (%s == 0.0f ? %s : (%s > 0.0f ? 1.0f : -1.0f)))",
                  v[0], v[0], v[0], v[0]);
      } else if (ir_nir_op_is(op, "bcsel")) {
         for (unsigned j = 0; j < 3; j++)
            ir_nir_source(v[j], sizeof(v[j]), a->src[j].src,
                          a->src[j].swizzle[c], 'u');
         snprintf(expr, sizeof(expr), "(%s ? %s : %s)", v[0], v[1], v[2]);
         float_result = false;
      } else if (!ir_alu_expression(op, v, expr, sizeof(expr))) {
         ir_nir_fail(e, "unsupported ALU operation: %s", op);
         return;
      }
      if (wide_float) {
         static const char *const funcs[][2] = {
            {"fmaf", "fma"}, {"fminf", "fmin"}, {"fmaxf", "fmax"},
            {"fabsf", "fabs"}, {"rsqrtf", "rsqrt"}, {"sqrtf", "sqrt"},
            {"exp2f", "exp2"}, {"log2f", "log2"}, {"sinf", "sin"},
            {"cosf", "cos"}, {"floorf", "floor"}, {"ceilf", "ceil"},
            {"truncf", "trunc"}, {"nearbyintf", "nearbyint"}, {"powf", "pow"},
         };
         for (unsigned j = 0; j < ARRAY_SIZE(funcs); j++) {
            char *at;
            while ((at = strstr(expr, funcs[j][0]))) {
               size_t old = strlen(funcs[j][0]), len = strlen(funcs[j][1]);
               memcpy(at, funcs[j][1], len);
               memmove(at + len, at + old, strlen(at + old) + 1);
            }
         }
      }
      bool no_contract = nir_alu_instr_no_contract(a);
      bool no_reassoc = nir_alu_instr_no_reassoc(a);
      if (no_contract || no_reassoc) {
         ir_nir_printf(e, "{\n");
         if (no_contract)
            ir_nir_printf(e, "#pragma clang fp contract(off)\n");
         if (no_reassoc)
            ir_nir_printf(e, "#pragma clang fp reassociate(off)\n");
      }
      ir_nir_printf(e, "s%u[%u] = %s(%s));\n", a->def.index, c,
                    float_result ? (size == 64 ? "(unsigned long long)__double_as_longlong(" :
                                    size == 16 ? "ir_float_to_half(" : "__float_as_uint(") :
                                   (size == 64 ? "(unsigned long long)(" : "(unsigned)("), expr);
      if (size == 1 || size == 8 || size == 16)
         ir_nir_printf(e, "s%u[%u] &= %uu;\n", a->def.index, c,
                       size == 1 ? 1 : (1u << size) - 1);
      if (no_contract || no_reassoc)
         ir_nir_printf(e, "}\n");
   }
}

static const char *
ir_nir_atomic_function(struct ir_nir_emitter *e, nir_atomic_op op, bool *sign, bool *swap)
{
   *sign = *swap = false;
   switch (op) {
   case nir_atomic_op_iadd:
   case nir_atomic_op_fadd: return "atomicAdd";
   case nir_atomic_op_imin: *sign = true; return "atomicMin";
   case nir_atomic_op_imax: *sign = true; return "atomicMax";
   case nir_atomic_op_umin: return "atomicMin";
   case nir_atomic_op_umax: return "atomicMax";
   case nir_atomic_op_iand: return "atomicAnd";
   case nir_atomic_op_ior: return "atomicOr";
   case nir_atomic_op_ixor: return "atomicXor";
   case nir_atomic_op_xchg: return "atomicExch";
   case nir_atomic_op_cmpxchg: *swap = true; return "atomicCAS";
   default: ir_nir_fail(e, "unsupported atomic operation"); return NULL;
   }
}

/* HIP pointee type for an integer/float atomic of the given width. */
static const char *
ir_nir_atomic_type(unsigned bits, bool sign, bool float_atomic)
{
   if (bits == 64)
      return sign ? "long long" : "unsigned long long";
   return float_atomic ? "float" : sign ? "int" : "unsigned";
}

static bool
ir_nir_emit_image(struct ir_nir_emitter *e, nir_intrinsic_instr *in)
{
   bool store = false, atomic = false, size = false, samples = false;
   switch (in->intrinsic) {
   case nir_intrinsic_image_load:
   case nir_intrinsic_bindless_image_load: break;
   case nir_intrinsic_image_store:
   case nir_intrinsic_bindless_image_store: store = true; break;
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap: atomic = true; break;
   case nir_intrinsic_image_size:
   case nir_intrinsic_bindless_image_size: size = true; break;
   case nir_intrinsic_image_samples:
   case nir_intrinsic_bindless_image_samples: samples = true; break;
   default: return false;
   }
   /* Image side effects are suppressed for helper/demoted invocations. */
   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(in);
   unsigned bits = store ? in->src[3].ssa->bit_size : in->def.bit_size;
   if ((bits != 32 && !(bits == 64 && !size && !samples)) ||
       (!store && (in->def.num_components > 4 || (atomic && in->def.num_components != 1))) ||
       (store && in->src[3].ssa->num_components != 4) ||
       (dim != GLSL_SAMPLER_DIM_1D && dim != GLSL_SAMPLER_DIM_2D &&
        dim != GLSL_SAMPLER_DIM_3D && dim != GLSL_SAMPLER_DIM_RECT &&
        dim != GLSL_SAMPLER_DIM_BUF && dim != GLSL_SAMPLER_DIM_CUBE &&
        dim != GLSL_SAMPLER_DIM_MS)) {
      ir_nir_fail(e, "images require supported dimensions/32- or 64-bit data");
      return true;
   }
   char v[4][128], index[128];
   ir_nir_source(index, sizeof(index), in->src[0], 0, 'u');
   e->resources.images = UINT32_MAX;
   bool bindless = in->src[0].ssa->bit_size == 64;
   if (bindless) {
      ir_nir_printf(e, "{ unsigned long long descriptor = %s; const ir_texture image = descriptor ? *(const ir_texture*)descriptor : ir_texture{};\n", index);
   } else {
      ir_nir_printf(e, "{ unsigned long long index = (unsigned long long)%s + %s; const ir_texture image = index < IR_MAX_IMAGES ? resources->images[index] : ir_texture{};\n", index, e->generic ? "ins.imm[0]" : ir_generic_number(nir_intrinsic_range_base(in)));
   }
   if (!size && !samples && !atomic && !nir_src_is_const(in->src[store ? 4 : 3])) {
      ir_nir_fail(e, "dynamic image LOD is unsupported");
      return true;
   }
   if (!size && !samples && !atomic && nir_src_as_uint(in->src[store ? 4 : 3]) != 0) {
      ir_nir_fail(e, "nonzero image LOD is unsupported");
      return true;
   }
   unsigned id = in->def.index;
   if (size) {
      const char *dimensions[3] = {"image.levels[0].width", "image.levels[0].height", "image.levels[0].depth"};
      if (nir_intrinsic_image_array(in))
         dimensions[dim == GLSL_SAMPLER_DIM_1D ? 1 : 2] = dim == GLSL_SAMPLER_DIM_CUBE ? "image.layers / 6" : "image.layers";
      for (unsigned c = 0; c < in->def.num_components; c++)
         ir_nir_printf(e, "s%u[%u] = %s;\n", id, c, c < 3 ? dimensions[c] : "0u");
   } else if (samples) {
      ir_nir_printf(e, "s%u[0] = image.sample_count;\n", id);
   } else {
      unsigned coords = nir_image_intrinsic_coord_components(in);
      for (unsigned c = 0; c < 3; c++) {
         if (c < coords)
            ir_nir_source(v[c], sizeof(v[c]), in->src[1], c, 'i');
         else
            snprintf(v[c], sizeof(v[c]), "0");
      }
      if (dim == GLSL_SAMPLER_DIM_1D && nir_intrinsic_image_array(in)) {
         snprintf(v[2], sizeof(v[2]), "%s", v[1]);
         snprintf(v[1], sizeof(v[1]), "0");
      }
      char sample[128] = "0";
      if (dim == GLSL_SAMPLER_DIM_MS)
         ir_nir_source(sample, sizeof(sample), in->src[2], 0, 'i');
      ir_nir_printf(e, "unsigned char *ptr = ir_image_pointer(image, %s, %s, %s, %s);\n", v[0], v[1], v[2], sample);
      if (store || atomic)
         e->resources.writes_memory = true;
      if (atomic) {
         bool sign, swap;
         const char *fn = ir_nir_atomic_function(e, nir_intrinsic_atomic_op(in), &sign, &swap);
         if (!fn) return true;
         const char *type = ir_nir_atomic_type(bits, sign, false);
         ir_nir_source(v[0], sizeof(v[0]), in->src[3], 0, sign ? 'i' : 'u');
         ir_nir_printf(e, "s%u[0] = !(helper || demoted) && ir_image_atomic_valid<%s>(image, ptr, %s) ? %s((%s*)ptr, %s", id,
                       type, nir_intrinsic_atomic_op(in) == nir_atomic_op_xchg ? "true" : "false",
                       fn, type, v[0]);
         if (swap) {
            ir_nir_source(v[0], sizeof(v[0]), in->src[4], 0, 'u');
            ir_nir_printf(e, ", %s", v[0]);
         }
         ir_nir_printf(e, ") : 0u;\n");
      } else if (bits == 64 && store) {
         ir_nir_source(v[0], sizeof(v[0]), in->src[3], 0, 'u');
         ir_nir_printf(e, "if (!(helper || demoted)) ir_image_store64(image, ptr, %s);\n", v[0]);
      } else if (bits == 64) {
         /* Like ir_image_load: null descriptors read all-zero, others (r,0,0,1). */
         for (unsigned c = 0; c < in->def.num_components; c++)
            ir_nir_printf(e, "s%u[%u] = %s;\n", id, c,
                          c == 0 ? "ir_image_load64(image, ptr)" :
                          c == 3 ? "(image.levels[0].address ? 1ull : 0ull)" : "0ull");
      } else if (store) {
         for (unsigned c = 0; c < 4; c++)
            ir_nir_source(v[c], sizeof(v[c]), in->src[3], c, 'f');
         ir_nir_printf(e, "if (!(helper || demoted)) ir_image_store(image, ptr, make_float4(%s, %s, %s, %s));\n", v[0], v[1], v[2], v[3]);
      } else {
         ir_nir_printf(e, "float4 value = ir_image_load(image, ptr);\n");
         for (unsigned c = 0; c < in->def.num_components; c++)
            ir_nir_printf(e, "s%u[%u] = __float_as_uint(value.%c);\n", id, c, "xyzw"[c]);
      }
   }
   ir_nir_printf(e, "}\n");
   return true;
}

/* NIR global operations can also dereference generic/private pointers (notably
 * the stack-local poly tess/vertex parameter structs). Only specialize proven
 * device addresses; unknown instructions, local/shared/scratch derefs, mixed
 * selects/phis and chains reaching the depth limit retain flat accesses.
 * Rooted loop-carried phis are allowed only after checking all incoming edges.
 *
 * Global roots: absolute 64-bit constants, addresses read from global/UBO/
 * SSBO/push/constant memory, and explicit device descriptor/SBT/base pointers.
 * Packed 32-bit halves must BOTH have that provenance. load_vs_outputs_poly
 * is an output-slot bitmask (vp.outputs = cmd.vs_outputs), NOT an address.
 * Offset expressions are not pointer roots: a widened <=32-bit integer, or
 * its constant scaling/shift, may be added to a pointer without changing its
 * provenance. Never ignore a second unknown 64-bit pointer in an addition.
 * Memory-loaded addresses follow the device-address ABI; loading a pointer
 * does not imply that the memory containing the pointer was itself global.
 */
#define IR_NIR_ADDRESS_DEPTH 32

static bool
ir_nir_address_is_offset(nir_def *def, unsigned depth)
{
   if (depth >= IR_NIR_ADDRESS_DEPTH)
      return false;
   if (def->bit_size < 64 || nir_def_instr(def)->type == nir_instr_type_load_const)
      return true;
   if (nir_def_instr(def)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(def));
   nir_def *a = alu->src[0].src.ssa;
   switch (alu->op) {
   case nir_op_mov:
   case nir_op_u2u64:
   case nir_op_i2i64:
      return ir_nir_address_is_offset(a, depth + 1);
   case nir_op_iadd:
      return ir_nir_address_is_offset(a, depth + 1) &&
             ir_nir_address_is_offset(alu->src[1].src.ssa, depth + 1);
   case nir_op_imul:
      if (nir_src_is_const(alu->src[0].src))
         return ir_nir_address_is_offset(alu->src[1].src.ssa, depth + 1);
      return nir_src_is_const(alu->src[1].src) &&
             ir_nir_address_is_offset(a, depth + 1);
   case nir_op_ishl:
      return nir_src_is_const(alu->src[1].src) &&
             ir_nir_address_is_offset(a, depth + 1);
   /* A 32x32->64 product of two 32-bit values (index * stride) cannot carry
    * a 64-bit pointer, so it is always an offset. */
   case nir_op_umul_2x32_64:
   case nir_op_imul_2x32_64:
      return true;
   default:
      return false;
   }
}

static bool
ir_nir_address_is_global_recurse(nir_def *addr, nir_def **path, unsigned depth, bool *root, bool rt)
{
   /* Loop-carried pointer phis commonly feed themselves in RT traversal.
    * Check every incoming edge, but do not mistake a backedge for an unknown
    * root. The wrapper also requires an actual global terminal, so a cycle
    * alone cannot establish provenance. Unknown incoming values still fail.
    */
   for (unsigned i = 0; i < depth; i++) {
      if (path[i] == addr)
         return true;
   }
   if (depth >= IR_NIR_ADDRESS_DEPTH)
      return false;
   path[depth] = addr;
   nir_instr *instr = nir_def_instr(addr);
   switch (instr->type) {
   case nir_instr_type_load_const:
      /* Also accept constant halves when reconstructing an absolute address. */
      *root = true;
      return true;
   case nir_instr_type_intrinsic:
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
      /* RT megakernel: every 64-bit address it dereferences is a Vulkan
       * device address (buffer references, acceleration structures, SBT,
       * driver buffers); it has no stack-local generic pointers. A value
       * read from its RT stack (e.g. a recorded query's acceleration
       * structure) follows the device-address ABI like one read from global
       * memory, and a subgroup move keeps its value's provenance. */
      case nir_intrinsic_load_scratch:
         if (!rt)
            return false;
         *root = true;
         return true;
      case nir_intrinsic_shuffle:
      case nir_intrinsic_read_invocation:
      case nir_intrinsic_read_first_invocation:
         return rt && ir_nir_address_is_global_recurse(nir_instr_as_intrinsic(instr)->src[0].ssa, path, depth + 1,
                                                       root, rt);
      case nir_intrinsic_load_global:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_ubo_vec4:
      case nir_intrinsic_load_ssbo:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_constant:
      case nir_intrinsic_load_vulkan_descriptor:
      case nir_intrinsic_load_global_base_ptr:
      case nir_intrinsic_load_constant_base_ptr:
      case nir_intrinsic_load_shader_record_ptr:
      case nir_intrinsic_load_sbt_base_amd:
      case nir_intrinsic_load_const_buf_base_addr_lvp:
         *root = true;
         return true;
      default:
         return false;
      }
   case nir_instr_type_undef:
      /* An undefined pointer is never validly dereferenced, so it is neutral
       * when joined with other sources (phi/bcsel): it adopts their class.
       * On its own it establishes no root, so a lone undef stays flat. */
      return true;
   case nir_instr_type_phi: {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      nir_foreach_phi_src(src, phi) {
         if (!ir_nir_address_is_global_recurse(src->src.ssa, path, depth + 1, root, rt))
            return false;
      }
      return !exec_list_is_empty(&phi->srcs);
   }
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      nir_def *a = alu->src[0].src.ssa;
      switch (alu->op) {
      case nir_op_mov:
      case nir_op_vec2:
      case nir_op_vec3:
      case nir_op_vec4:
         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
            if (!ir_nir_address_is_global_recurse(alu->src[i].src.ssa, path, depth + 1, root, rt))
               return false;
         }
         return true;
      case nir_op_pack_64_2x32:
      case nir_op_unpack_64_2x32:
      case nir_op_unpack_64_2x32_split_x:
      case nir_op_unpack_64_2x32_split_y:
         return ir_nir_address_is_global_recurse(a, path, depth + 1, root, rt);
      case nir_op_pack_64_2x32_split:
         return ir_nir_address_is_global_recurse(a, path, depth + 1, root, rt) &&
                ir_nir_address_is_global_recurse(alu->src[1].src.ssa, path, depth + 1, root, rt);
      case nir_op_bcsel:
         return ir_nir_address_is_global_recurse(alu->src[1].src.ssa, path, depth + 1, root, rt) &&
                ir_nir_address_is_global_recurse(alu->src[2].src.ssa, path, depth + 1, root, rt);
      case nir_op_iadd: {
         nir_def *b = alu->src[1].src.ssa;
         bool a_offset = ir_nir_address_is_offset(a, depth + 1);
         bool b_offset = ir_nir_address_is_offset(b, depth + 1);
         if (a_offset != b_offset)
            return ir_nir_address_is_global_recurse(a_offset ? b : a, path, depth + 1, root, rt);
         return ir_nir_address_is_global_recurse(a, path, depth + 1, root, rt) &&
                ir_nir_address_is_global_recurse(b, path, depth + 1, root, rt);
      }
      /* Widening an offset alone does not turn it into a pointer. */
      case nir_op_u2u64:
      case nir_op_i2i64:
         return a->bit_size == 64 &&
                ir_nir_address_is_global_recurse(a, path, depth + 1, root, rt);
      default:
         return false;
      }
   }
   default:
      return false;
   }
}

static bool
ir_nir_address_is_global(nir_def *addr, bool rt)
{
   nir_def *path[IR_NIR_ADDRESS_DEPTH];
   bool root = false;
   return addr->bit_size == 64 &&
          ir_nir_address_is_global_recurse(addr, path, 0, &root, rt) && root;
}

static unsigned ir_nir_cull_interval(struct ir_nir_emitter *e, nir_scalar s, unsigned *serial, struct hash_table *done);

/* RT megakernel outlining. ivk_rt_outline_marker brackets each traversal
 * node loop (and, in a register-capped kernel, each stage) with barriers
 * that have neither execution nor memory scope. The bracketed code becomes
 * a separate noinline function: its parameters are the SSA values (and phi
 * temporaries) it reads from the enclosing code, its pointer parameters
 * receive the values it defines for the code after it. LLVM then allocates
 * each region's registers on its own: the node loop keeps its state in
 * registers instead of the spill slots the shading code around it needs.
 * Regions may nest. If any jump enters or leaves a region other than by
 * falling through its markers, nothing is outlined. */
static int
ir_nir_region_marker(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return 0;
   nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
   if (in->intrinsic != nir_intrinsic_barrier ||
       nir_intrinsic_execution_scope(in) != SCOPE_NONE ||
       nir_intrinsic_memory_scope(in) != SCOPE_NONE ||
       nir_intrinsic_memory_semantics(in))
      return 0;
   return nir_intrinsic_memory_modes(in) == nir_var_mem_push_const ||
          nir_intrinsic_memory_modes(in) == nir_var_mem_constant ? 1 :
          nir_intrinsic_memory_modes(in) == nir_var_mem_task_payload ? 2 : 0;
}

static void
ir_nir_region_add(struct util_dynarray *set, void *item)
{
   util_dynarray_foreach(set, void *, it)
      if (*it == item)
         return;
   util_dynarray_append(set, item);
}

/* Regions nest: pass_flags holds an instruction's innermost region. */
static bool
ir_nir_within(const unsigned *parent, unsigned inner, unsigned r)
{
   while (inner && inner != r)
      inner = parent[inner];
   return inner == r;
}

struct ir_nir_region_scan {
   struct ir_nir_region *region;
   const unsigned *parent;
   unsigned r;
};

/* A source read by an instruction inside region r. */
static bool
ir_nir_region_src(nir_src *src, void *data)
{
   struct ir_nir_region_scan *scan = data;
   nir_instr *def_instr = nir_def_instr(src->ssa);
   if (ir_nir_within(scan->parent, def_instr->pass_flags, scan->r))
      return true;
   if (def_instr->type == nir_instr_type_load_const || def_instr->type == nir_instr_type_undef)
      ir_nir_region_add(&scan->region->consts, def_instr);
   else
      ir_nir_region_add(&scan->region->in_defs, src->ssa);
   return true;
}

static const char *
ir_nir_def_ctype(const nir_def *def)
{
   return def->bit_size == 64 ? "unsigned long long" : "unsigned";
}

static void
ir_nir_plan_regions(struct ir_nir_emitter *e, nir_function_impl *impl)
{
   unsigned count = 0;
   nir_foreach_block(block, impl)
      nir_foreach_instr(instr, block)
         count += ir_nir_region_marker(instr) == 1;
   if (!count || count > 250 || e->nir->info.stage != MESA_SHADER_COMPUTE ||
       !e->rt_megakernel || ir_debug(IR_DEBUG_NO_RT_OUTLINE) || ir_debug(IR_DEBUG_PRED_PHIS))
      return;
   nir_divergence_analysis(e->nir);
   void *ctx = ralloc_context(NULL);
   unsigned *start = rzalloc_array(ctx, unsigned, impl->num_blocks + 1);
   unsigned *end = rzalloc_array(ctx, unsigned, impl->num_blocks + 1);
   unsigned *parent = rzalloc_array(ctx, unsigned, count + 1);
   unsigned *stack = rzalloc_array(ctx, unsigned, count + 1);
   struct ir_nir_region *regions = rzalloc_array(ctx, struct ir_nir_region, count + 1);
   bool ok = true;
   unsigned depth = 0, next = 0;
   nir_foreach_block(block, impl) {
      start[block->index] = depth ? stack[depth - 1] : 0;
      nir_foreach_instr(instr, block) {
         int m = ir_nir_region_marker(instr);
         if (m == 1) {
            next++;
            regions[next].lazy = nir_intrinsic_memory_modes(nir_instr_as_intrinsic(instr)) == nir_var_mem_constant;
            parent[next] = depth ? stack[depth - 1] : 0;
            stack[depth++] = next;
         } else if (m == 2) {
            ok &= depth != 0;
            if (depth)
               depth--;
         }
         instr->pass_flags = m || !depth ? 0 : stack[depth - 1];
      }
      end[block->index] = depth ? stack[depth - 1] : 0;
   }
   ok &= !depth;
   /* Control enters and leaves a region only through its markers. */
   nir_foreach_block(block, impl) {
      for (unsigned i = 0; i < 2; i++) {
         nir_block *succ = block->successors[i];
         if (succ && end[block->index] != (succ == impl->end_block ? 0 : start[succ->index]))
            ok = false;
      }
   }
   for (unsigned r = 1; ok && r <= count; r++) {
      struct ir_nir_region *region = &regions[r];
      util_dynarray_init(&region->in_defs, ctx);
      util_dynarray_init(&region->out_defs, ctx);
      util_dynarray_init(&region->in_phis, ctx);
      util_dynarray_init(&region->out_phis, ctx);
      util_dynarray_init(&region->consts, ctx);
      struct ir_nir_region_scan scan = {region, parent, r};
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_phi || !ir_nir_within(parent, instr->pass_flags, r))
               continue;
            nir_foreach_src(instr, ir_nir_region_src, &scan);
         }
         if (ir_nir_within(parent, end[block->index], r)) {
            if (block->successors[1]) {
               nir_cf_node *next_node = nir_cf_node_next(&block->cf_node);
               if (next_node && next_node->type == nir_cf_node_if)
                  ir_nir_region_src(&nir_cf_node_as_if(next_node)->condition, &scan);
            }
            for (unsigned i = 0; i < 2; i++) {
               nir_block *succ = block->successors[i];
               if (!succ)
                  continue;
               nir_foreach_phi(phi, succ) {
                  nir_foreach_phi_src(src, phi) {
                     if (src->pred != block)
                        continue;
                     ir_nir_region_src(&src->src, &scan);
                     if (!ir_nir_within(parent, start[succ->index], r))
                        ir_nir_region_add(&region->out_phis, phi);
                  }
               }
            }
         }
         if (ir_nir_within(parent, start[block->index], r)) {
            nir_foreach_phi(phi, block) {
               nir_foreach_phi_src(src, phi)
                  if (!ir_nir_within(parent, end[src->pred->index], r))
                     ir_nir_region_add(&region->in_phis, phi);
            }
         }
         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (!def || !ir_nir_within(parent, instr->pass_flags, r))
               continue;
            bool outside = false;
            nir_foreach_use_including_if(src, def) {
               if (nir_src_is_if(src)) {
                  nir_block *before = nir_cf_node_as_block(nir_cf_node_prev(&nir_src_use_if(src)->cf_node));
                  outside |= !ir_nir_within(parent, end[before->index], r);
               } else if (nir_src_use_instr(src)->type == nir_instr_type_phi) {
                  nir_phi_src *ps = exec_node_data(nir_phi_src, src, src);
                  outside |= !ir_nir_within(parent, end[ps->pred->index], r);
               } else {
                  outside |= !ir_nir_within(parent, nir_src_use_instr(src)->pass_flags, r);
               }
            }
            if (outside)
               ir_nir_region_add(&region->out_defs, def);
         }
      }
   }
   if (!ok) {
      ralloc_free(ctx);
      return;
   }
   e->regions = regions;
   e->region_count = count;
   e->region_parent = parent;
   e->region_stack = stack;
   e->block_start_region = start;
   e->block_end_region = end;
   /* Owned by the emitter's NIR clone, freed with it. */
   ralloc_steal(e->nir, ctx);
}

static void ir_nir_emit_instruction(struct ir_nir_emitter *e, nir_instr *instr);

static char *
ir_nir_take_text(struct ir_nir_emitter *e, size_t from)
{
   char *t = strndup(e->text + from, e->len - from);
   e->len = from;
   if (e->text)
      e->text[from] = 0;
   if (!t)
      ir_nir_fail(e, "source allocation failed");
   return t;
}

static void
ir_nir_region_boundary(struct ir_nir_emitter *e, nir_instr *marker)
{
   if (!e->regions || e->failed)
      return;
   if (ir_nir_region_marker(marker) == 1) {
      unsigned id = ++e->region_next;
      e->region_stack[e->region_depth++] = id;
      e->regions[id].text_begin = e->len;
      return;
   }
   unsigned r = e->region_stack[--e->region_depth];
   struct ir_nir_region *region = &e->regions[r];
   char *body = ir_nir_take_text(e, region->text_begin);
   if (!body)
      return;
   /* Function head: parameters, declarations, constants and inputs. By
    * default the region's inputs and outputs travel in one private struct
    * (one pointer argument): dozens of scalar arguments otherwise go
    * through the stack one dependent scratch round trip at a time. */
   const bool io = !ir_debug(IR_DEBUG_REGION_SCALAR_ARGS);
   size_t head_begin = e->len;
   if (io) {
      ir_nir_printf(e, "struct %s_io%u {\n", e->function_name, r);
      util_dynarray_foreach(&region->in_defs, nir_def *, it)
         ir_nir_printf(e, "%s i%u[%u];\n", ir_nir_def_ctype(*it), (*it)->index, (*it)->num_components);
      util_dynarray_foreach(&region->in_phis, nir_phi_instr *, it)
         ir_nir_printf(e, "%s q%u[%u];\n", ir_nir_def_ctype(&(*it)->def), (*it)->def.index, (*it)->def.num_components);
      util_dynarray_foreach(&region->out_defs, nir_def *, it)
         ir_nir_printf(e, "%s o%u[%u];\n", ir_nir_def_ctype(*it), (*it)->index, (*it)->num_components);
      util_dynarray_foreach(&region->out_phis, nir_phi_instr *, it)
         ir_nir_printf(e, "%s po%u[%u];\n", ir_nir_def_ctype(&(*it)->def), (*it)->def.index, (*it)->def.num_components);
      ir_nir_printf(e, "unsigned pad;\n};\n");
   }
   ir_nir_printf(e, "static __device__ __attribute__((noinline)) void %s_region%u(const float4 *inputs, float4 *outputs, "
                    "const unsigned char *const *ubos, const struct ir_shader_resources *resources, "
                    "struct ir_draw_id draw_id, bool helper, uint3 group_id, uint3 group_count, "
                    "unsigned __attribute__((address_space(5))) *scratch",
                 e->function_name, r);
   if (io)
      ir_nir_printf(e, ", struct %s_io%u __attribute__((address_space(5))) *io", e->function_name, r);
   if (!io) {
   util_dynarray_foreach(&region->in_defs, nir_def *, it)
      for (unsigned c = 0; c < (*it)->num_components; c++)
         ir_nir_printf(e, ", %s i%u_%u", ir_nir_def_ctype(*it), (*it)->index, c);
   util_dynarray_foreach(&region->in_phis, nir_phi_instr *, it)
      for (unsigned c = 0; c < (*it)->def.num_components; c++)
         ir_nir_printf(e, ", %s q%u_%u", ir_nir_def_ctype(&(*it)->def), (*it)->def.index, c);
   util_dynarray_foreach(&region->out_defs, nir_def *, it)
      ir_nir_printf(e, ", %s __attribute__((address_space(5))) *o%u", ir_nir_def_ctype(*it), (*it)->index);
   util_dynarray_foreach(&region->out_phis, nir_phi_instr *, it)
      ir_nir_printf(e, ", %s __attribute__((address_space(5))) *po%u", ir_nir_def_ctype(&(*it)->def), (*it)->def.index);
   }
   ir_nir_printf(e, ") {\nunsigned pred=~0u;\nbool demoted = false;\n(void)pred; (void)demoted;\n");
   if (ir_debug(IR_DEBUG_REGION_LDS_TABLE)) {
      ir_nir_printf(e, "extern __shared__ __attribute__((aligned(16))) unsigned char ir_shared[];\n"
                       "ir_shader_buffer shared = {0, %u, 0};\n"
                       "shared.address = (unsigned long long)ir_shared;\n", e->resources.shared_size);
   } else {
      /* A non-kernel function finds its dynamic LDS through a per-kernel
       * offset table, and LLVM rematerializes that scalar load (with its
       * wait) at every LDS access, e.g. each traversal stack pop. Read the
       * base once into an opaque SGPR and shadow ir_shared with it. */
      ir_nir_printf(e, "extern __shared__ __attribute__((aligned(16))) unsigned char ir_shared_dynamic[];\n"
                       "ir_shader_buffer shared = {0, %u, 0};\n"
                       "shared.address = (unsigned long long)ir_shared_dynamic;\n"
                       "unsigned ir_shared_base = (unsigned)(unsigned long)(unsigned char __attribute__((address_space(3))) *)ir_shared_dynamic;\n"
                       "asm volatile(\"\" : \"+s\"(ir_shared_base));\n"
                       "unsigned char __attribute__((address_space(3))) *ir_shared = (unsigned char __attribute__((address_space(3))) *)(unsigned long)ir_shared_base;\n",
                    e->resources.shared_size);
   }
   /* Divergent inputs are read from the io struct at each use (a reference,
    * not a copy at entry): the struct already holds them, so a value that is
    * not needed for a while costs a reload instead of a spill slot. */
   const bool lazy = io && region->lazy && !ir_debug(IR_DEBUG_REGION_EAGER_INPUTS) && !ir_debug(IR_DEBUG_REGION_SCALAR_ARGS);
   /* Every SSA value and phi temporary the region names, once. */
   nir_foreach_block(block, nir_shader_get_entrypoint(e->nir)) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def)
            continue;
         bool named = ir_nir_within(e->region_parent, instr->pass_flags, r);
         util_dynarray_foreach(&region->in_defs, nir_def *, it) named |= *it == def;
         util_dynarray_foreach(&region->consts, nir_instr *, it) named |= *it == instr;
         bool phi_temp = false;
         if (instr->type == nir_instr_type_phi) {
            phi_temp = named;
            util_dynarray_foreach(&region->in_phis, nir_phi_instr *, it) phi_temp |= &(*it)->def == def;
            util_dynarray_foreach(&region->out_phis, nir_phi_instr *, it) phi_temp |= &(*it)->def == def;
         }
         bool lazy_input = false;
         util_dynarray_foreach(&region->in_defs, nir_def *, it) lazy_input |= lazy && *it == def && def->divergent;
         if (lazy_input)
            ir_nir_printf(e, "auto &s%u = io->i%u;\n", def->index, def->index);
         else if (named)
            ir_nir_printf(e, "%s s%u[%u];\n", ir_nir_def_ctype(def), def->index, def->num_components);
         if (phi_temp)
            ir_nir_printf(e, "%s p%u[%u];\n", ir_nir_def_ctype(def), def->index, def->num_components);
      }
   }
   util_dynarray_foreach(&region->consts, nir_instr *, it)
      ir_nir_emit_instruction(e, *it);
   /* Arguments arrive in VGPRs. Values uniform in the caller (the shader's
    * roots, the launch grid, NIR-uniform inputs) become SGPRs again here;
    * otherwise every descriptor/UBO access re-reads a spilled VGPR copy and
    * readfirstlanes it. */
   if (!ir_debug(IR_DEBUG_REGION_SCALAR_ARGS)) {
      ir_nir_printf(e, "ubos = (const unsigned char *const *)ir_uniform_u64((unsigned long long)ubos);\n"
                       "resources = (const struct ir_shader_resources *)ir_uniform_u64((unsigned long long)resources);\n"
                       "inputs = (const float4 *)ir_uniform_u64((unsigned long long)inputs);\n"
                       "outputs = (float4 *)ir_uniform_u64((unsigned long long)outputs);\n"
                       "group_id = make_uint3(__builtin_amdgcn_readfirstlane(group_id.x), __builtin_amdgcn_readfirstlane(group_id.y), __builtin_amdgcn_readfirstlane(group_id.z));\n"
                       "group_count = make_uint3(__builtin_amdgcn_readfirstlane(group_count.x), __builtin_amdgcn_readfirstlane(group_count.y), __builtin_amdgcn_readfirstlane(group_count.z));\n");
   }
   if (io) {
      util_dynarray_foreach(&region->in_defs, nir_def *, it)
         for (unsigned c = 0; c < (*it)->num_components && !(lazy && (*it)->divergent); c++)
            ir_nir_printf(e, "%s i%u_%u = io->i%u[%u];\n", ir_nir_def_ctype(*it), (*it)->index, c, (*it)->index, c);
      util_dynarray_foreach(&region->in_phis, nir_phi_instr *, it)
         for (unsigned c = 0; c < (*it)->def.num_components; c++)
            ir_nir_printf(e, "%s q%u_%u = io->q%u[%u];\n", ir_nir_def_ctype(&(*it)->def), (*it)->def.index, c, (*it)->def.index, c);
   }
   util_dynarray_foreach(&region->in_defs, nir_def *, it)
      for (unsigned c = 0; c < (*it)->num_components; c++) {
         if (lazy && (*it)->divergent)
            break;
         if ((*it)->divergent || ir_debug(IR_DEBUG_REGION_SCALAR_ARGS))
            ir_nir_printf(e, "s%u[%u] = i%u_%u;\n", (*it)->index, c, (*it)->index, c);
         else if ((*it)->bit_size == 64)
            ir_nir_printf(e, "s%u[%u] = ir_uniform_u64(i%u_%u);\n", (*it)->index, c, (*it)->index, c);
         else
            ir_nir_printf(e, "s%u[%u] = __builtin_amdgcn_readfirstlane(i%u_%u);\n", (*it)->index, c, (*it)->index, c);
      }
   util_dynarray_foreach(&region->in_phis, nir_phi_instr *, it)
      for (unsigned c = 0; c < (*it)->def.num_components; c++)
         ir_nir_printf(e, "p%u[%u] = q%u_%u;\n", (*it)->def.index, c, (*it)->def.index, c);
   char *head = ir_nir_take_text(e, head_begin);
   /* Outputs, after the region falls through its end marker. */
   ir_nir_printf(e, "\n");
   util_dynarray_foreach(&region->out_defs, nir_def *, it)
      for (unsigned c = 0; c < (*it)->num_components; c++)
         ir_nir_printf(e, "%so%u[%u] = s%u[%u];\n", io ? "io->" : "", (*it)->index, c, (*it)->index, c);
   util_dynarray_foreach(&region->out_phis, nir_phi_instr *, it)
      for (unsigned c = 0; c < (*it)->def.num_components; c++)
         ir_nir_printf(e, "%spo%u[%u] = p%u[%u];\n", io ? "io->" : "", (*it)->def.index, c, (*it)->def.index, c);
   ir_nir_printf(e, "}\n");
   char *tail = ir_nir_take_text(e, head_begin);
   if (head && tail) {
      size_t old = e->region_functions ? strlen(e->region_functions) : 0;
      size_t n = old + strlen(head) + strlen(body) + strlen(tail) + 1;
      char *f = realloc(e->region_functions, n);
      if (f) {
         f[old] = 0;
         strcat(strcat(strcat(f, head), body), tail);
         e->region_functions = f;
      } else {
         ir_nir_fail(e, "source allocation failed");
      }
   }
   free(head);
   free(body);
   free(tail);
   /* The call replaces the region in the main function. */
   if (io) {
      ir_nir_printf(e, "{ struct %s_io%u io_;\n", e->function_name, r);
      util_dynarray_foreach(&region->in_defs, nir_def *, it)
         for (unsigned c = 0; c < (*it)->num_components; c++)
            ir_nir_printf(e, "io_.i%u[%u] = s%u[%u];\n", (*it)->index, c, (*it)->index, c);
      util_dynarray_foreach(&region->in_phis, nir_phi_instr *, it)
         for (unsigned c = 0; c < (*it)->def.num_components; c++)
            ir_nir_printf(e, "io_.q%u[%u] = p%u[%u];\n", (*it)->def.index, c, (*it)->def.index, c);
      ir_nir_printf(e, "%s_region%u(inputs, outputs, ubos, resources, draw_id, helper, group_id, group_count, %s, "
                       "(struct %s_io%u __attribute__((address_space(5))) *)&io_);\n",
                    e->function_name, r,
                    e->nir->scratch_size ? "(unsigned __attribute__((address_space(5))) *)scratch" : "nullptr",
                    e->function_name, r);
      util_dynarray_foreach(&region->out_defs, nir_def *, it)
         for (unsigned c = 0; c < (*it)->num_components; c++)
            ir_nir_printf(e, "s%u[%u] = io_.o%u[%u];\n", (*it)->index, c, (*it)->index, c);
      util_dynarray_foreach(&region->out_phis, nir_phi_instr *, it)
         for (unsigned c = 0; c < (*it)->def.num_components; c++)
            ir_nir_printf(e, "p%u[%u] = io_.po%u[%u];\n", (*it)->def.index, c, (*it)->def.index, c);
      ir_nir_printf(e, "}\n");
      return;
   }
   ir_nir_printf(e, "%s_region%u(inputs, outputs, ubos, resources, draw_id, helper, group_id, group_count, %s",
                 e->function_name, r,
                 e->nir->scratch_size ? "(unsigned __attribute__((address_space(5))) *)scratch" : "nullptr");
   util_dynarray_foreach(&region->in_defs, nir_def *, it)
      for (unsigned c = 0; c < (*it)->num_components; c++)
         ir_nir_printf(e, ", s%u[%u]", (*it)->index, c);
   util_dynarray_foreach(&region->in_phis, nir_phi_instr *, it)
      for (unsigned c = 0; c < (*it)->def.num_components; c++)
         ir_nir_printf(e, ", p%u[%u]", (*it)->def.index, c);
   util_dynarray_foreach(&region->out_defs, nir_def *, it)
      ir_nir_printf(e, ", (%s __attribute__((address_space(5))) *)s%u", ir_nir_def_ctype(*it), (*it)->index);
   util_dynarray_foreach(&region->out_phis, nir_phi_instr *, it)
      ir_nir_printf(e, ", (%s __attribute__((address_space(5))) *)p%u", ir_nir_def_ctype(&(*it)->def), (*it)->def.index);
   ir_nir_printf(e, ");\n");
}

static void
ir_nir_emit_intrinsic(struct ir_nir_emitter *e, nir_intrinsic_instr *in)
{
   const char *op = nir_intrinsic_infos[in->intrinsic].name;
   char x[128], y[128];
   unsigned id = in->def.index, n = in->def.num_components;
   if (ir_nir_emit_image(e, in))
      return;
   bool shared_op = in->intrinsic == nir_intrinsic_load_shared ||
                    in->intrinsic == nir_intrinsic_store_shared ||
                    in->intrinsic == nir_intrinsic_shared_atomic ||
                    in->intrinsic == nir_intrinsic_shared_atomic_swap;
   bool buffer_op = in->intrinsic == nir_intrinsic_load_ssbo ||
                    in->intrinsic == nir_intrinsic_store_ssbo ||
                    in->intrinsic == nir_intrinsic_ssbo_atomic ||
                    in->intrinsic == nir_intrinsic_ssbo_atomic_swap;
   bool global_atomic = in->intrinsic == nir_intrinsic_global_atomic ||
                        in->intrinsic == nir_intrinsic_global_atomic_swap;
   if (global_atomic || in->intrinsic == nir_intrinsic_store_global)
      e->resources.writes_memory = true;
   if (shared_op || buffer_op || global_atomic) {
      bool store = in->intrinsic == nir_intrinsic_store_shared ||
                   in->intrinsic == nir_intrinsic_store_ssbo;
      bool load = in->intrinsic == nir_intrinsic_load_shared ||
                  in->intrinsic == nir_intrinsic_load_ssbo;
      unsigned first = store ? 1 : 0;
      unsigned bits = store ? in->src[0].ssa->bit_size : in->def.bit_size;
      if (buffer_op && !load)
         e->resources.writes_memory = true;
      if ((shared_op && e->nir->info.stage != MESA_SHADER_COMPUTE) ||
          (buffer_op && e->nir->info.stage != MESA_SHADER_COMPUTE &&
           e->nir->info.stage != MESA_SHADER_FRAGMENT &&
           e->nir->info.stage != MESA_SHADER_VERTEX) ||
          (bits != 32 && !((load || store) && (bits == 8 || bits == 16 || bits == 64)) &&
           !(!load && !store && bits == 64 && nir_intrinsic_atomic_op(in) != nir_atomic_op_fadd)) ||
          (!load && !store && n != 1) ||
          (buffer_op && nir_intrinsic_offset_shift(in)) ||
          (global_atomic && (in->src[0].ssa->bit_size != 64 || in->src[0].ssa->num_components != 1))) {
         ir_nir_fail(e, "unsupported shader memory operation: %s", op);
         return;
      }
      ir_nir_source(x, sizeof(x), in->src[global_atomic ? 0 : first + !shared_op], 0, 'u');
      if (global_atomic) {
         ir_nir_printf(e, "{ unsigned long long address = %s;\n", x);
      } else if (shared_op) {
         ir_nir_printf(e, "{ const ir_shader_buffer &buffer = shared; "
                          "unsigned long long offset = %s, base_offset = %s; "
                          "offset = offset <= ~0ull - base_offset ? offset + base_offset : ~0ull;\n",
                       x, e->generic ? "ins.imm[1]" : ir_generic_number(nir_intrinsic_base(in)));
      } else {
         ir_nir_source(y, sizeof(y), in->src[first], 0, 'u');
         e->resources.buffers = UINT32_MAX;
         ir_nir_printf(e, "{ unsigned long long index = %s; "
                          "ir_shader_buffer buffer = index < IR_MAX_SHADER_BUFFERS ? "
                          "resources->buffers[index] : ir_shader_buffer{}; "
                          "unsigned long long offset = %s, base_offset = %s; "
                          "offset = offset <= ~0ull - base_offset ? offset + base_offset : ~0ull;\n", y, x, e->generic ? "ins.imm[1]" : "0u");
      }
      if (shared_op && (load || store) && bits == 32 && !e->generic &&
          !(nir_intrinsic_access(in) & ACCESS_VOLATILE)) {
         /* Shared storage is LDS in Vulkan and GL compute. Preserve AS3
          * explicitly instead of passing its address through generic buffer
          * helpers. Match their bounds, unaligned access and helper semantics.
          * Non-volatile accesses rely on the existing NIR barrier emission:
          * memoryBarrierShared uses __threadfence_block and barrier uses
          * __syncthreads. Keep explicitly volatile accesses and the generic
          * interpreter (which does not encode ACCESS) on its volatile path.
          * Atomics and other widths also retain their existing helpers.
          */
         unsigned components = store ? in->num_components : n;
         /* Accesses NIR marks in bounds and dword aligned (the RT traversal
          * stack ring) are plain AS3 accesses: no bounds, alignment or helper
          * checks. */
         bool direct = (nir_intrinsic_access(in) & ACCESS_IN_BOUNDS) && nir_intrinsic_align_mul(in) >= 4 &&
                       !(nir_intrinsic_align_offset(in) & 3) && e->nir->info.stage == MESA_SHADER_COMPUTE;
         for (unsigned c = 0; c < components && direct; c++) {
            if (store && !(nir_intrinsic_write_mask(in) & (1u << c)))
               continue;
            if (load) {
               ir_nir_printf(e, "s%u[%u] = *(const unsigned __attribute__((address_space(3))) *)"
                                "((unsigned char __attribute__((address_space(3))) *)ir_shared + (unsigned)offset + %uu);\n",
                             id, c, c * 4);
            } else {
               ir_nir_source(y, sizeof(y), in->src[0], c, 'u');
               ir_nir_printf(e, "*(unsigned __attribute__((address_space(3))) *)"
                                "((unsigned char __attribute__((address_space(3))) *)ir_shared + (unsigned)offset + %uu) = %s;\n",
                             c * 4, y);
            }
         }
         for (unsigned c = 0; c < components && !direct; c++) {
            if (store && !(nir_intrinsic_write_mask(in) & (1u << c)))
               continue;
            ir_nir_printf(e, "{ unsigned long long o = offset <= ~0ull - %u ? offset + %u : ~0ull; "
                             "bool ok = o <= buffer.size && 4 <= buffer.size - o;\n", c * 4, c * 4);
            if (load)
               ir_nir_printf(e, "s%u[%u] = 0; if (ok) {\n", id, c);
            else
               ir_nir_printf(e, "if (ok && !(helper || demoted)) {\n");
            ir_nir_printf(e, "unsigned char __attribute__((address_space(3))) *p = "
                             "(unsigned char __attribute__((address_space(3))) *)ir_shared + o;\n");
            if (load) {
               ir_nir_printf(e, "if (!(o & 3u)) s%u[%u] = "
                                "*(const unsigned __attribute__((address_space(3))) *)p; "
                                "else s%u[%u] = (unsigned)p[0] | (unsigned)p[1] << 8 | "
                                "(unsigned)p[2] << 16 | (unsigned)p[3] << 24;\n", id, c, id, c);
            } else {
               ir_nir_source(y, sizeof(y), in->src[0], c, 'u');
               ir_nir_printf(e, "unsigned v = %s; if (!(o & 3u)) "
                                "*(unsigned __attribute__((address_space(3))) *)p = v; "
                                "else { p[0] = v; p[1] = v >> 8; p[2] = v >> 16; p[3] = v >> 24; }\n", y);
            }
            ir_nir_printf(e, "} }\n");
         }
         ir_nir_printf(e, "}\n");
         return;
      }
      /* Saturate component additions before the helpers check bounds. */
      if (load) {
         for (unsigned c = 0; c < n; c++)
            ir_nir_printf(e, "s%u[%u] = ir_buffer_load%s%s(buffer, offset <= ~0ull - %u ? offset + %u : ~0ull);\n", id, c,
                          bits == 64 ? "64" : bits == 16 ? "16" : bits == 8 ? "8" : "",
                          shared_op ? "" : "<true>", (bits / 8) * c, (bits / 8) * c);
      } else if (store) {
         for (unsigned c = 0; c < in->num_components; c++) {
            if (!(nir_intrinsic_write_mask(in) & (1u << c)))
               continue;
            ir_nir_source(y, sizeof(y), in->src[0], c, 'u');
            ir_nir_printf(e, "if (!(helper || demoted)) ir_buffer_store%s%s(buffer, offset <= ~0ull - %u ? offset + %u : ~0ull, %s);\n",
                          bits == 64 ? "64" : bits == 16 ? "16" : bits == 8 ? "8" : "",
                          shared_op ? "" : "<true>", (bits / 8) * c, (bits / 8) * c, y);
         }
      } else {
         bool signed_op, swap;
         const char *fn = ir_nir_atomic_function(e, nir_intrinsic_atomic_op(in), &signed_op, &swap);
         if (!fn) return;
         unsigned value = shared_op || global_atomic ? 1 : 2;
         bool float_atomic = nir_intrinsic_atomic_op(in) == nir_atomic_op_fadd;
         const char *type = ir_nir_atomic_type(bits, signed_op, float_atomic);
         /* Global addresses are already device pointers; descriptors are
          * bounds/alignment checked for the full scalar width. */
         ir_nir_source(y, sizeof(y), in->src[value], 0, float_atomic ? 'f' : signed_op ? 'i' : 'u');
         if (global_atomic)
            ir_nir_printf(e, "%s *ptr = (%s *)address; ", type, type);
         else
            ir_nir_printf(e, "%s *ptr = ir_buffer_atomic_pointer<%s>(buffer, offset); ", type, type);
         ir_nir_printf(e, "s%u[0] = !(helper || demoted) && ptr ? %s%s(ptr, %s", id,
                       float_atomic ? "__float_as_uint(" : "", fn, y);
         if (swap) {
            ir_nir_source(y, sizeof(y), in->src[value + 1], 0, 'u');
            ir_nir_printf(e, ", %s", y);
         }
         ir_nir_printf(e, float_atomic ? ")) : 0u;\n" : ") : 0u;\n");
      }
      ir_nir_printf(e, "}\n");
      return;
   }
   bool global_load = in->intrinsic == nir_intrinsic_load_global ||
                      in->intrinsic == nir_intrinsic_load_global_constant;
   bool global_store = in->intrinsic == nir_intrinsic_store_global;
   if (global_load || global_store) {
      /* MI300-class devices have one L2 per XCD; plain accesses may hit a
       * line another XCD has rewritten. Mesa's global-sync BVH builders
       * (PLOC fetch_task, prefix-scan look-back) read peer workgroups' data
       * with plain loads after device-scope barriers. In shaders that use
       * such barriers, route writable global accesses through the same
       * volatile (device-coherent) path SSBO accesses already use. */
      unsigned access = nir_intrinsic_access(in);
      if (e->device_coherent && in->intrinsic != nir_intrinsic_load_global_constant &&
          !(access & ACCESS_NON_WRITEABLE))
         access |= ACCESS_VOLATILE;
      unsigned address = global_store ? 1 : 0;
      unsigned bits = global_store ? in->src[0].ssa->bit_size : in->def.bit_size;
      if ((bits != 8 && bits != 16 && bits != 32 && bits != 64) || in->src[address].ssa->bit_size != 64 ||
          in->src[address].ssa->num_components != 1) {
         ir_nir_fail(e, "global memory requires scalar64 address and32/64 data");
         return;
      }
      ir_nir_source(x, sizeof(x), in->src[address], 0, 'u');
      /* The table evaluator has no original address SSA: keep it flat. */
      bool global_address = !e->generic && ir_nir_address_is_global(in->src[address].ssa, e->rt_megakernel);
      const char *space = global_address ? "__attribute__((address_space(1))) " : "";
      bool uniform_vector = global_load && global_address && !e->generic &&
         e->nir->info.stage != MESA_SHADER_TESS_CTRL &&
         e->nir->info.stage != MESA_SHADER_TESS_EVAL &&
         !nir_src_is_divergent(&in->src[0]) &&
         !(nir_intrinsic_access(in) & (ACCESS_VOLATILE | ACCESS_COHERENT)) &&
         in->intrinsic == nir_intrinsic_load_global_constant &&
         !ir_rdebug(IR_RDEBUG_BYTE_ALIGNED_UNIFORM);
      if (global_load && !e->generic && bits == 32 && n > 1 &&
          !(access & ACCESS_VOLATILE) && nir_intrinsic_align(in) >= 8) {
         /* Copy exactly the requested components, including vec3, without
          * vector-type padding or stronger alignment than NIR guarantees.
          */
         /* A direct vector load avoids SROA splitting an align-8 memcpy
          * into pairs. Use a vector typedef with exactly NIR's alignment;
          * ordinary uint4 would incorrectly promise sixteen-byte alignment.
          * vec3 stays a byte-exact memcpy (vector types have padded size).
          */
         if ((n == 2 || n == 4) && uniform_vector) {
            /* Uniform constant vector (e.g. a descriptor): scalar unit. */
            ir_nir_printf(e, "{ typedef unsigned global_vector "
                             "__attribute__((ext_vector_type(%u), aligned(%u), may_alias)); "
                             "global_vector value = *(const global_vector "
                             "__attribute__((address_space(4)))*)ir_uniform_u64(%s);\n",
                          n, nir_intrinsic_align(in), x);
         } else if (n == 2 || n == 4) {
            ir_nir_printf(e, "{ typedef unsigned global_vector "
                             "__attribute__((ext_vector_type(%u), aligned(%u), may_alias)); "
                             "global_vector value = *(const global_vector "
                             "%s*)%s;\n",
                          n, nir_intrinsic_align(in), space, x);
         } else {
            /* ROCm 7.2 EarlyCSE crashes on assume_aligned with AS1. */
            ir_nir_printf(e, "{ unsigned value[%u]; "
                             "__builtin_assume((%s & %uull) == 0); "
                             "__builtin_memcpy(value, (const unsigned "
                             "%s*)%s, %u);\n",
                          n, x, nir_intrinsic_align(in) - 1, space, x, n * 4);
         }
         for (unsigned c = 0; c < n; c++)
            ir_nir_printf(e, "s%u[%u] = value[%u];\n", id, c, c);
         ir_nir_printf(e, "}\n");
         return;
      }
      if (global_store && e->nir->info.stage == MESA_SHADER_FRAGMENT)
         ir_nir_printf(e, "if (!(helper || demoted)) {\n");
      bool uniform_readonly = global_load && global_address &&
         e->nir->info.stage != MESA_SHADER_TESS_CTRL &&
         e->nir->info.stage != MESA_SHADER_TESS_EVAL &&
         !nir_src_is_divergent(&in->src[0]) &&
         !(access & (ACCESS_VOLATILE | ACCESS_COHERENT)) &&
         (in->intrinsic == nir_intrinsic_load_global_constant ||
          (access & (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER)) ==
          (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER));
      for (unsigned c = 0; c < (global_store ? in->num_components : n); c++) {
         if (global_store && !(nir_intrinsic_write_mask(in) & (1u << c)))
            continue;
         if (access & ACCESS_VOLATILE) {
            const char *type = bits == 64 ? "unsigned long long" : bits == 32 ? "unsigned" :
                               bits == 16 ? "unsigned short" : "unsigned char";
            if (global_store) {
               ir_nir_source(y, sizeof(y), in->src[0], c, 'u');
               ir_nir_printf(e, "*(volatile %s %s*)((unsigned char %s*)%s + %u) = %s;\n",
                             type, space, space, x, c * (bits / 8), y);
            } else {
               ir_nir_printf(e, "s%u[%u] = *(const volatile %s %s*)((const unsigned char %s*)%s + %u);\n",
                             id, c, type, space, space, x, c * (bits / 8));
            }
         } else if (global_store) {
            ir_nir_source(y, sizeof(y), in->src[0], c, 'u');
            ir_nir_printf(e, "{ %s value = %s; __builtin_memcpy((unsigned char %s*)%s + %s, &value, %u); }\n",
                          bits == 64 ? "unsigned long long" : "unsigned", y, space, x, e->generic ? "ins.imm[1]" : ir_generic_number(c * (bits / 8)), bits / 8);
         } else if (uniform_readonly) {
            /* NIR-proven alignment covering the component: scalar-unit load. */
            bool aligned = bits >= 32 && nir_intrinsic_align(in) >= bits / 8;
            ir_nir_printf(e, "s%u[%u] = ir_uniform_load%s<%s>(%s + %uull);\n", id, c,
                          aligned ? "_aligned" : "",
                          bits == 64 ? "unsigned long long" : bits == 32 ? "unsigned" :
                          bits == 16 ? "unsigned short" : "unsigned char", x, c * (bits / 8));
         } else {
            if (bits < 32)
               ir_nir_printf(e, "s%u[%u] = 0;\n", id, c);
            ir_nir_printf(e, "__builtin_memcpy(&s%u[%u], (const unsigned char %s*)%s + %s, %u);\n",
                          id, c, space, x, e->generic ? "ins.imm[1]" : ir_generic_number(c * (bits / 8)), bits / 8);
         }
      }
      if (global_store && e->nir->info.stage == MESA_SHADER_FRAGMENT)
         ir_nir_printf(e, "}\n");
      return;
   }
   switch (in->intrinsic) {
   case nir_intrinsic_optimization_barrier_vgpr_amd:
   case nir_intrinsic_optimization_barrier_sgpr_amd:
      /* Always constrain 32-bit integer words to VGPRs, including uniform
       * NIR inputs. An SGPR constraint can otherwise require an illegal copy
       * after LLVM divergence lowering. memcpy preserves float/pointer bits;
       * sub-dword values and booleans already use unsigned SSA storage.
       */
      for (unsigned c = 0; c < n; c++) {
         ir_nir_source(x, sizeof(x), in->src[0], c, 'u');
         if (in->def.bit_size == 64) {
            ir_nir_printf(e, "{ unsigned long long value = %s; unsigned words[2]; "
                             "__builtin_memcpy(words, &value, 8); "
                             "asm volatile(\"\" : \"+v\"(words[0]), \"+v\"(words[1])); "
                             "__builtin_memcpy(&value, words, 8); s%u[%u] = value; }\n",
                          x, id, c);
         } else {
            ir_nir_printf(e, "{ unsigned value = %s; "
                             "asm volatile(\"\" : \"+v\"(value)); s%u[%u] = value; }\n",
                          x, id, c);
         }
      }
      return;
   case nir_intrinsic_shader_clock: {
      mesa_scope scope = nir_intrinsic_memory_scope(in);
      if (scope != SCOPE_SUBGROUP && scope != SCOPE_DEVICE) {
         ir_nir_fail(e, "unsupported shader clock scope %u", scope);
         return;
      }
      /* NIR's clock is uvec2, low word first, not a scalar uint64_t.
       * Read once so the two words cannot straddle a counter rollover.
       * Device scope uses the constant-rate, device-wide realtime counter;
       * the subgroup counter only needs to agree within the hardware wave.
       * The generic interpreter declines this intrinsic and uses this same
       * compiled path (including for lowered ray-tracing stages).
       */
      ir_nir_printf(e, "{ unsigned long long ticks = %s(); "
                       "s%u[0] = (unsigned)ticks; "
                       "s%u[1] = (unsigned)(ticks >> 32); }\n",
                    scope == SCOPE_DEVICE ? "wall_clock64" : "clock64", id, id);
      return;
   }
   case nir_intrinsic_load_subgroup_size:
      ir_nir_printf(e, "s%u[0] = IR_WAVE_SIZE;\n", id);
      return;
   case nir_intrinsic_load_subgroup_invocation:
      ir_nir_printf(e, "s%u[0] = __lane_id();\n", id);
      return;
   case nir_intrinsic_load_subgroup_id:
      ir_nir_printf(e, "s%u[0] = (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) / IR_WAVE_SIZE;\n", id);
      return;
   case nir_intrinsic_load_num_subgroups:
      ir_nir_printf(e, "s%u[0] = (blockDim.x * blockDim.y * blockDim.z + IR_WAVE_SIZE - 1u) / IR_WAVE_SIZE;\n", id);
      return;
   case nir_intrinsic_elect:
      ir_nir_printf(e, "s%u[0] = __lane_id() == (unsigned)(__ffsll(__ballot(true)) - 1);\n", id);
      return;
   case nir_intrinsic_first_invocation:
      ir_nir_printf(e, "s%u[0] = __ffsll(__ballot(true)) - 1;\n", id);
      return;
   case nir_intrinsic_vote_any:
   case nir_intrinsic_vote_all:
      ir_nir_source(x, sizeof(x), in->src[0], 0, 'u');
      ir_nir_printf(e, "s%u[0] = __ballot(%s != 0) %s;\n", id, x,
                    in->intrinsic == nir_intrinsic_vote_any ? "!= 0" : "== __ballot(true)");
      return;
   case nir_intrinsic_ballot:
      ir_nir_source(x, sizeof(x), in->src[0], 0, 'u');
      ir_nir_printf(e, "{ unsigned long long mask = __ballot(%s != 0);\n", x);
      for (unsigned c = 0; c < n; c++)
         ir_nir_printf(e, "s%u[%u] = %s;\n", id, c,
                       c == 0 ? "(unsigned)mask" : c == 1 ? "(unsigned)(mask >> 32)" : "0u");
      ir_nir_printf(e, "}\n");
      return;
   case nir_intrinsic_shuffle:
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_read_first_invocation:
      if (in->intrinsic != nir_intrinsic_read_first_invocation)
         ir_nir_source(y, sizeof(y), in->src[1], 0, 'u');
      else
         snprintf(y, sizeof(y), "(__ffsll(__ballot(true)) - 1)");
      for (unsigned c = 0; c < n; c++) {
         ir_nir_source(x, sizeof(x), in->src[0], c, 'u');
         /* read_invocation requires a dynamically uniform index (SPIR-V
          * Broadcast): a scalar lane read keeps the result in an SGPR. */
         if (in->intrinsic == nir_intrinsic_read_invocation && in->def.bit_size <= 32)
            ir_nir_printf(e, "s%u[%u] = (unsigned)__builtin_amdgcn_readlane((int)%s, (int)%s);\n", id, c, x, y);
         else
            ir_nir_printf(e, "s%u[%u] = __shfl(%s, %s, IR_WAVE_SIZE);\n", id, c, x, y);
      }
      return;
   case nir_intrinsic_load_tess_param_buffer_poly:
      ir_nir_printf(e, "s%u[0] = (unsigned long long)tess_params;\n", id);
      return;
   case nir_intrinsic_load_vertex_param_buffer_poly:
      ir_nir_printf(e, "s%u[0] = (unsigned long long)vertex_params;\n", id);
      return;
   case nir_intrinsic_load_vs_outputs_poly:
      ir_nir_printf(e, "s%u[0] = vertex_params->outputs;\n", id);
      return;
   case nir_intrinsic_load_global_invocation_id:
      if (e->nir->info.stage == MESA_SHADER_TESS_EVAL) {
         ir_nir_printf(e, "s%u[0] = %s;\n", id, e->generic ? "ins.imm[1] == 0 ? tess_index : 0u" : "tess_index");
         if (!e->generic) ir_nir_printf(e, "s%u[1] = 0; s%u[2] = 0;\n", id, id);
         return;
      }
      ir_nir_fail(e, "global invocation ID must be lowered outside TES");
      return;
   case nir_intrinsic_get_ssbo_size:
      ir_nir_source(x, sizeof(x), in->src[0], 0, 'u');
      e->resources.buffers = UINT32_MAX;
      ir_nir_printf(e, "s%u[0] = %s < IR_MAX_SHADER_BUFFERS ? resources->buffers[%s].size : 0u;\n",
                    id, x, x);
      return;
   case nir_intrinsic_load_local_invocation_id:
   case nir_intrinsic_load_workgroup_id:
   case nir_intrinsic_load_num_workgroups:
   case nir_intrinsic_load_workgroup_size:
   case nir_intrinsic_load_base_workgroup_id:
      if (in->intrinsic == nir_intrinsic_load_base_workgroup_id &&
          (e->nir->info.stage == MESA_SHADER_TESS_CTRL ||
           e->nir->info.stage == MESA_SHADER_TESS_EVAL)) {
         ir_nir_printf(e, "s%u[0] = %s;\n", id, e->generic ? "ins.imm[1] == 0 ? tess_patch_base : 0u" : "tess_patch_base");
         if (!e->generic) ir_nir_printf(e, "s%u[1] = 0; s%u[2] = 0;\n", id, id);
         return;
      }
      if (e->nir->info.stage == MESA_SHADER_TESS_CTRL &&
          in->intrinsic == nir_intrinsic_load_workgroup_id) {
         ir_nir_printf(e, "s%u[0] = %s;\n", id, e->generic ? "ins.imm[1] == 0 ? patch_id : 0u" : "patch_id");
         if (!e->generic) ir_nir_printf(e, "s%u[1] = 0; s%u[2] = 0;\n", id, id);
         return;
      }
      if ((e->nir->info.stage != MESA_SHADER_COMPUTE &&
           e->nir->info.stage != MESA_SHADER_TESS_CTRL) ||
          in->def.bit_size != 32 || n != 3) {
         ir_nir_fail(e, "unsupported compute system value");
         return;
      }
      for (unsigned c = 0; c < (e->generic ? 1u : 3u); c++) {
         if (in->intrinsic == nir_intrinsic_load_base_workgroup_id)
            ir_nir_printf(e, "s%u[%u] = resources->grid_base[%s];\n", id, c, e->generic ? "ins.imm[1]" : ir_generic_number(c));
         else {
            const char *value = in->intrinsic == nir_intrinsic_load_local_invocation_id ? "threadIdx" :
               in->intrinsic == nir_intrinsic_load_workgroup_id ? "group_id" :
               in->intrinsic == nir_intrinsic_load_num_workgroups ? "group_count" : "blockDim";
            if (e->generic)
               ir_nir_printf(e, "s%u[%u] = ins.imm[1] == 0 ? %s.x : ins.imm[1] == 1 ? %s.y : %s.z;\n", id, c, value, value, value);
            else
               ir_nir_printf(e, "s%u[%u] = %s.%c;\n", id, c, value, "xyz"[c]);
         }
      }
      return;
   case nir_intrinsic_load_local_invocation_index:
      ir_nir_printf(e, "s%u[0] = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);\n", id);
      return;
   case nir_intrinsic_barrier:
      if (ir_nir_region_marker(&in->instr)) {
         ir_nir_region_boundary(e, &in->instr);
         return;
      }
      if (e->nir->info.stage == MESA_SHADER_COMPUTE && e->rt_megakernel &&
          nir_intrinsic_execution_scope(in) == SCOPE_NONE &&
          nir_intrinsic_memory_scope(in) == SCOPE_NONE &&
          nir_intrinsic_memory_semantics(in) == 0 &&
          nir_intrinsic_memory_modes(in) == nir_var_mem_ubo) {
         /* These are the emitter's own roots, not NIR SSA pointers. An
          * opaque tied output prevents LLVM sharing their derived loads
          * with the dispatch preheader or another exclusive stage.
          */
         ir_nir_printf(e, "{ unsigned resource_words[2], ubo_words[2]; "
                          "__builtin_memcpy(resource_words, &resources, 8); "
                          "__builtin_memcpy(ubo_words, &ubos, 8); "
                          "asm volatile(\"\" : \"+v\"(resource_words[0]), \"+v\"(resource_words[1]), "
                          "\"+v\"(ubo_words[0]), \"+v\"(ubo_words[1])); "
                          "__builtin_memcpy(&resources, resource_words, 8); "
                          "__builtin_memcpy(&ubos, ubo_words, 8); }\n");
         return;
      }
      if (e->nir->info.stage == MESA_SHADER_TESS_CTRL &&
          (nir_intrinsic_execution_scope(in) == SCOPE_NONE ||
           nir_intrinsic_execution_scope(in) == SCOPE_SUBGROUP)) {
         ir_nir_printf(e, "__threadfence_block();\n");
         if (nir_intrinsic_execution_scope(in) == SCOPE_SUBGROUP)
            ir_nir_printf(e, "__builtin_amdgcn_wave_barrier();\n");
         return;
      }
      if ((e->nir->info.stage != MESA_SHADER_COMPUTE &&
           e->nir->info.stage != MESA_SHADER_FRAGMENT &&
           e->nir->info.stage != MESA_SHADER_VERTEX) ||
          (e->nir->info.stage != MESA_SHADER_COMPUTE &&
           nir_intrinsic_execution_scope(in) != SCOPE_NONE &&
           nir_intrinsic_execution_scope(in) != SCOPE_SUBGROUP) ||
          (nir_intrinsic_execution_scope(in) != SCOPE_NONE &&
           nir_intrinsic_execution_scope(in) != SCOPE_SUBGROUP &&
           nir_intrinsic_execution_scope(in) != SCOPE_WORKGROUP)) {
         ir_nir_fail(e, "unsupported barrier scope");
         return;
      }
      if (nir_intrinsic_memory_scope(in) > SCOPE_WORKGROUP)
         ir_nir_printf(e, "__threadfence();\n");
      else if (nir_intrinsic_memory_scope(in) != SCOPE_NONE)
         ir_nir_printf(e, "__threadfence_block();\n");
      if (nir_intrinsic_execution_scope(in) == SCOPE_SUBGROUP)
         ir_nir_printf(e, "__builtin_amdgcn_wave_barrier();\n");
      else if (nir_intrinsic_execution_scope(in) != SCOPE_NONE)
         ir_nir_printf(e, "__syncthreads();\n");
      return;
   default:
      break;
   }
   switch (in->intrinsic) {
   case nir_intrinsic_load_per_vertex_input: {
      unsigned slot = nir_intrinsic_io_semantics(in).location;
      unsigned component = nir_intrinsic_component(in);
      ir_nir_source(x, sizeof(x), in->src[0], 0, 'u');
      ir_nir_source(y, sizeof(y), in->src[1], 0, 'u');
      if (e->nir->info.stage != MESA_SHADER_GEOMETRY || in->def.bit_size != 32 ||
          slot >= 64 || component + n > 4) {
         ir_nir_fail(e, "unsupported geometry input");
         return;
      }
      ir_nir_printf(e, "{ unsigned vertex = %s, offset = %s;\n", x, y);
      for (unsigned c = 0; c < n; c++)
         ir_nir_printf(e, "s%u[%u] = vertex < %s && offset < %s ? "
                       "__float_as_uint(((const float*)inputs)["
                       "(size_t)input_indices[vertex]*256u+4u*(%s+offset)+%s]) : 0u;\n",
                       id, c, e->generic ? "ins.imm[2]" : ir_generic_number(e->nir->info.gs.vertices_in),
                       e->generic ? "(64u-ins.imm[0])" : ir_generic_number(64-slot),
                       e->generic ? "ins.imm[0]" : ir_generic_number(slot),
                       e->generic ? "ins.imm[1]" : ir_generic_number(component+c));
      ir_nir_printf(e, "}\n");
      return;
   }
   case nir_intrinsic_emit_vertex_with_counter: {
      if (e->nir->info.stage != MESA_SHADER_GEOMETRY || nir_intrinsic_stream_id(in) >= IR_GS_MAX_STREAMS) {
         ir_nir_fail(e, "unsupported geometry stream");
         return;
      }
      ir_nir_source(x, sizeof(x), in->src[0], 0, 'u');
      ir_nir_source(y, sizeof(y), in->src[1], 0, 'u');
      ir_nir_printf(e, "{ unsigned vertex = %s, strip = %s;\n", x, y);
      ir_nir_printf(e, "if (vertex < %s) {\n", e->generic ? "ins.imm[0]" : ir_generic_number(e->nir->info.gs.vertices_out));
      ir_nir_printf(e, "streams[vertex] = %s;\n", e->generic ? "ins.imm[1]" : ir_generic_number(nir_intrinsic_stream_id(in)));
      ir_nir_printf(e, "for (unsigned slot = 0; slot < 64; slot++) "
                    "emitted[vertex * 64u + slot] = outputs[slot];\n");
      switch (e->nir->info.gs.output_primitive) {
      case MESA_PRIM_POINTS:
         ir_nir_printf(e, "indices[vertex*3u] = indices[vertex*3u+1] = indices[vertex*3u+2] = vertex;\n");
         break;
      case MESA_PRIM_LINE_STRIP:
         ir_nir_printf(e, "if (strip >= 1) { indices[vertex*3u] = vertex-1; "
                       "indices[vertex*3u+1] = indices[vertex*3u+2] = vertex; }\n");
         break;
      case MESA_PRIM_TRIANGLE_STRIP:
         ir_nir_printf(e, "if (strip >= 2) { if (flatshade_first) { "
                       "indices[vertex*3u] = vertex-2; "
                       "indices[vertex*3u+1] = vertex-1+(strip&1u); "
                       "indices[vertex*3u+2] = vertex-(strip&1u); } else { "
                       "indices[vertex*3u] = vertex-2+(strip&1u); "
                       "indices[vertex*3u+1] = vertex-1-(strip&1u); "
                       "indices[vertex*3u+2] = vertex; }}\n");
         break;
      default: ir_nir_fail(e, "geometry topology"); return;
      }
      ir_nir_printf(e, "}}\n");
      return;
   }
   case nir_intrinsic_end_primitive_with_counter:
   case nir_intrinsic_set_vertex_and_primitive_count:
      if (e->nir->info.stage != MESA_SHADER_GEOMETRY || nir_intrinsic_stream_id(in) >= IR_GS_MAX_STREAMS)
         ir_nir_fail(e, "unsupported geometry counter");
      return;
   case nir_intrinsic_load_primitive_id:
      if (e->nir->info.stage != MESA_SHADER_GEOMETRY) {
         ir_nir_fail(e, "primitive ID outside geometry stage");
         return;
      }
      ir_nir_printf(e, "s%u[0] = primitive_id;\n", id);
      return;
   case nir_intrinsic_load_invocation_id:
      if (e->nir->info.stage != MESA_SHADER_GEOMETRY) {
         ir_nir_fail(e, "invocation ID outside geometry stage");
         return;
      }
      ir_nir_printf(e, "s%u[0] = invocation_id;\n", id);
      return;
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input:
   case nir_intrinsic_load_output: {
      unsigned slot = nir_intrinsic_io_semantics(in).location;
      if (in->intrinsic == nir_intrinsic_load_output &&
          nir_intrinsic_io_semantics(in).dual_source_blend_index) {
         if (e->nir->info.stage != MESA_SHADER_FRAGMENT ||
             (slot != FRAG_RESULT_COLOR && slot != FRAG_RESULT_DATA0)) {
            ir_nir_fail(e, "secondary fragment output requires color location zero");
            return;
         }
         slot = FRAG_RESULT_DUAL_SRC_BLEND;
      }
      unsigned component = nir_intrinsic_component(in);
      unsigned index =
          in->intrinsic == nir_intrinsic_load_interpolated_input ? 1 : 0;
      ir_nir_source(x, sizeof(x), in->src[index], 0, 'u');
      /* VS-private second bank contains the high dvec2 half. Outputs and
       * inputs of all other stages retain their existing64-slot ABI.
       */
      bool high = nir_intrinsic_io_semantics(in).high_dvec2;
      if (in->def.bit_size != 32 ||
          (high && (e->nir->info.stage != MESA_SHADER_VERTEX ||
                    in->intrinsic != nir_intrinsic_load_input)) ||
          slot >= 64 || component + n > 4) {
         ir_nir_fail(e, "unsupported IO location/component");
         return;
      }
      if (in->intrinsic == nir_intrinsic_load_interpolated_input && !e->generic) {
         nir_instr *parent = nir_def_instr(in->src[0].ssa);
         if (e->nir->info.stage != MESA_SHADER_FRAGMENT ||
             parent->type != nir_instr_type_intrinsic) {
            ir_nir_fail(e, "interpolated input needs fragment barycentrics");
            return;
         }
         nir_intrinsic_op bary = nir_instr_as_intrinsic(parent)->intrinsic;
         bool centroid = bary == nir_intrinsic_load_barycentric_centroid;
         if (!centroid && bary != nir_intrinsic_load_barycentric_at_sample &&
             bary != nir_intrinsic_load_barycentric_at_offset &&
             bary != nir_intrinsic_load_barycentric_pixel &&
             bary != nir_intrinsic_load_barycentric_sample) {
            ir_nir_fail(e, "unsupported interpolation barycentrics");
            return;
         }
         char bx[160], by[160];
         ir_nir_source(bx, sizeof(bx), in->src[0], 0, 'f');
         ir_nir_source(by, sizeof(by), in->src[0], 1, 'f');
         ir_nir_printf(e, "{ unsigned offset = %s; float4 value = offset < %u ? "
                          "ir_fragment_explicit_input(interp, %u + offset, %s, %s, %s) : "
                          "make_float4(0.f,0.f,0.f,0.f);\n", x, 64 - slot, slot,
                          bx, by, centroid ? "true" : "false");
         for (unsigned c = 0; c < n; c++)
            ir_nir_printf(e, "s%u[%u] = __float_as_uint(((const float*)&value)[%u]);\n",
                          id, c, component + c);
         ir_nir_printf(e, "}\n");
         return;
      }
      ir_nir_printf(e, "{ unsigned offset = %s;\n", x);
      for (unsigned c = 0; c < n; c++)
         ir_nir_printf(e,
                       "s%u[%u] = offset < %s ? __float_as_uint(((const "
                       "float*)%s)[4u*(%s+offset)+%s]) : 0u;\n",
                       id, c, e->generic ? "(64u - ins.imm[0])" : ir_generic_number(64 - slot),
                       in->intrinsic == nir_intrinsic_load_output ? "outputs"
                                                                  : "inputs",
                       e->generic ? "ins.imm[0]" : ir_generic_number(slot + (high ? IR_VERTEX_HIGH_SLOTS : 0)),
                       e->generic ? "ins.imm[1]" : ir_generic_number(component + c));
      ir_nir_printf(e, "}\n");
      return;
   }
   case nir_intrinsic_store_output: {
      unsigned slot = nir_intrinsic_io_semantics(in).location,
               component = nir_intrinsic_component(in);
      /* Handle already-lowered NIR as well as Mesa's dedicated secondary
       * slot option: indexed color zero must not overwrite primary color.
       */
      if (nir_intrinsic_io_semantics(in).dual_source_blend_index) {
         if (e->nir->info.stage != MESA_SHADER_FRAGMENT ||
             (slot != FRAG_RESULT_COLOR && slot != FRAG_RESULT_DATA0)) {
            ir_nir_fail(e, "secondary fragment output requires color location zero");
            return;
         }
         slot = FRAG_RESULT_DUAL_SRC_BLEND;
      }
      if (slot < 64) {
         if (nir_src_is_const(in->src[1])) {
            unsigned offset = nir_src_as_uint(in->src[1]);
            if (offset < 64 - slot)
               e->resources.output_slots |= BITFIELD64_BIT(slot + offset);
         } else {
            /* Dynamic semantic offsets may select any remaining slot. */
            e->resources.output_slots |= ~BITFIELD64_MASK(slot);
         }
      }
      ir_nir_source(y, sizeof(y), in->src[1], 0, 'u');
      if (in->src[0].ssa->bit_size != 32 ||
          slot >= 64 || component + in->num_components > 4) {
         ir_nir_fail(e, "unsupported output location/component");
         return;
      }
      ir_nir_printf(e, "{ unsigned offset = %s; if (offset < %s) {\n",
                    y, e->generic ? "(64u - ins.imm[0])" : ir_generic_number(64 - slot));
      for (unsigned c = 0; c < in->num_components; c++)
         if (nir_intrinsic_write_mask(in) & (1u << c)) {
            ir_nir_source(x, sizeof(x), in->src[0], c, 'f');
            ir_nir_printf(e, "((float*)outputs)[4u*(%s+offset)+%s] = %s;\n",
                          e->generic ? "ins.imm[0]" : ir_generic_number(slot),
                          e->generic ? "ins.imm[1]" : ir_generic_number(component + c), x);
         }
      ir_nir_printf(e, "}}\n");
      if (e->draw_cull && e->resources.position_affine_input && slot == VARYING_SLOT_POS) {
         ir_nir_printf(e, "if (cull_output) {\n");
         unsigned serial = 0;
         struct hash_table *done = _mesa_pointer_hash_table_create(NULL);
         if (!done) {
            ir_nir_fail(e, "draw cull interval allocation failed");
            return;
         }
         for (unsigned c = 0; c < 4; c++) {
            unsigned id = ir_nir_cull_interval(e, nir_get_scalar(in->src[0].ssa, c), &serial, done);
            ir_nir_printf(e, "cull_output[%u] = ci%u;\n", c, id);
         }
         _mesa_hash_table_destroy(done, NULL);
         ir_nir_printf(e, "}\n");
      }
      return;
   }
   case nir_intrinsic_load_constant: {
      unsigned bits = in->def.bit_size;
      if (!e->constants_name || (bits != 8 && bits != 16 && bits != 32 && bits != 64)) {
         ir_nir_fail(e, "unsupported constant data load");
         return;
      }
      const char *type = bits == 64 ? "unsigned long long" : bits == 16 ? "unsigned short" :
                         bits == 8 ? "unsigned char" : "unsigned";
      unsigned bytes = bits / 8, base = nir_intrinsic_base(in), range = nir_intrinsic_range(in);
      ir_nir_source(y, sizeof(y), in->src[0], 0, 'u');
      /* Same contract as local scratch: misaligned or out-of-range reads
       * return zero rather than leaving the table. */
      ir_nir_printf(e, "{ unsigned offset = %s;\n", y);
      for (unsigned c = 0; c < n; c++) {
         unsigned displacement = c * bytes;
         unsigned limit = range >= displacement + bytes ? range - displacement - bytes : 0;
         bool any = range >= displacement + bytes && base + range <= e->nir->constant_data_size;
         ir_nir_printf(e, "{ bool ok_ = %s && !(offset & %uu) && offset <= %uu; %s r_ = 0; "
                          "if (ok_) __builtin_memcpy(&r_, %s_constants + %uu + offset + %uu, %u); s%u[%u] = r_; }\n",
                       any ? "true" : "false", bits < 32 ? bytes - 1 : 3, limit, type,
                       e->constants_name, base, displacement, bytes, id, c);
      }
      ir_nir_printf(e, "}\n");
      return;
   }
   case nir_intrinsic_load_scratch:
   case nir_intrinsic_store_scratch: {
      bool load = in->intrinsic == nir_intrinsic_load_scratch;
      unsigned count = load ? n : in->num_components;
      unsigned bits = load ? in->def.bit_size : in->src[0].ssa->bit_size;
      if ((bits != 8 && bits != 16 && bits != 32 && bits != 64) || count > 4) {
         ir_nir_fail(e, "unsupported local scratch access size");
         return;
      }
      ir_nir_source(y, sizeof(y), in->src[load ? 0 : 1], 0, 'u');
      /* Out-of-range or misaligned accesses go to a private pad slot
       * unconditionally, so no access sits behind a guarded branch; loads return 0.
       */
      ir_nir_printf(e, "{ unsigned offset = %s;\n", y);
      for (unsigned c = 0; c < count; c++) {
         unsigned bytes = bits / 8, displacement = c * bytes;
         if (displacement + bytes > e->nir->scratch_size) {
            ir_nir_fail(e, "scratch access exceeds local allocation");
            return;
         }
         const char *type = bits == 64 ? "unsigned long long" : bits == 16 ? "unsigned short" :
                            bits == 8 ? "unsigned char" : "unsigned";
         unsigned alignment_mask = bits < 32 ? bytes - 1 : 3;
         if (load)
            ir_nir_printf(e, "{ bool ok_ = !(offset & %uu) && offset <= %uu; "
                             "unsigned o_ = ok_ ? offset + %uu : %uu; "
                             "%s r_ = ir_scratch_load<%s>((const unsigned __attribute__((address_space(5))) *)scratch, o_);"
                             "s%u[%u] = ok_ ? r_ : 0; }\n",
                          alignment_mask, e->nir->scratch_size - displacement - bytes,
                          displacement, e->scratch_pad, type, type, id, c);
         else if (nir_intrinsic_write_mask(in) & (1u << c)) {
            ir_nir_source(x, sizeof(x), in->src[0], c, 'u');
            ir_nir_printf(e, "{ bool ok_ = !(offset & %uu) && offset <= %uu; "
                             "unsigned o_ = ok_ ? offset + %uu : %uu; "
                             "ir_scratch_store<%s>((unsigned __attribute__((address_space(5))) *)scratch, o_, %s); }\n",
                          alignment_mask, e->nir->scratch_size - displacement - bytes,
                          displacement, e->scratch_pad, type, x);
         }
      }
      ir_nir_printf(e, "}\n");
      return;
   }
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ubo_vec4:
      ir_nir_source(x, sizeof(x), in->src[0], 0, 'u');
      ir_nir_source(y, sizeof(y), in->src[1], 0, 'u');
      if (in->def.bit_size != 8 && in->def.bit_size != 16 &&
          in->def.bit_size != 32 && in->def.bit_size != 64) {
         ir_nir_fail(e, "unsupported UBO load size");
         return;
      }
      /* Optimizations can speculate a UBO load from the untaken side of a
       * select. Check the recorded binding length before forming its pointer.
       * Saturate vec4 arithmetic on overflow; keep binding indices wide.
       * Subtract offset only after comparing it with the 32-bit size.
       */
      ir_nir_printf(e, "{ unsigned long long binding = %s; unsigned long long offset = %s;\n",
                    x, e->generic ? "generic_offset" : y);
      if (in->intrinsic == nir_intrinsic_load_ubo_vec4)
         ir_nir_printf(e, "unsigned long long base_offset = %s, component_offset = %s; "
                          "offset = offset <= (~0ull - component_offset) / 16ull - base_offset ? "
                          "16ull * (offset + base_offset) + component_offset : ~0ull;\n",
                       e->generic ? "ins.imm[0]" : ir_generic_number(nir_intrinsic_base(in)),
                       e->generic ? "ins.imm[1]" : ir_generic_number((in->def.bit_size / 8) * nir_intrinsic_component(in)));
      unsigned bytes = in->def.bit_size / 8;
      /* The interpreter's synthetic sources have no divergence information.
       * Poly tessellation also skips divergence analysis below. Neither may
       * use readfirstlane, even when the synthetic SSA appears uniform.
       */
      bool uniform = !e->generic &&
                     e->nir->info.stage != MESA_SHADER_TESS_CTRL &&
                     e->nir->info.stage != MESA_SHADER_TESS_EVAL &&
                     !nir_src_is_divergent(&in->src[0]) &&
                     !nir_src_is_divergent(&in->src[1]);
      if (uniform) {
         ir_nir_printf(e, "binding = ir_uniform_u64(binding); "
                          "offset = ir_uniform_u64(offset);\n"
                          "unsigned long long table = ir_uniform_u64((unsigned long long)ubos);\n"
                          "unsigned long long base = 0; unsigned size = 0;\n"
                          "if (table && binding < IR_MAX_CONST_BUFFERS) {\n"
                          "base = ir_uniform_load_aligned<unsigned long long>(table + "
                          "binding * sizeof(void*));\n"
                          "if (base) size = ir_uniform_load_aligned<unsigned>(table + "
                          "__builtin_offsetof(ir_ubo_table, sizes) + binding * sizeof(unsigned));\n"
                          "}\n");
         for (unsigned c = 0; c < n; c++) {
            ir_nir_printf(e, "s%u[%u] = 0;\n", id, c);
            ir_nir_printf(e, "if (base && offset <= size && %uull <= size - offset) "
                             "s%u[%u] = ir_uniform_load%s<%s>(base + offset + %u);\n",
                          (c + 1) * bytes, id, c,
                          bytes >= 4 && nir_intrinsic_align(in) >= bytes ? "_aligned" : "",
                          bytes == 8 ? "unsigned long long" : bytes == 4 ? "unsigned" :
                          bytes == 2 ? "unsigned short" : "unsigned char", c * bytes);
         }
         ir_nir_printf(e, "}\n");
         return;
      }
      /* Keep global loads separate from the zero result. Merging a global
       * UBO pointer with a private fallback array produces flat private loads
       * after inlining. Avoid that address-space join on affected targets. Check each scalar
       * directly so partially in-bounds vectors retain their valid components.
       */
      for (unsigned c = 0; c < n; c++) {
         if (e->target->quirks & IR_TARGET_QUIRK_UBO_GUARDED_LOAD) {
            ir_nir_printf(e, "s%u[%u] = 0;\n", id, c);
            ir_nir_printf(e, "if (ubos && binding < IR_MAX_CONST_BUFFERS && ubos[binding] && "
                             "offset <= ((const ir_ubo_table*)ubos)->sizes[binding] && "
                             "%uull <= ((const ir_ubo_table*)ubos)->sizes[binding] - offset) "
                             "__builtin_memcpy(&s%u[%u], ubos[binding] + offset + %u, %u);\n",
                          (c + 1) * bytes, id, c, c * bytes, bytes);
         } else {
            ir_nir_printf(e, "{ unsigned long long zero = 0; "
                             "const void *p = ubos && binding < IR_MAX_CONST_BUFFERS && ubos[binding] && "
                             "offset <= ((const ir_ubo_table*)ubos)->sizes[binding] && "
                             "%uull <= ((const ir_ubo_table*)ubos)->sizes[binding] - offset "
                             "? (const void *)(ubos[binding] + offset + %u) : (const void *)&zero; "
                             "__builtin_memcpy(&s%u[%u], p, %u); }\n",
                          (c + 1) * bytes, c * bytes, id, c, bytes);
         }
      }
      ir_nir_printf(e, "}\n");
      return;
   case nir_intrinsic_load_vertex_id:
      if (e->nir->info.stage == MESA_SHADER_TESS_EVAL) {
         ir_nir_printf(e, "s%u[0] = tess_index;\n", id);
         return;
      }
      ir_nir_printf(e, "s%u[0] = draw_id.vertex;\n", id);
      return;
   case nir_intrinsic_load_vertex_id_zero_base:
      ir_nir_printf(e, "s%u[0] = draw_id.vertex_zero_base;\n", id);
      return;
   case nir_intrinsic_load_view_index:
      ir_nir_printf(e, "s%u[0] = draw_id.view_index;\n", id);
      return;
   case nir_intrinsic_load_instance_id:
      ir_nir_printf(e, "s%u[0] = draw_id.instance;\n", id);
      return;
   case nir_intrinsic_load_base_vertex:
      ir_nir_printf(e, "s%u[0] = draw_id.base_vertex;\n", id);
      return;
   case nir_intrinsic_load_base_instance:
      ir_nir_printf(e, "s%u[0] = draw_id.base_instance;\n", id);
      return;
   case nir_intrinsic_load_point_coord:
      for (unsigned c = 0; c < n; c++)
         ir_nir_printf(e, "s%u[%u] = __float_as_uint(((const float*)&inputs[%u])[%s]);\n",
                       id, c, VARYING_SLOT_PNTC, e->generic ? "ins.imm[1]" : ir_generic_number(c));
      return;
   case nir_intrinsic_load_sample_id:
      e->resources.per_sample = 1;
      ir_nir_printf(e, "s%u[0] = sample.id;\n", id);
      return;
   case nir_intrinsic_load_sample_pos:
      e->resources.per_sample = 1;
      for (unsigned c = 0; c < n; c++)
         ir_nir_printf(e, "s%u[%u] = __float_as_uint(((const float*)&sample.x)[%s]);\n", id, c,
                       e->generic ? "ins.imm[1]" : ir_generic_number(c));
      return;
   case nir_intrinsic_load_sample_mask_in:
      ir_nir_printf(e, "s%u[0] = sample.mask;\n", id);
      return;
   case nir_intrinsic_load_barycentric_at_offset:
   case nir_intrinsic_load_barycentric_at_sample:
   case nir_intrinsic_load_barycentric_sample:
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid: {
      if (e->generic) {
         for (unsigned c = 0; c < n; c++)
            ir_nir_printf(e, "s%u[%u] = 0u;\n", id, c);
         return;
      }
      if (e->nir->info.stage != MESA_SHADER_FRAGMENT || n != 2 || in->def.bit_size != 32) {
         ir_nir_fail(e, "unsupported fragment barycentrics");
         return;
      }
      ir_nir_printf(e, "{ float2 pos = make_float2(interp ? floorf(interp->fragcoord.x)+.5f : 0.f, "
                       "interp ? floorf(interp->fragcoord.y)+.5f : 0.f);\n");
      if (in->intrinsic == nir_intrinsic_load_barycentric_at_offset) {
         ir_nir_source(x, sizeof(x), in->src[0], 0, 'f');
         ir_nir_source(y, sizeof(y), in->src[0], 1, 'f');
         ir_nir_printf(e, "pos.x += %s; pos.y += %s;\n", x, y);
      } else if (in->intrinsic == nir_intrinsic_load_barycentric_at_sample) {
         ir_nir_source(x, sizeof(x), in->src[0], 0, 'u');
         ir_nir_printf(e, "unsigned index = %s; unsigned count = interp ? interp->state->sample_count : 1u; "
                          "float2 sample_pos = interp && index < count ? ir_sample_position(index,count,*interp->state) : make_float2(.5f,.5f); "
                          "pos.x += sample_pos.x-.5f; pos.y += sample_pos.y-.5f;\n", x);
      } else if (in->intrinsic == nir_intrinsic_load_barycentric_sample) {
         e->resources.per_sample = 1;
         ir_nir_printf(e, "pos.x += sample.x-.5f; pos.y += sample.y-.5f;\n");
      }
      ir_nir_printf(e, "s%u[0] = __float_as_uint(pos.x); s%u[1] = __float_as_uint(pos.y); }\n", id, id);
      return;
   }
   case nir_intrinsic_load_front_face:
      ir_nir_printf(e, "s%u[0] = __float_as_uint(inputs[%u].x)%s;\n", id,
                    VARYING_SLOT_FACE, in->def.bit_size == 1 ? " & 1u" : "");
      return;
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_fine:
   case nir_intrinsic_ddy_coarse: {
      if (e->nir->info.stage != MESA_SHADER_FRAGMENT || in->def.bit_size != 32) {
         ir_nir_fail(e, "only 32-bit fragment derivatives supported");
         return;
      }
      bool vertical = in->intrinsic == nir_intrinsic_ddy ||
                      in->intrinsic == nir_intrinsic_ddy_fine ||
                      in->intrinsic == nir_intrinsic_ddy_coarse;
      bool coarse = in->intrinsic == nir_intrinsic_ddx_coarse ||
                    in->intrinsic == nir_intrinsic_ddy_coarse;
      unsigned mask = vertical ? 16 : 1;
      for (unsigned c = 0; c < n; c++) {
         ir_nir_source(x, sizeof(x), in->src[0], c, 'f');
         ir_nir_printf(e,
            "{ unsigned lane = threadIdx.x & (IR_WAVE_SIZE - 1u); float v = %s; "
            "float other = __shfl_xor(v, %u, IR_WAVE_SIZE); "
            "float d = (lane & %u) ? v - other : other - v;\n",
            x, mask, mask);
         if (coarse)
            ir_nir_printf(e, "d = __shfl(d, lane & ~17u, IR_WAVE_SIZE);\n");
         ir_nir_printf(e, "s%u[%u] = __float_as_uint(d); }\n", id, c);
      }
      return;
   }
   case nir_intrinsic_load_helper_invocation:
   case nir_intrinsic_is_helper_invocation:
      ir_nir_printf(e, "s%u[0] = %s;\n", id,
                    in->def.bit_size == 1 ? "(helper || demoted)" :
                                           "-(unsigned)(helper || demoted)");
      return;
   case nir_intrinsic_demote:
      ir_nir_printf(e, "demoted = true;\n");
      return;
   case nir_intrinsic_demote_if:
      ir_nir_source(x, sizeof(x), in->src[0], 0, 'u');
      ir_nir_printf(e, "demoted |= (%s != 0);\n", x);
      return;
   default:
      ir_nir_fail(e, "unsupported intrinsic: %s", op);
      return;
   }
}

static void
ir_nir_emit_texture_ms(struct ir_nir_emitter *e, nir_tex_instr *tex)
{
   int handle = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   bool bindless = handle >= 0;
   bool fetch = tex->op == nir_texop_txf_ms;
   bool size = tex->op == nir_texop_txs;
   bool samples = tex->op == nir_texop_texture_samples;
   unsigned coordinates = 2 + tex->is_array;
   if ((!fetch && !size && !samples) || tex->is_shadow ||
       tex->is_sparse || tex->embedded_sampler ||
       (!bindless && tex->texture_index >= IR_MAX_SAMPLERS) || tex->def.bit_size != 32 ||
       tex->def.num_components != (fetch ? 4 : size ? coordinates : 1) ||
       (tex->dest_type != nir_type_int32 && tex->dest_type != nir_type_uint32 &&
        (!fetch || tex->dest_type != nir_type_float32)) ||
       (fetch && tex->coord_components != coordinates)) {
      ir_nir_fail(e, "unsupported multisample texture operation %u", tex->op);
      return;
   }

   int coord = -1, sample = -1;
   for (unsigned i = 0; i < tex->num_srcs; i++) {
      if (bindless && (int)i == handle && tex->src[i].src.ssa->bit_size == 64 &&
          tex->src[i].src.ssa->num_components == 1)
         continue;
      /* TGSI TXQ supplies a constant zero LOD even for multisample size. */
      if ((fetch || size) && tex->src[i].src_type == nir_tex_src_lod &&
          tex->src[i].src.ssa->bit_size == 32 &&
          tex->src[i].src.ssa->num_components == 1 &&
          nir_src_is_const(tex->src[i].src) && nir_src_as_uint(tex->src[i].src) == 0)
         continue;
      int *index = NULL;
      unsigned components = 1;
      if (fetch && tex->src[i].src_type == nir_tex_src_coord) {
         index = &coord;
         components = coordinates;
      } else if (fetch && tex->src[i].src_type == nir_tex_src_ms_index) {
         index = &sample;
      }
      if (!index || *index >= 0 || tex->src[i].src.ssa->bit_size != 32 ||
          tex->src[i].src.ssa->num_components != components) {
         ir_nir_fail(e, "unsupported multisample texture source %u", tex->src[i].src_type);
         return;
      }
      *index = i;
   }
   if (fetch && (coord < 0 || sample < 0)) {
      ir_nir_fail(e, "missing multisample fetch source");
      return;
   }

   e->resources.textures |= bindless ? UINT32_MAX : e->texture_mask;
   const char *texture = "resources->textures[texture_index]";
   if (bindless) {
      char address[160];
      ir_nir_source(address, sizeof(address), tex->src[handle].src, 0, 'u');
      ir_nir_printf(e, "{ const ir_texture &texture = *(const ir_texture *)(%s);\n", address);
      texture = "texture";
   }
   if (fetch) {
      char x[160], y[160], layer[160] = "0", index[160];
      ir_nir_source(x, sizeof(x), tex->src[coord].src, 0, 'i');
      ir_nir_source(y, sizeof(y), tex->src[coord].src, 1, 'i');
      if (tex->is_array)
         ir_nir_source(layer, sizeof(layer), tex->src[coord].src, 2, 'i');
      ir_nir_source(index, sizeof(index), tex->src[sample].src, 0, 'i');
      ir_nir_printf(e, "{ float4 texel = ir_texel_fetch_ms(%s, "
                       "%s, %s, %s, %s);\n", texture, x, y, layer, index);
      for (unsigned c = 0; c < 4; c++)
         ir_nir_printf(e, "s%u[%u] = __float_as_uint(texel.%c);\n",
                       tex->def.index, c, "xyzw"[c]);
      ir_nir_printf(e, "}\n");
   } else if (size) {
      for (unsigned c = 0; c < 2; c++)
         ir_nir_printf(e, "s%u[%u] = %s.levels[0].%s;\n",
                       tex->def.index, c, texture, c ? "height" : "width");
      if (tex->is_array)
         ir_nir_printf(e, "s%u[2] = %s.layers;\n",
                       tex->def.index, texture);
   } else {
      ir_nir_printf(e, "s%u[0] = %s.sample_count;\n",
                    tex->def.index, texture);
   }
   if (bindless) ir_nir_printf(e, "}\n");
}

static void
ir_nir_emit_texture_buffer(struct ir_nir_emitter *e, nir_tex_instr *tex)
{
   bool fetch = tex->op == nir_texop_txf;
   for (unsigned i = tex->num_srcs; i-- > 0;) {
      if (tex->src[i].src_type == nir_tex_src_lod &&
          tex->src[i].src.ssa->bit_size == 32 &&
          tex->src[i].src.ssa->num_components == 1 &&
          nir_src_is_const(tex->src[i].src) && nir_src_as_uint(tex->src[i].src) == 0)
         nir_tex_instr_remove_src(tex, i);
   }
   if ((!fetch && tex->op != nir_texop_txs) || tex->is_array || tex->is_shadow ||
       tex->is_sparse || tex->embedded_sampler || tex->texture_index >= IR_MAX_SAMPLERS ||
       tex->def.bit_size != 32 || tex->def.num_components != (fetch ? 4 : 1) ||
       (tex->dest_type != nir_type_int32 && tex->dest_type != nir_type_uint32 &&
        (!fetch || tex->dest_type != nir_type_float32)) ||
       tex->num_srcs != (fetch ? 1 : 0) ||
       (fetch && (tex->coord_components != 1 || tex->src[0].src_type != nir_tex_src_coord ||
                  tex->src[0].src.ssa->bit_size != 32 ||
                  tex->src[0].src.ssa->num_components != 1))) {
      ir_nir_fail(e, "unsupported buffer texture operation %u", tex->op);
      return;
   }
   e->resources.textures |= e->texture_mask;
   e->resources.buffer_textures |= e->texture_mask;
   if (fetch) {
      char coord[160];
      ir_nir_source(coord, sizeof(coord), tex->src[0].src, 0, 'i');
      ir_nir_printf(e, "{ float4 texel = ir_texel_fetch_2d(resources->textures[%s], "
                       "%s, 0, 0, 0);\n", "texture_index", coord);
      for (unsigned c = 0; c < 4; c++)
         ir_nir_printf(e, "s%u[%u] = __float_as_uint(texel.%c);\n",
                       tex->def.index, c, "xyzw"[c]);
      ir_nir_printf(e, "}\n");
   } else {
      ir_nir_printf(e, "s%u[0] = resources->textures[%s].levels[0].width;\n",
                    tex->def.index, "texture_index");
   }
}

/* Keep descriptor state runtime; only shader instruction facts enter the
 * template type. The startup interpreter shares the generic body instead of
 * instantiating every texture shape. Ordinary GL and bindless shaders use the
 * same specialization, independent of their descriptor addressing scheme.
 */
static void
ir_nir_texture_traits(char *out, size_t size, const struct ir_nir_emitter *e,
                      const nir_tex_instr *tex)
{
   if (e->generic) {
      snprintf(out, size, "ir_texture_traits<>");
      return;
   }
   unsigned dimension = tex->sampler_dim == GLSL_SAMPLER_DIM_1D ? 1 :
                        tex->sampler_dim == GLSL_SAMPLER_DIM_3D ? 3 : 2;
   snprintf(out, size, "ir_texture_traits<%u, %u, %u, %u, %u, %u, %u, %u>",
            dimension, tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE,
            tex->is_array, tex->is_shadow,
            tex->is_shadow && tex->is_new_style_shadow,
            nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0,
            tex->op == nir_texop_txb,
            e->nir->info.stage == MESA_SHADER_FRAGMENT);
}

static void
ir_nir_emit_texture_static(struct ir_nir_emitter *e, nir_tex_instr *tex)
{
   char traits[128];
   ir_nir_texture_traits(traits, sizeof(traits), e, tex);
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
      ir_nir_emit_texture_buffer(e, tex);
      return;
   }
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_MS) {
      ir_nir_emit_texture_ms(e, tex);
      return;
   }
   bool gather = tex->op == nir_texop_tg4;
   bool lod_query = tex->op == nir_texop_lod;
   bool levels_query = tex->op == nir_texop_query_levels;
   bool implicit = e->nir->info.stage == MESA_SHADER_FRAGMENT &&
                   (tex->op == nir_texop_tex || tex->op == nir_texop_txb || lod_query);
   bool fetch = tex->op == nir_texop_txf;
   bool size_query = tex->op == nir_texop_txs;
   bool sampler = !fetch && !size_query && !levels_query;
   bool has_coord = !size_query && !levels_query;
   unsigned dimension = tex->sampler_dim == GLSL_SAMPLER_DIM_1D ? 1 :
                        tex->sampler_dim == GLSL_SAMPLER_DIM_3D ? 3 : 2;
   bool cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   unsigned coordinates = (cube ? 3 : dimension) + (tex->is_array && !lod_query);
   if ((tex->op != nir_texop_tex && tex->op != nir_texop_txb &&
        tex->op != nir_texop_txl && tex->op != nir_texop_txd &&
        !fetch && !size_query && !gather && !lod_query && !levels_query) ||
       (tex->sampler_dim != GLSL_SAMPLER_DIM_1D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_3D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_RECT && !cube) ||
       (cube && fetch) ||
       (gather && dimension != 2) ||
       (gather && tex->is_gather_implicit_lod) ||
       (lod_query && (e->nir->info.stage != MESA_SHADER_FRAGMENT ||
                      tex->sampler_dim == GLSL_SAMPLER_DIM_RECT)) ||
       (tex->is_array && tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_1D && !cube) ||
       (tex->sampler_dim == GLSL_SAMPLER_DIM_RECT &&
        (tex->op == nir_texop_txb || tex->op == nir_texop_txl || levels_query)) ||
       (tex->is_shadow && has_coord && !lod_query && (!sampler || dimension == 3)) || tex->is_sparse || tex->embedded_sampler ||
       ((size_query || levels_query) ? tex->dest_type != nir_type_int32 :
        lod_query ? tex->dest_type != nir_type_float32 :
        tex->dest_type != nir_type_float32 && tex->dest_type != nir_type_int32 &&
        tex->dest_type != nir_type_uint32) ||
       tex->def.num_components != (size_query ? dimension + tex->is_array :
                                  levels_query ? 1 : lod_query ? 2 : gather ? 4 :
                                  tex->is_shadow && tex->is_new_style_shadow ? 1 : 4) ||
       tex->def.bit_size != 32 || (has_coord && tex->coord_components != coordinates) ||
       tex->texture_index >= IR_MAX_SAMPLERS ||
       (sampler && tex->sampler_index >= IR_MAX_SAMPLERS)) {
      ir_nir_fail(e, "unsupported texture operation %u", tex->op);
      return;
   }

   int coord = -1, lod = -1, dx = -1, dy = -1, comparator = -1, offset = -1;
   if (nir_tex_instr_has_explicit_tg4_offsets(tex)) {
      ir_nir_fail(e, "four-offset gather was not lowered");
      return;
   }
   for (unsigned i = 0; i < tex->num_srcs; i++) {
      int *index = NULL;
      unsigned components = 1;
      switch (tex->src[i].src_type) {
      case nir_tex_src_coord:
         if (has_coord)
            index = &coord;
         components = coordinates;
         break;
      case nir_tex_src_comparator:
         if (tex->is_shadow && !lod_query)
            index = &comparator;
         break;
      case nir_tex_src_offset:
         if (has_coord && !cube && !lod_query)
            index = &offset;
         components = dimension;
         break;
      case nir_tex_src_bias:
         if (tex->op == nir_texop_txb)
            index = &lod;
         break;
      case nir_tex_src_lod:
         if (tex->op == nir_texop_txl || fetch || size_query || levels_query)
            index = &lod;
         break;
      case nir_tex_src_ddx:
      case nir_tex_src_ddy:
         if (tex->op == nir_texop_txd) {
            index = tex->src[i].src_type == nir_tex_src_ddx ? &dx : &dy;
            components = cube ? 3 : dimension;
         }
         break;
      default:
         break;
      }
      if (!index || *index >= 0 || tex->src[i].src.ssa->bit_size != 32 ||
          tex->src[i].src.ssa->num_components != components) {
         ir_nir_fail(e, "unsupported texture source %u", tex->src[i].src_type);
         return;
      }
      *index = i;
   }
   if ((tex->is_shadow && has_coord && !lod_query && comparator < 0) || (has_coord && coord < 0) ||
       ((tex->op == nir_texop_txb || tex->op == nir_texop_txl || fetch ||
         (size_query && tex->sampler_dim != GLSL_SAMPLER_DIM_RECT)) && lod < 0) ||
       (tex->op == nir_texop_txd && (dx < 0 || dy < 0))) {
      ir_nir_fail(e, "missing texture source");
      return;
   }

   if (lod_query) {
      if (tex->instr.block->divergent) {
         ir_nir_fail(e, "LOD query with divergent control flow needs quad reconvergence");
         return;
      }
      e->resources.needs_quads = true;
   }
   e->resources.textures |= e->texture_mask;
   if (sampler && !gather)
      e->resources.filtered_samplers |= e->sampler_mask;
   if (levels_query) {
      ir_nir_printf(e, "s%u[0] = resources->textures[texture_index].last_level + 1u;\n",
                    tex->def.index);
      return;
   }
   char offsets[3][160] = {"0", "0", "0"};
   if (offset >= 0)
      for (unsigned c = 0; c < dimension; c++)
         ir_nir_source(offsets[c], sizeof(offsets[c]), tex->src[offset].src, c, 'i');
   if (size_query) {
      char level[160] = "0";
      if (lod >= 0)
         ir_nir_source(level, sizeof(level), tex->src[lod].src, 0, 'i');
      ir_nir_printf(e, "{ int lod = %s; const ir_texture &texture = "
                       "resources->textures[%s];\n", level, "texture_index");
      for (unsigned c = 0; c < dimension; c++)
         ir_nir_printf(e, "s%u[%u] = lod >= 0 && (unsigned)lod <= texture.last_level ? "
                          "texture.levels[lod].%s : 0u;\n",
                       tex->def.index, c, c == 0 ? "width" : c == 1 ? "height" : "depth");
      if (tex->is_array)
         ir_nir_printf(e, "s%u[%u] = texture.layers%s;\n", tex->def.index, dimension,
                       cube ? " / 6" : "");
      ir_nir_printf(e, "}\n");
      return;
   }

   if (cube) {
      char position[3][160], level[160] = "0.0f", reference[160] = "0.0f";
      char shader_bias[160] = "0.0f";
      char array_layer[160] = "0.0f";
      if (tex->is_array && !lod_query)
         ir_nir_source(array_layer, sizeof(array_layer), tex->src[coord].src, 3, 'f');
      for (unsigned c = 0; c < 3; c++)
         ir_nir_source(position[c], sizeof(position[c]), tex->src[coord].src, c, 'f');
      if (lod >= 0)
         ir_nir_source(tex->op == nir_texop_txb ? shader_bias : level,
                       sizeof(level), tex->src[lod].src, 0, 'f');
      if (comparator >= 0)
         ir_nir_source(reference, sizeof(reference), tex->src[comparator].src, 0, 'f');
      e->resources.samplers |= e->sampler_mask;
      e->resources.cube_samplers |= e->sampler_mask;
      if (implicit)
         e->resources.implicit_samplers |= e->sampler_mask;
      ir_nir_printf(e, "{ float3 direction = make_float3(%s, %s, %s);\n"
                       "unsigned face = ir_cube_face(direction);\n"
                       "float2 uv = ir_cube_project(direction, face);\n"
                       "float lod = %s;\n", position[0], position[1], position[2], level);
      if (implicit) {
         ir_nir_printf(e,
            "if (%s || __ballot(resources->needs_texture_gradients & (1u << sampler_index))) {\n"
            "unsigned lane = threadIdx.x & (IR_WAVE_SIZE - 1u);\n"
            "float3 dx, dy;\n", lod_query ? "true" : "false");
         for (unsigned c = 0; c < 3; c++) {
            char v = "xyz"[c];
            ir_nir_printf(e,
               "{ float v = direction.%c; float x = __shfl_xor(v, 1, IR_WAVE_SIZE); "
               "float y = __shfl_xor(v, 16, IR_WAVE_SIZE);\n"
               "dx.%c = (lane & 1u) ? v - x : x - v; "
               "dy.%c = (lane & 16u) ? v - y : y - v; }\n", v, v, v);
         }
         ir_nir_printf(e, "if (%s || (resources->needs_texture_gradients & (1u << sampler_index))) "
                          "lod += ir_cube_lod<%s>(resources->textures[%s], "
                          "resources->samplers[%s], direction, dx, dy, face, %s); }\n",
                       lod_query ? "true" : "false", traits, "texture_index", "sampler_index",
                       lod_query ? "true" : "false");
      } else if (tex->op == nir_texop_txd) {
         char gradient[6][160];
         for (unsigned c = 0; c < 3; c++) {
            ir_nir_source(gradient[c], sizeof(gradient[c]), tex->src[dx].src, c, 'f');
            ir_nir_source(gradient[c + 3], sizeof(gradient[c + 3]), tex->src[dy].src, c, 'f');
         }
         ir_nir_printf(e, "lod = ir_cube_lod<%s>(resources->textures[%s], "
                          "resources->samplers[%s], direction, "
                          "make_float3(%s, %s, %s), make_float3(%s, %s, %s), face);\n", traits,
                       "texture_index", "sampler_index",
                       gradient[0], gradient[1], gradient[2],
                       gradient[3], gradient[4], gradient[5]);
      }
      if (tex->is_array && !lod_query)
         ir_nir_printf(e, "face += 6 * (unsigned)fminf(fmaxf(floorf(%s + 0.5f), 0.f), "
                          "(float)(resources->textures[%s].layers / 6 - 1));\n",
                       array_layer, "texture_index");
      if (lod_query) {
         ir_nir_printf(e, "float2 result = ir_texture_query_lod(resources->textures[texture_index], "
                          "resources->samplers[sampler_index], lod);\n"
                          "s%u[0] = __float_as_uint(result.x); s%u[1] = __float_as_uint(result.y); }\n",
                       tex->def.index, tex->def.index);
         return;
      }
      if (gather)
         ir_nir_printf(e, "float4 texel = ir_texture_gather<%s>(resources, texture_index, sampler_index, "
                          "uv.x, uv.y, (float)face, %s, %s, %s, make_int2(%s, %s));\n", traits,
                       tex->is_shadow ? "true" : "false", reference, e->generic ? "ins.imm[3]" : ir_generic_number(tex->component),
                       offsets[0], offsets[1]);
      else
         ir_nir_printf(e, "float4 texel = ir_sample_2d<%s>(resources, %s, %s, uv.x, uv.y, "
                       "(float)face, lod, %s, %s, %s, 0, 0, 0, %s);\n", traits,
                    "texture_index", "sampler_index",
                    tex->is_shadow ? "true" : "false",
                    tex->is_shadow && tex->is_new_style_shadow ? "true" : "false", reference, shader_bias);
      for (unsigned c = 0; c < tex->def.num_components; c++)
         ir_nir_printf(e, "s%u[%u] = __float_as_uint(texel.%c);\n",
                       tex->def.index, c, "xyzw"[c]);
      ir_nir_printf(e, "}\n");
      return;
   }

   char s[160], t[160] = "0.5f", layer[160] = "0", level[160] = "0.0f";
   char shader_bias[160] = "0.0f";
   if (fetch) {
      ir_nir_source(s, sizeof(s), tex->src[coord].src, 0, 'i');
      snprintf(t, sizeof(t), "0");
      if (dimension >= 2)
         ir_nir_source(t, sizeof(t), tex->src[coord].src, 1, 'i');
      if (tex->is_array || dimension == 3)
         ir_nir_source(layer, sizeof(layer), tex->src[coord].src,
                       dimension == 3 ? 2 : dimension, 'i');
      ir_nir_source(level, sizeof(level), tex->src[lod].src, 0, 'i');
      ir_nir_printf(e, "{ float4 texel = ir_texel_fetch_2d<%s>(resources->textures[%s], "
                       "(%s) + (%s), (%s) + (%s), (%s) + (%s), %s);\n", traits,
                    "texture_index", s, offsets[0], t, offsets[1], layer,
                    dimension == 3 ? offsets[2] : "0", level);
      for (unsigned c = 0; c < 4; c++)
         ir_nir_printf(e, "s%u[%u] = __float_as_uint(texel.%c);\n",
                       tex->def.index, c, "xyzw"[c]);
      ir_nir_printf(e, "}\n");
      return;
   }
   ir_nir_source(s, sizeof(s), tex->src[coord].src, 0, 'f');
   if (dimension >= 2)
      ir_nir_source(t, sizeof(t), tex->src[coord].src, 1, 'f');
   if ((tex->is_array && !lod_query) || dimension == 3)
      ir_nir_source(layer, sizeof(layer), tex->src[coord].src,
                    dimension == 3 ? 2 : dimension, 'f');
   if (lod >= 0)
      ir_nir_source(tex->op == nir_texop_txb ? shader_bias : level,
                    sizeof(level), tex->src[lod].src, 0, 'f');
   e->resources.samplers |= e->sampler_mask;
   if (dimension == 3)
      e->resources.volume_samplers |= e->sampler_mask;
   if (implicit)
      e->resources.implicit_samplers |= e->sampler_mask;
   ir_nir_printf(e, "{ float s = %s, t = %s, r = %s, lod = %s;\n", s, t, layer, level);
   if (implicit) {
      ir_nir_printf(e,
         "if (%s || __ballot(resources->needs_texture_gradients & (1u << sampler_index))) {\n"
         "unsigned base = (threadIdx.x & (IR_WAVE_SIZE - 1u)) & ~17u;\n"
         "float s0 = __shfl(s, base, IR_WAVE_SIZE), t0 = __shfl(t, base, IR_WAVE_SIZE);\n"
         "float dsdx = __shfl(s, base | 1u, IR_WAVE_SIZE) - s0;\n"
         "float dtdx = __shfl(t, base | 1u, IR_WAVE_SIZE) - t0;\n"
         "float dsdy = __shfl(s, base | 16u, IR_WAVE_SIZE) - s0;\n"
         "float dtdy = __shfl(t, base | 16u, IR_WAVE_SIZE) - t0;\n"
         "float r0 = __shfl(r, base, IR_WAVE_SIZE);\n"
         "float drdx = __shfl(r, base | 1u, IR_WAVE_SIZE) - r0;\n"
         "float drdy = __shfl(r, base | 16u, IR_WAVE_SIZE) - r0;\n"
         "if (%s || (resources->needs_texture_gradients & (1u << sampler_index))) "
         "lod += ir_texture_lod<%s>(resources->textures[%s], resources->samplers[%s], dsdx, dtdx, dsdy, dtdy, drdx, drdy, %s);\n"
         "}\n", lod_query ? "true" : "false", lod_query ? "true" : "false", traits, "texture_index", "sampler_index",
         lod_query ? "true" : "false");
   } else if (tex->op == nir_texop_txd) {
      char gradient[6][160] = {"0.0f", "0.0f", "0.0f", "0.0f", "0.0f", "0.0f"};
      ir_nir_source(gradient[0], sizeof(gradient[0]), tex->src[dx].src, 0, 'f');
      if (dimension >= 2)
         ir_nir_source(gradient[1], sizeof(gradient[1]), tex->src[dx].src, 1, 'f');
      ir_nir_source(gradient[2], sizeof(gradient[2]), tex->src[dy].src, 0, 'f');
      if (dimension >= 2)
         ir_nir_source(gradient[3], sizeof(gradient[3]), tex->src[dy].src, 1, 'f');
      if (dimension == 3) {
         ir_nir_source(gradient[4], sizeof(gradient[4]), tex->src[dx].src, 2, 'f');
         ir_nir_source(gradient[5], sizeof(gradient[5]), tex->src[dy].src, 2, 'f');
      }
      ir_nir_printf(e, "lod = ir_texture_lod<%s>(resources->textures[%s], resources->samplers[%s], %s, %s, %s, %s, %s, %s);\n", traits,
                    "texture_index", "sampler_index", gradient[0], gradient[1],
                    gradient[2], gradient[3], gradient[4], gradient[5]);
   }
   char reference[160] = "0.0f";
   if (comparator >= 0)
      ir_nir_source(reference, sizeof(reference), tex->src[comparator].src, 0, 'f');
   if (lod_query) {
      ir_nir_printf(e, "float2 result = ir_texture_query_lod(resources->textures[texture_index], "
                       "resources->samplers[sampler_index], lod);\n"
                       "s%u[0] = __float_as_uint(result.x); s%u[1] = __float_as_uint(result.y); }\n",
                    tex->def.index, tex->def.index);
      return;
   }
   if (gather)
      ir_nir_printf(e, "float4 texel = ir_texture_gather<%s>(resources, texture_index, sampler_index, "
                       "s, t, r, %s, %s, %s, make_int2(%s, %s));\n", traits,
                    tex->is_shadow ? "true" : "false", reference, e->generic ? "ins.imm[3]" : ir_generic_number(tex->component),
                    offsets[0], offsets[1]);
   else
      ir_nir_printf(e, "float4 texel = ir_sample_2d<%s>(resources, %s, %s, s, t, %s, lod, %s, %s, %s, %s, %s, %s, %s);\n", traits,
                 "texture_index", "sampler_index", layer,
                 tex->is_shadow ? "true" : "false",
                 tex->is_shadow && tex->is_new_style_shadow ? "true" : "false",
                 reference, offsets[0], offsets[1], offsets[2], shader_bias);
   for (unsigned c = 0; c < tex->def.num_components; c++)
      ir_nir_printf(e, "s%u[%u] = __float_as_uint(texel.%c);\n",
                    tex->def.index, c, "xyzw"[c]);
   ir_nir_printf(e, "}\n");
}

/* Runtime descriptors use the same codecs/filtering as indexed GL resources,
 * without copying the full GL table into each compute invocation. */
static void
ir_nir_emit_bindless_texture(struct ir_nir_emitter *e, nir_tex_instr *tex)
{
   char traits[128];
   ir_nir_texture_traits(traits, sizeof(traits), e, tex);
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_MS) {
      ir_nir_emit_texture_ms(e, tex);
      return;
   }
   bool fetch = tex->op == nir_texop_txf;
   bool size = tex->op == nir_texop_txs;
   bool levels = tex->op == nir_texop_query_levels;
   bool gather = tex->op == nir_texop_tg4;
   bool query = tex->op == nir_texop_lod;
   bool biased = tex->op == nir_texop_txb;
   bool sample = nir_tex_instr_need_sampler(tex);
   unsigned dimension = tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
                        tex->sampler_dim == GLSL_SAMPLER_DIM_BUF ? 1 :
                        tex->sampler_dim == GLSL_SAMPLER_DIM_3D ? 3 : 2;
   bool cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   int texture = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   int sampler = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
   int coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   int lod = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   int comparator = nir_tex_instr_src_index(tex, nir_tex_src_comparator);
   int offset = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   int dx = nir_tex_instr_src_index(tex, nir_tex_src_ddx);
   int dy = nir_tex_instr_src_index(tex, nir_tex_src_ddy);
   int bias = nir_tex_instr_src_index(tex, nir_tex_src_bias);
   if (texture < 0 || (sample && sampler < 0) || tex->def.bit_size != 32 ||
       tex->is_sparse || tex->embedded_sampler ||
       (!fetch && !size && !levels && !gather && !query && !biased && tex->op != nir_texop_txl && tex->op != nir_texop_txd && tex->op != nir_texop_tex) ||
       (gather && (dimension != 2 || tex->is_gather_implicit_lod ||
                   nir_tex_instr_has_explicit_tg4_offsets(tex))) ||
       (tex->op == nir_texop_txd && (dx < 0 || dy < 0)) ||
       ((query || biased) && e->nir->info.stage != MESA_SHADER_FRAGMENT) ||
       (biased && bias < 0) ||
       (tex->sampler_dim != GLSL_SAMPLER_DIM_1D && tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_3D && tex->sampler_dim != GLSL_SAMPLER_DIM_BUF && !cube) ||
       (fetch && cube) || (sample && tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) ||
       (tex->op == nir_texop_tex && e->nir->info.stage == MESA_SHADER_FRAGMENT) ||
       ((!size && !levels) && coord < 0) || (tex->is_shadow && !query && comparator < 0)) {
      ir_nir_fail(e, "unsupported bindless texture operation %u", tex->op);
      return;
   }
   for (unsigned i = 0; i < tex->num_srcs; i++) {
      nir_tex_src *src = &tex->src[i];
      bool handle = src->src_type == nir_tex_src_texture_handle || src->src_type == nir_tex_src_sampler_handle;
      if ((!handle && src->src_type != nir_tex_src_coord && src->src_type != nir_tex_src_lod &&
           src->src_type != nir_tex_src_comparator && src->src_type != nir_tex_src_offset &&
           src->src_type != nir_tex_src_bias &&
           src->src_type != nir_tex_src_ddx && src->src_type != nir_tex_src_ddy) ||
          src->src.ssa->bit_size != (handle ? 64 : 32)) {
         ir_nir_fail(e, "unsupported bindless texture source %u", src->src_type);
         return;
      }
   }
   unsigned coordinates = (cube ? 3 : dimension) + (tex->is_array && !query);
   if (tex->def.num_components != (size ? dimension + tex->is_array : levels ? 1 : query ? 2 : gather ? 4 :
                                   tex->is_shadow && tex->is_new_style_shadow ? 1 : 4) ||
       ((!size && !levels) && (tex->coord_components != coordinates || coordinates > 4)) ||
       (tex->is_array && dimension == 3) ||
       (((fetch && tex->sampler_dim != GLSL_SAMPLER_DIM_BUF) || tex->op == nir_texop_txl) && lod < 0)) {
      ir_nir_fail(e, "invalid bindless texture shape");
      return;
   }
   char address[160];
   ir_nir_source(address, sizeof(address), tex->src[texture].src, 0, 'u');
   ir_nir_printf(e, "{ const ir_texture &texture = *(const ir_texture *)(%s);\n", address);
   if (sample) {
      ir_nir_source(address, sizeof(address), tex->src[sampler].src, 0, 'u');
      ir_nir_printf(e, "const ir_sampler &sampler = *(const ir_sampler *)(%s);\n", address);
   }
   e->resources.textures = UINT32_MAX;
   /* Null handling is below derivative shuffles: even null lanes must supply
    * their coordinates to quad neighbours with valid nonuniform descriptors.
    */
   if (levels) {
      ir_nir_printf(e, "s%u[0] = %stexture.last_level + 1u%s;\n", tex->def.index,
                    e->null_descriptors ? "texture.levels[0].address ? " : "",
                    e->null_descriptors ? " : 0u" : "");
   } else if (size) {
      char level[160] = "0";
      if (lod >= 0)
         ir_nir_source(level, sizeof(level), tex->src[lod].src, 0, 'i');
      ir_nir_printf(e, "int lod = %s;\n", level);
      for (unsigned c = 0; c < dimension; c++)
         ir_nir_printf(e, "s%u[%u] = lod >= 0 && (unsigned)lod <= texture.last_level ? texture.levels[lod].%s : 0u;\n",
                       tex->def.index, c, c == 0 ? "width" : c == 1 ? "height" : "depth");
      if (tex->is_array)
         ir_nir_printf(e, "s%u[%u] = texture.layers%s;\n", tex->def.index, dimension, cube ? " / 6" : "");
   } else {
      char position[4][160] = {"0", "0", "0", "0"};
      char offsets[3][160] = {"0", "0", "0"};
      char level[160] = "0", reference[160] = "0";
      for (unsigned c = 0; c < tex->coord_components; c++)
         ir_nir_source(position[c], sizeof(position[c]), tex->src[coord].src, c, fetch ? 'i' : 'f');
      if (offset >= 0)
         for (unsigned c = 0; c < dimension; c++)
            ir_nir_source(offsets[c], sizeof(offsets[c]), tex->src[offset].src, c, 'i');
      if (lod >= 0)
         ir_nir_source(level, sizeof(level), tex->src[lod].src, 0, fetch ? 'i' : 'f');
      if (comparator >= 0)
         ir_nir_source(reference, sizeof(reference), tex->src[comparator].src, 0, 'f');
      const char *layer = tex->is_array ? position[dimension] : dimension == 3 ? position[2] : "0";
      if (cube) {
         ir_nir_printf(e, "float3 direction = make_float3(%s, %s, %s); unsigned face = ir_cube_face(direction); "
                          "float2 uv = ir_cube_project(direction, face);\n", position[0], position[1], position[2]);
         if (tex->is_array && !query)
            ir_nir_printf(e, "face += 6 * (unsigned)fminf(fmaxf(floorf(%s + .5f), 0.f), (float)(texture.layers / 6 - 1));\n", position[3]);
         snprintf(position[0], sizeof(position[0]), "uv.x");
         snprintf(position[1], sizeof(position[1]), "uv.y");
         layer = "(float)face";
      }
      if (tex->op == nir_texop_txd || query || biased) {
         char gradient[6][160] = {"0", "0", "0", "0", "0", "0"};
         for (unsigned c = 0; c < (cube ? 3 : dimension); c++) {
            if (query || biased) {
               char value[160];
               ir_nir_source(value, sizeof(value), tex->src[coord].src, c, 'f');
               ir_nir_printf(e, "float coord%u = %s; unsigned base%u = (threadIdx.x & (IR_WAVE_SIZE - 1u)) & ~17u;\n"
                                "float origin%u = __shfl(coord%u, base%u, IR_WAVE_SIZE);\n"
                                "float gx%u = __shfl(coord%u, base%u | 1u, IR_WAVE_SIZE) - origin%u;\n"
                                "float gy%u = __shfl(coord%u, base%u | 16u, IR_WAVE_SIZE) - origin%u;\n",
                             c, value, c, c, c, c, c, c, c, c, c, c, c, c);
               snprintf(gradient[c], sizeof(gradient[c]), "gx%u", c);
               snprintf(gradient[c + 3], sizeof(gradient[c + 3]), "gy%u", c);
            } else {
               ir_nir_source(gradient[c], sizeof(gradient[c]), tex->src[dx].src, c, 'f');
               ir_nir_source(gradient[c + 3], sizeof(gradient[c + 3]), tex->src[dy].src, c, 'f');
            }
         }
         if (cube)
            ir_nir_printf(e, "float lod = ir_cube_lod<%s>(texture, sampler, direction, make_float3(%s,%s,%s), make_float3(%s,%s,%s), ir_cube_face(direction), %s);\n", traits,
                          gradient[0], gradient[1], gradient[2], gradient[3], gradient[4], gradient[5], query ? "true" : "false");
         else
            ir_nir_printf(e, "float lod = ir_texture_lod<%s>(texture, sampler, %s,%s,%s,%s,%s,%s,%s);\n", traits,
                          gradient[0], gradient[1], gradient[3], gradient[4], gradient[2], gradient[5], query ? "true" : "false");
         snprintf(level, sizeof(level), "lod");
      }
      if (query) {
         ir_nir_printf(e, "float2 result = %sir_texture_query_lod(texture, sampler, lod)%s;\n"
                          "s%u[0] = __float_as_uint(result.x); s%u[1] = __float_as_uint(result.y); }\n",
                       e->null_descriptors ? "texture.levels[0].address ? " : "",
                       e->null_descriptors ? " : make_float2(0.f, 0.f)" : "",
                       tex->def.index, tex->def.index);
         return;
      }
      char shader_bias[160] = "0";
      if (bias >= 0)
         ir_nir_source(shader_bias, sizeof(shader_bias), tex->src[bias].src, 0, 'f');
      const char *null_guard = e->null_descriptors ? "texture.levels[0].address ? " : "";
      const char *null_zero = e->null_descriptors ? " : make_float4(0.f, 0.f, 0.f, 0.f)" : "";
      if (fetch)
         ir_nir_printf(e, "float4 texel = %sir_texel_fetch_2d<%s>(texture, (%s)+(%s), (%s)+(%s), (%s)+(%s), %s)%s;\n",
                       null_guard, traits, position[0], offsets[0], dimension == 1 ? "0" : position[1], offsets[1], layer,
                       dimension == 3 ? offsets[2] : "0", level, null_zero);
      else if (gather)
         ir_nir_printf(e, "float4 texel = %sir_texture_gather_dynamic<%s>(texture, sampler, %s, %s, %s, %s, %s, %u, make_int2(%s,%s))%s;\n",
                       null_guard, traits, position[0], position[1], layer, tex->is_shadow ? "true" : "false",
                       reference, tex->component, offsets[0], offsets[1], null_zero);
      else if (bias >= 0)
         ir_nir_printf(e, "float4 texel = %sir_sample_2d<%s>(texture, sampler, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)%s;\n",
                       null_guard, traits, position[0], dimension == 1 ? "0.5f" : position[1], layer, level,
                       tex->is_shadow ? "true" : "false", tex->is_shadow && tex->is_new_style_shadow ? "true" : "false",
                       reference, offsets[0], offsets[1], offsets[2], shader_bias, null_zero);
      else if (tex->op == nir_texop_txd && dimension == 2 && !cube) {
         char gradient[4][160];
         ir_nir_source(gradient[0], sizeof(gradient[0]), tex->src[dx].src, 0, 'f');
         ir_nir_source(gradient[1], sizeof(gradient[1]), tex->src[dx].src, 1, 'f');
         ir_nir_source(gradient[2], sizeof(gradient[2]), tex->src[dy].src, 0, 'f');
         ir_nir_source(gradient[3], sizeof(gradient[3]), tex->src[dy].src, 1, 'f');
         if (e->nir->info.stage == MESA_SHADER_FRAGMENT) {
            ir_nir_printf(e, "unsigned lane = threadIdx.x & (IR_WAVE_SIZE - 1u); float sample_s = %s, sample_t = %s;\n"
                             "float sx = __shfl_xor(sample_s, 1, IR_WAVE_SIZE), sy = __shfl_xor(sample_s, 16, IR_WAVE_SIZE);\n"
                             "float tx = __shfl_xor(sample_t, 1, IR_WAVE_SIZE), ty = __shfl_xor(sample_t, 16, IR_WAVE_SIZE);\n"
                             "float tap_dx_s = (lane & 1) ? sample_s - sx : sx - sample_s;\n"
                             "float tap_dx_t = (lane & 1) ? sample_t - tx : tx - sample_t;\n"
                             "float tap_dy_s = (lane & 16) ? sample_s - sy : sy - sample_s;\n"
                             "float tap_dy_t = (lane & 16) ? sample_t - ty : ty - sample_t;\n",
                          position[0], position[1]);
         }
         else
            ir_nir_printf(e, "float tap_dx_s = %s, tap_dx_t = %s, tap_dy_s = %s, tap_dy_t = %s;\n",
                          gradient[0], gradient[1], gradient[2], gradient[3]);
         ir_nir_printf(e, "float4 texel = %sir_sample_2d_grad<%s>(texture, sampler, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s%s)%s;\n",
                       null_guard, traits, position[0], position[1], layer, gradient[0], gradient[1], gradient[2], gradient[3],
                       tex->is_shadow ? "true" : "false", tex->is_shadow && tex->is_new_style_shadow ? "true" : "false",
                       reference, offsets[0], offsets[1],
                       ", tap_dx_s, tap_dx_t, tap_dy_s, tap_dy_t", null_zero);
      } else
         ir_nir_printf(e, "float4 texel = %sir_sample_2d<%s>(texture, sampler, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)%s;\n",
                       null_guard, traits, position[0], dimension == 1 ? "0.5f" : position[1], layer, level,
                       tex->is_shadow ? "true" : "false", tex->is_shadow && tex->is_new_style_shadow ? "true" : "false",
                       reference, offsets[0], offsets[1], offsets[2], null_zero);
      for (unsigned c = 0; c < tex->def.num_components; c++)
         ir_nir_printf(e, "s%u[%u] = __float_as_uint(texel.%c);\n", tex->def.index, c, "xyzw"[c]);
   }
   ir_nir_printf(e, "}\n");
}

static void
ir_nir_emit_texture(struct ir_nir_emitter *e, nir_tex_instr *tex)
{
   if (nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) >= 0) {
      ir_nir_emit_bindless_texture(e, tex);
      return;
   }
   char texture_offset[160] = "0u", sampler_offset[160] = "0u";
   unsigned texture_upper = 0, sampler_upper = 0;
   bool texture_dynamic = false, sampler_dynamic = false;
   bool sampler = nir_tex_instr_need_sampler(tex);
   struct ir_generic_descriptors descriptors = {0};
   for (unsigned i = tex->num_srcs; i-- > 0;) {
      nir_tex_src *src = &tex->src[i];
      bool texture = src->src_type == nir_tex_src_texture_offset;
      if (!texture && src->src_type != nir_tex_src_sampler_offset)
         continue;
      /* gl_nir_lower_samplers may retain a sampler offset on textureSize;
       * ignore it just as the constant sampler_index is ignored for queries.
       */
      if (!texture && !sampler) {
         nir_tex_instr_remove_src(tex, i);
         continue;
      }
      if (src->src.ssa->bit_size != 32 || src->src.ssa->num_components != 1 ||
          (texture ? texture_dynamic : sampler_dynamic)) {
         ir_nir_fail(e, "invalid dynamic texture descriptor source");
         return;
      }
      /* Legal runtime-uniform GLSL indices may originate in shader inputs,
       * which Mesa conservatively marks divergent. Retain each invocation's
       * bounded index rather than requiring a static proof or broadcasting
       * another lane's descriptor. Quad operations use uniform participation.
       * Poly tessellation retains its pre-lowering pointer-keyed proofs. */
      if (e->nir->info.stage == MESA_SHADER_TESS_CTRL ||
          e->nir->info.stage == MESA_SHADER_TESS_EVAL) {
         struct hash_entry *proof = e->uniform_descriptors ?
            _mesa_hash_table_search(e->uniform_descriptors, tex) : NULL;
         struct ir_generic_descriptors *saved = proof ? proof->data : NULL;
         if (!saved || (texture ? saved->texture : saved->sampler) != src->src.ssa) {
            ir_nir_fail(e, "non-uniform texture descriptor indexing unsupported");
            return;
         }
      } else if (e->nir->info.stage != MESA_SHADER_VERTEX &&
                 e->nir->info.stage != MESA_SHADER_FRAGMENT &&
                 e->nir->info.stage != MESA_SHADER_GEOMETRY &&
                 nir_src_is_divergent(&src->src)) {
         ir_nir_fail(e, "non-uniform texture descriptor indexing unsupported");
         return;
      }
      unsigned upper = nir_unsigned_upper_bound(e->nir, e->descriptor_ranges,
                                                 nir_get_scalar(src->src.ssa, 0));
      unsigned base = texture ? tex->texture_index : tex->sampler_index;
      if (base >= IR_MAX_SAMPLERS || upper >= IR_MAX_SAMPLERS - base) {
         ir_nir_fail(e, "dynamic texture descriptor range exceeds %u slots", IR_MAX_SAMPLERS);
         return;
      }
      if (texture) descriptors.texture = src->src.ssa;
      else descriptors.sampler = src->src.ssa;
      ir_nir_source(texture ? texture_offset : sampler_offset, 160,
                    src->src, 0, 'u');
      if (texture) {
         texture_dynamic = true;
         texture_upper = upper;
      } else {
         sampler_dynamic = true;
         sampler_upper = upper;
      }
      nir_tex_instr_remove_src(tex, i);
   }
   if ((descriptors.texture || descriptors.sampler) && e->generic_output) {
      struct ir_generic_descriptors *saved = ralloc(e->nir, struct ir_generic_descriptors);
      if (!saved) { ir_nir_fail(e, "generic descriptor metadata allocation failed"); return; }
      *saved = descriptors;
      if (!_mesa_hash_table_insert(e->generic_descriptors, tex, saved)) {
         ir_nir_fail(e, "generic descriptor metadata insertion failed");
         return;
      }
   }
   if (tex->texture_index >= IR_MAX_SAMPLERS ||
       (sampler && tex->sampler_index >= IR_MAX_SAMPLERS)) {
      ir_nir_fail(e, "texture descriptor index exceeds backend limit");
      return;
   }
   e->texture_mask = BITFIELD_RANGE(tex->texture_index, texture_upper + 1);
   e->sampler_mask = sampler ? BITFIELD_RANGE(tex->sampler_index, sampler_upper + 1) : 0;
   ir_nir_printf(e, "{ unsigned texture_index = %uu + (%s); "
                    "unsigned sampler_index = %uu + (%s);\n",
                 tex->texture_index, texture_offset, tex->sampler_index, sampler_offset);
   /* Non-uniform implicit derivatives have undefined results, not invalid
    * bindings. Do not arm the descriptor-time divergent-gradient rejection. */
   ir_nir_emit_texture_static(e, tex);
   ir_nir_printf(e, "}\n");
}

static void
ir_nir_emit_instruction(struct ir_nir_emitter *e, nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
      ir_nir_emit_alu(e, nir_instr_as_alu(instr));
      break;
   case nir_instr_type_intrinsic:
      ir_nir_emit_intrinsic(e, nir_instr_as_intrinsic(instr));
      break;
   case nir_instr_type_tex:
      ir_nir_emit_texture(e, nir_instr_as_tex(instr));
      break;
   case nir_instr_type_load_const: {
      nir_load_const_instr *c = nir_instr_as_load_const(instr);
      for (unsigned i = 0; i < c->def.num_components; i++) {
         if (c->def.bit_size == 64)
            ir_nir_printf(e, "s%u[%u] = 0x%016" PRIx64 "ull;\n", c->def.index, i, c->value[i].u64);
         else
            ir_nir_printf(e, "s%u[%u] = 0x%08xu;\n", c->def.index, i, c->value[i].u32);
      }
      break;
   }
   case nir_instr_type_undef: {
      nir_def *d = nir_instr_def(instr);
      for (unsigned i = 0; i < d->num_components; i++)
         ir_nir_printf(e, "s%u[%u] = 0u;\n", d->index, i);
      break;
   }
   case nir_instr_type_phi:
      break;
   case nir_instr_type_jump: {
      nir_jump_instr *jump = nir_instr_as_jump(instr);
      if (jump->type != nir_jump_break && jump->type != nir_jump_continue &&
          jump->type != nir_jump_return && jump->type != nir_jump_halt)
         ir_nir_fail(e, "unsupported NIR jump type %u", jump->type);
      break;
   }
   default:
      ir_nir_fail(e, "unsupported NIR instruction type %u", instr->type);
      break;
   }
}

/* Phi sources are copied on their edge, so a merge block selects nothing:
 * LLVM sees ordinary SSA phis instead of a predecessor-id compare chain,
 * which kept every incoming value live into the merge (in the RT megakernel
 * this doubled the loop-carried registers). NIR has no critical edges: a
 * block with two successors never feeds a phi. INSTINCT_DEBUG=predphis
 * restores the predecessor-id form. */
/* Loop back edges of the RT megakernel go through one latch block per loop
 * that holds an empty non-convergent asm statement. Otherwise LLVM's
 * CodeGenPrepare deletes the phi-only latch that LoopSimplify formed, the
 * header gets one back edge per continue site, and StructurizeCFG turns the
 * nest into loops that share a header. UniformityInfo then misses the
 * temporal divergence at the inner exit and SIAnnotateControlFlow lowers a
 * divergent branch as uniform (llvm-project PR 238291): lanes leave the
 * deferred traversal with stale values (CTS pipeline_no_null_shaders_flag
 * ...stride_3.offset_7.use_libs.any_or_miss). The asm emits no instruction.
 * INSTINCT_DEBUG=nolooplatch jumps straight to the header. */
static bool
ir_nir_loop_latch(const struct ir_nir_emitter *e, nir_block *dest)
{
   if (!e->rt_megakernel || ir_debug(IR_DEBUG_NO_LOOP_LATCH) ||
       dest->cf_node.parent->type != nir_cf_node_loop)
      return false;
   return nir_loop_first_block(nir_cf_node_as_loop(dest->cf_node.parent)) == dest;
}

static void
ir_nir_emit_branch(struct ir_nir_emitter *e, nir_block *block,
                   nir_block *dest)
{
   if (ir_debug(IR_DEBUG_PRED_PHIS)) {
      ir_nir_printf(e, "pred = %u; goto b%u;\n", block->index, dest->index);
      return;
   }
   nir_foreach_phi(phi, dest) {
      nir_foreach_phi_src(src, phi) {
         if (src->pred != block)
            continue;
         for (unsigned c = 0; c < phi->def.num_components; c++)
            ir_nir_printf(e, "p%u[%u]=s%u[%u];\n", phi->def.index, c, src->src.ssa->index, c);
      }
   }
   /* Blocks are emitted in order, so a jump to an earlier-or-same block is a back edge. */
   bool latch = dest->index <= block->index && ir_nir_loop_latch(e, dest);
   ir_nir_printf(e, "goto b%u%s;\n", dest->index, latch ? "_latch" : "");
}

static bool ir_tess_primitive_base(nir_builder *b, nir_intrinsic_instr *intr,
                                   void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_primitive_id)
      return false;
   b->cursor = nir_after_instr(&intr->instr);
   nir_def *base = nir_channel(b, nir_load_base_workgroup_id(b, 32), 0);
   nir_def *id = nir_iadd(b, &intr->def, base);
   nir_def_rewrite_uses_after(&intr->def, id);
   return true;
}

static unsigned
ir_nir_io_size(const struct glsl_type *type, bool bindless)
{
   (void)bindless;
   return glsl_count_attribute_slots(type, false);
}

static struct ir_generic_shader *ir_generic_serialize(struct ir_nir_emitter *e);

/* Imported RGB external images have ordinary 2D views from the state tracker,
 * as in Mesa's nir_to_tgsi dimension mapping. Unresolved plane sources must
 * still go through Mesa's format-specific external/YUV lowering, not this
 * single-view normalization. Both shader paths consume the normalized NIR. */
static bool
ir_nir_lower_external_rgb(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_EXTERNAL ||
       tex->is_array || tex->is_shadow ||
       nir_tex_instr_src_index(tex, nir_tex_src_plane) >= 0)
      return false;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   return true;
}

/* Mesa lowers normalized packing to integer arithmetic. Scalarize only the
 * resulting pack operations and reductions, not every componentwise vector.
 * The scalar pass preserves NIR's exact/no-contract reduction semantics.
 */
static bool
ir_nir_scalarize_alu(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_op op = nir_instr_as_alu(instr)->op;
   const nir_op_info *info = &nir_op_infos[op];
   return op == nir_op_pack_half_2x16 || op == nir_op_pack_uvec2_to_uint ||
          op == nir_op_pack_uvec4_to_uint ||
          (info->output_size == 1 && info->input_sizes[0] > 1 &&
           (strncmp(info->name, "fdot", 4) == 0 ||
            strncmp(info->name, "ball_", 5) == 0 ||
            strncmp(info->name, "bany_", 5) == 0));
}

/* Keep binary16 conversion at the scalar device primitive boundary rather
 * than introducing 16-bit SSA storage into either backend. Everything else
 * in unpackHalf2x16 is ordinary Mesa vector/channel/shift construction.
 */
static bool
ir_nir_lower_unpack_half(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_unpack_half_2x16)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *packed = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *result = nir_vec2(b, nir_unpack_half_x_dxil(b, packed),
      nir_unpack_half_x_dxil(b, nir_ushr_imm(b, packed, 16)));
   nir_def_rewrite_uses(&alu->def, result);
   nir_instr_remove(&alu->instr);
   return true;
}

static void
ir_nir_lower_alu(nir_shader *nir)
{
   nir_shader_alu_pass(nir, ir_nir_lower_unpack_half,
                      nir_metadata_control_flow, NULL);
   nir_lower_flrp(nir, 32 | 64, true);
   bool progress;
   do {
      progress = nir_opt_algebraic(nir);
      progress |= nir_lower_alu_to_scalar(nir, ir_nir_scalarize_alu, NULL);
      progress |= nir_lower_pack(nir);
      progress |= nir_opt_copy_prop(nir);
      progress |= nir_opt_constant_folding(nir);
      progress |= nir_opt_dce(nir);
   } while (progress);
   /* iabs is a late algebraic lowering in Mesa. Run that phase only after
    * normal algebraic convergence so its canonical form cannot be rebuilt. */
   nir_opt_algebraic_late(nir);
   nir_opt_copy_prop(nir);
   nir_opt_dce(nir);
}

/* Speculate only immutable arithmetic/input dependencies to a quad-uniform
 * dominator. Memory reads, phis, loops and side effects are never hoisted.
 */
struct ir_derivative_hoist {
   nir_block *target;
   struct set *eligible;
   unsigned depth;
};

static bool ir_derivative_can_hoist(nir_instr *instr, struct ir_derivative_hoist *state);

static bool
ir_derivative_check_src(nir_src *src, void *data)
{
   struct ir_derivative_hoist *state = data;
   return ir_derivative_can_hoist(nir_def_instr(src->ssa), state);
}

static bool
ir_derivative_can_hoist(nir_instr *instr, struct ir_derivative_hoist *state)
{
   if (nir_block_dominates(instr->block, state->target))
      return true;
   if (_mesa_set_search(state->eligible, instr))
      return true;
   if (state->depth >= 128)
      return false;
   state->depth++;
   bool safe = instr->type == nir_instr_type_alu ||
               instr->type == nir_instr_type_load_const ||
               instr->type == nir_instr_type_undef;
   if (instr->type == nir_instr_type_intrinsic) {
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
      case nir_intrinsic_load_input:
      case nir_intrinsic_load_frag_coord:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_ubo_vec4:
      case nir_intrinsic_load_interpolated_input:
      case nir_intrinsic_load_barycentric_pixel:
      case nir_intrinsic_load_barycentric_centroid:
      case nir_intrinsic_load_barycentric_sample:
         safe = true;
         break;
      default:
         break;
      }
   }
   bool speculate = nir_instr_can_speculate(instr);
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
      /* UBOs are immutable for an invocation and this backend's loads are
       * bounds checked, including speculative offsets outside the buffer. */
      if ((in->intrinsic == nir_intrinsic_load_ubo ||
           in->intrinsic == nir_intrinsic_load_ubo_vec4) &&
          !(nir_intrinsic_access(in) & (ACCESS_VOLATILE | ACCESS_COHERENT)))
         speculate = nir_intrinsic_can_reorder(in);
   }
   bool valid = safe && speculate &&
                nir_foreach_src(instr, ir_derivative_check_src, state);
   state->depth--;
   if (valid && !_mesa_set_add(state->eligible, instr))
      return false;
   return valid;
}

static bool
ir_derivative_move_src(nir_src *src, void *data)
{
   struct ir_derivative_hoist *state = data;
   nir_instr *instr = nir_def_instr(src->ssa);
   if (!nir_block_dominates(instr->block, state->target)) {
      nir_foreach_src(instr, ir_derivative_move_src, state);
      nir_instr_move(nir_after_block_before_jump(state->target), instr);
   }
   return true;
}

/* Materialize implicit texture derivatives in NIR, where the same dominance
 * and immutable-source hoisting used for explicit derivatives can keep quad
 * peers participating before a halt. Leave sampling itself at its original
 * control-flow position. */
static bool
ir_nir_explicit_gradients(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (tex->op != nir_texop_tex ||
       (!*(bool *)data && !tex->instr.block->divergent))
      return false;
   b->cursor = nir_before_instr(&tex->instr);
   int coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   nir_def *v = tex->src[coord].src.ssa;
   struct ir_derivative_hoist state = {
      .target = nir_start_block(b->impl),
      .eligible = _mesa_pointer_set_create(NULL),
   };
   if (!state.eligible)
      return false;
   bool safe = ir_derivative_can_hoist(nir_def_instr(v), &state);
   _mesa_set_destroy(state.eligible, NULL);
   if (!safe)
      return false;
   if (tex->is_array)
      v = nir_trim_vector(b, v, v->num_components - 1);
   /* Cube footprints use per-row/per-column differences of the direction;
    * ordinary textures use the top-left coarse footprint. */
   nir_tex_instr_add_src(tex, nir_tex_src_ddx,
      tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE ? nir_ddx_fine(b, v) : nir_ddx_coarse(b, v));
   nir_tex_instr_add_src(tex, nir_tex_src_ddy,
      tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE ? nir_ddy_fine(b, v) : nir_ddy_coarse(b, v));
   tex->op = nir_texop_txd;
   return true;
}

static bool
ir_nir_hoist_derivatives(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_metadata_require(impl, nir_metadata_dominance);
   nir_divergence_analysis(nir);
   bool progress = false;
   bool halts = false;
   nir_foreach_block(block, impl) {
      nir_instr *last = nir_block_last_instr(block);
      halts |= last && last->type == nir_instr_type_jump &&
               nir_instr_as_jump(last)->type == nir_jump_halt;
   }
   progress |= nir_shader_tex_pass(nir, ir_nir_explicit_gradients,
                                    nir_metadata_control_flow, &halts);
   /* Mesa folds constant-coordinate derivatives to zero and zero-gradient
    * txd to txl, including samples in divergent bounded loops. */
   progress |= nir_opt_constant_folding(nir);
   nir_metadata_require(impl, nir_metadata_dominance);
   nir_divergence_analysis(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             (!block->divergent && !halts))
            continue;
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op != nir_intrinsic_ddx && op != nir_intrinsic_ddy &&
             op != nir_intrinsic_ddx_fine && op != nir_intrinsic_ddy_fine &&
             op != nir_intrinsic_ddx_coarse && op != nir_intrinsic_ddy_coarse)
            continue;
         nir_block *target = halts ? nir_start_block(impl) : block->imm_dom;
         while (target && target->divergent)
            target = target->imm_dom;
         if (!target || target == block)
            continue;
         /* Without halts, keep speculation in the same loop nest. With
          * halts, the entry-target dependency proof below permits only
          * invariant immutable values (never loop phis or mutable loads). */
         nir_cf_node *block_loop = block->cf_node.parent;
         while (block_loop && block_loop->type != nir_cf_node_loop)
            block_loop = block_loop->parent;
         nir_cf_node *target_loop = target->cf_node.parent;
         while (target_loop && target_loop->type != nir_cf_node_loop)
            target_loop = target_loop->parent;
         if (!halts && block_loop != target_loop)
            continue;
         struct ir_derivative_hoist state = {
            .target = target, .eligible = _mesa_pointer_set_create(NULL),
         };
         if (!state.eligible)
            continue;
         bool eligible = nir_foreach_src(instr, ir_derivative_check_src, &state);
         _mesa_set_destroy(state.eligible, NULL);
         if (!eligible)
            continue;
         nir_foreach_src(instr, ir_derivative_move_src, &state);
         nir_instr_move(nir_after_block_before_jump(target), instr);
         progress = true;
      }
   }
   return nir_progress(progress, impl, nir_metadata_control_flow);
}


struct ir_fs_quad_split {
   nir_shader *predicate;
   unsigned guards;
   const char *reason;
};

static void
ir_fs_region_cost(struct exec_list *list, unsigned *textures, unsigned *alus,
                  bool *loops)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            *textures += instr->type == nir_instr_type_tex;
            *alus += instr->type == nir_instr_type_alu;
         }
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         ir_fs_region_cost(&nif->then_list, textures, alus, loops);
         ir_fs_region_cost(&nif->else_list, textures, alus, loops);
      } else if (node->type == nir_cf_node_loop) {
         *loops = true;
      }
   }
}

/* Re-execution moves whole quads, not SSA values. Reject memory side effects
 * and invocation dependence everywhere, but derivatives in the original FS
 * remain legal. Global backing loads must carry an explicit immutable proof. */
static bool
ir_fs_quad_intrinsic(nir_intrinsic_instr *in)
{
   switch (in->intrinsic) {
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_global:
      return !(nir_intrinsic_access(in) & (ACCESS_VOLATILE | ACCESS_COHERENT)) &&
         (in->intrinsic == nir_intrinsic_load_global_constant ||
          (nir_intrinsic_access(in) & (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER)) ==
          (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER));
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ubo_vec4:
      return !(nir_intrinsic_access(in) & (ACCESS_VOLATILE | ACCESS_COHERENT));
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input:
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_frag_coord:
   case nir_intrinsic_load_front_face:
   case nir_intrinsic_load_point_coord:
   case nir_intrinsic_load_view_index:
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddy_fine:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddy_coarse:
      return true;
   case nir_intrinsic_store_output: {
      unsigned slot = nir_intrinsic_io_semantics(in).location;
      return nir_src_is_const(in->src[1]) &&
         (slot == FRAG_RESULT_COLOR || slot == FRAG_RESULT_DUAL_SRC_BLEND ||
          (slot >= FRAG_RESULT_DATA0 && slot < FRAG_RESULT_DATA0 + IR_MAX_RENDER_TARGETS));
   }
   default:
      return false;
   }
}

/* Evaluate every top-level guard on the ALL-CHEAP execution path. This is a
 * proven over-approximation: until the first expensive guard becomes true,
 * this execution is identical to the original; after that point the OR stays
 * true irrespective of later guards. In particular, a later phi may carry
 * state modified by an earlier search without invalidating the proof.
 * Never reconstruct cheap outputs: the caller runs the original FS for every
 * non-queued quad, and re-executes it in full for queued quads. */
static struct ir_fs_quad_split
ir_fs_quad_analyze(nir_shader *nir)
{
   struct ir_fs_quad_split split = {.reason = "no guarded expensive regions"};
   if (nir->info.stage != MESA_SHADER_FRAGMENT)
      return split;
   if (nir->scratch_size || nir->constant_data_size || nir->info.fs.uses_sample_shading) {
      split.reason = "scratch, constant table or sample-rate execution";
      return split;
   }
   split.predicate = nir_shader_clone(NULL, nir);
   if (!split.predicate) {
      split.reason = "predicate allocation failed";
      return split;
   }
   nir_function_impl *impl = nir_shader_get_entrypoint(split.predicate);
   nir_divergence_analysis(split.predicate);
   nir_foreach_block(block, impl) nir_foreach_instr(instr, block) {
      if (instr->type == nir_instr_type_intrinsic &&
          !ir_fs_quad_intrinsic(nir_instr_as_intrinsic(instr))) {
         split.reason = "side effect or unsupported invocation dependence";
         goto reject;
      }
      if (instr->type == nir_instr_type_jump &&
          nir_instr_as_jump(instr)->type != nir_jump_break &&
          nir_instr_as_jump(instr)->type != nir_jump_continue) {
         split.reason = "discard, early return, or invocation halt";
         goto reject;
      }
      if (instr->type != nir_instr_type_alu && instr->type != nir_instr_type_load_const &&
          instr->type != nir_instr_type_undef && instr->type != nir_instr_type_phi &&
          instr->type != nir_instr_type_jump && instr->type != nir_instr_type_tex &&
          instr->type != nir_instr_type_intrinsic) {
         split.reason = "unsupported instruction";
         goto reject;
      }
   }
   nir_builder b = nir_builder_create(impl);
   b.cursor = nir_before_block(nir_start_block(impl));
   nir_def *heavy = nir_imm_false(&b);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_block)
         continue;
      if (node->type != nir_cf_node_if) {
         split.reason = "unguarded top-level loop";
         goto reject;
      }
      nir_if *nif = nir_cf_node_as_if(node);
      unsigned tex[2] = {0}, alu[2] = {0};
      bool loops[2] = {false};
      ir_fs_region_cost(&nif->then_list, &tex[0], &alu[0], &loops[0]);
      ir_fs_region_cost(&nif->else_list, &tex[1], &alu[1], &loops[1]);
      bool expensive[2] = {loops[0] || tex[0] >= 4, loops[1] || tex[1] >= 4};
      unsigned cheap = expensive[0] ? 1 : 0;
      if (expensive[0] == expensive[1] || tex[cheap] || loops[cheap] || alu[cheap] > 32) {
         split.reason = "guard lacks one trivial branch";
         goto reject;
      }
      if (!nif->condition.ssa->divergent || ++split.guards > 8) {
         split.reason = "uniform expensive guard or too many guards";
         goto reject;
      }
      b.cursor = nir_before_cf_node(node);
      nir_def *guard = nif->condition.ssa;
      heavy = nir_ior(&b, heavy, expensive[0] ? guard : nir_inot(&b, guard));
      nir_src_rewrite(&nif->condition, nir_imm_bool(&b, !expensive[0]));
   }
   if (!split.guards)
      goto reject;
   nir_foreach_block(block, impl) nir_foreach_instr_safe(instr, block) {
      if (instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_output)
         nir_instr_remove(instr);
   }
   b.cursor = nir_after_cf_list(&impl->body);
   nir_store_output(&b, nir_b2i32(&b, heavy), nir_imm_int(&b, 0),
      .write_mask = 1, .src_type = nir_type_uint32,
      .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
   nir_progress(true, impl, nir_metadata_none);
   bool progress;
   do {
      progress = nir_opt_dead_cf(split.predicate);
      progress |= nir_opt_copy_prop(split.predicate);
      progress |= nir_opt_constant_folding(split.predicate);
      progress |= nir_opt_dce(split.predicate);
   } while (progress);
   nir_divergence_analysis(split.predicate);
   unsigned textures = 0;
   nir_foreach_block(block, impl) nir_foreach_instr(instr, block) {
      if (instr->type == nir_instr_type_tex)
         textures++;
      if (instr->type == nir_instr_type_jump) {
         split.reason = "all-cheap predicate retains loop or jump";
         goto reject;
      }
      if (instr->type == nir_instr_type_intrinsic && block->divergent) {
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op == nir_intrinsic_ddx || op == nir_intrinsic_ddy ||
             op == nir_intrinsic_ddx_fine || op == nir_intrinsic_ddy_fine ||
             op == nir_intrinsic_ddx_coarse || op == nir_intrinsic_ddy_coarse) {
            split.reason = "predicate derivative requires divergent quad";
            goto reject;
         }
      }
   }
   if (textures > 4) {
      split.reason = "all-cheap predicate has too many texture reads";
      goto reject;
   }
   nir_shader_gather_info(split.predicate, impl);
   split.reason = "qualified quad replay";
   return split;
reject:
   ralloc_free(split.predicate);
   split.predicate = NULL;
   return split;
}


/* Polygon tessellation lowering adds backend-specific intrinsics unsupported
 * by generic divergence analysis. Record only exact uniform descriptor sources
 * before that lowering; changed/new sources retain conservative rejection.
 */
static bool
ir_nir_capture_uniform_descriptors(struct ir_nir_emitter *e)
{
   e->uniform_descriptors = _mesa_pointer_hash_table_create(e->nir);
   if (!e->uniform_descriptors)
      return false;
   nir_divergence_analysis(e->nir);
   nir_foreach_function_impl(impl, e->nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            struct ir_generic_descriptors *proof = NULL;
            for (unsigned i = 0; i < tex->num_srcs; i++) {
               nir_tex_src *src = &tex->src[i];
               if ((src->src_type != nir_tex_src_texture_offset &&
                    src->src_type != nir_tex_src_sampler_offset) ||
                   nir_src_is_divergent(&src->src))
                  continue;
               if (!proof) {
                  proof = rzalloc(e->nir, struct ir_generic_descriptors);
                  if (!proof || !_mesa_hash_table_insert(e->uniform_descriptors, tex, proof))
                     return false;
               }
               if (src->src_type == nir_tex_src_texture_offset)
                  proof->texture = src->src.ssa;
               else
                  proof->sampler = src->src.ssa;
            }
         }
      }
   }
   return true;
}

static void
ir_nir_emit_compute_kernel(struct ir_nir_emitter *e, const char *kernel, const char *callee)
{
   unsigned threads = e->nir->info.workgroup_size[0] * e->nir->info.workgroup_size[1] *
                      e->nir->info.workgroup_size[2];
   /* The GL generic evaluator has no fixed workgroup size. Keep its wrapper
    * unconstrained; shader-specific Vulkan/GL kernels use exact bounds. */
   char bounds[128] = "";
   char occupancy[96] = "";
   unsigned waves = ir_target_waves_per_eu(e->target, e->rt_lean ? IR_KERNEL_RT_LEAN : IR_KERNEL_RT);
   if (waves && (e->rt_occupancy || e->rt_lean))
      snprintf(occupancy, sizeof(occupancy), "__attribute__((amdgpu_waves_per_eu(%u))) ", waves);
   if (threads)
      snprintf(bounds, sizeof(bounds), "__launch_bounds__(%u) %s", threads,
               occupancy);
   ir_nir_printf(e,
         "extern \"C\" __global__ %svoid kernel_%s(const unsigned char *arena, "
         "unsigned ubos, unsigned resources_offset) {\n"
         "const ir_shader_resources *resources = (const ir_shader_resources *)(arena + resources_offset);\n"
         "const unsigned char *const *constants = (const unsigned char *const *)(arena + ubos);\n"
         "if (!resources->indirect_grid.address) {\n"
         "%s(nullptr, nullptr, constants, resources, ir_draw_id{}, false, "
         "make_uint3(blockIdx.x, blockIdx.y, blockIdx.z), make_uint3(gridDim.x, gridDim.y, gridDim.z)); return; }\n"
         /* A logical workgroup stays within one physical HIP block. The final
          * barrier prevents shared-memory reuse until every invocation returns.
          * Counts and workgroup IDs never come from CPU argument readback.
          */
         "__shared__ uint3 counts;\n"
         "if (!threadIdx.x && !threadIdx.y && !threadIdx.z) counts = make_uint3("
         "ir_buffer_load(resources->indirect_grid, 0), ir_buffer_load(resources->indirect_grid, 4), "
         "ir_buffer_load(resources->indirect_grid, 8));\n"
         "__syncthreads();\n"
         "if (!counts.x || !counts.y || !counts.z) return;\n"
         "uint3 groups = counts;\n"
         "if (resources->indirect_x_divisor) {\n"
         "if ((unsigned long long)counts.x > 65535ull * resources->indirect_x_divisor || counts.y > 65535 || counts.z > 65535 || "
         "(unsigned long long)counts.x * counts.y * counts.z > (1ull << 30)) return;\n"
         "groups.x = 1 + (counts.x - 1) / resources->indirect_x_divisor;\n"
         "} else if (counts.x > 65535 || counts.y > 65535 || counts.z > 65535) return;\n"
         "unsigned long long total = (unsigned long long)groups.x * groups.y * groups.z;\n"
         "for (unsigned long long group = blockIdx.x; group < total; group += gridDim.x) {\n"
         "uint3 id = make_uint3(group %% groups.x, (group / groups.x) %% groups.y, group / ((unsigned long long)groups.x * groups.y));\n"
         "%s(nullptr, nullptr, constants, resources, ir_draw_id{}, false, id, groups);\n"
         "__syncthreads(); } }\n",
         bounds, kernel, callee, callee);
}

static bool
ir_nir_is_quad_op(nir_instr *instr)
{
   if (instr->type == nir_instr_type_tex) {
      nir_texop op = nir_instr_as_tex(instr)->op;
      return op == nir_texop_tex || op == nir_texop_txb || op == nir_texop_lod;
   }
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
      return op == nir_intrinsic_ddx || op == nir_intrinsic_ddy ||
             op == nir_intrinsic_ddx_fine || op == nir_intrinsic_ddy_fine ||
             op == nir_intrinsic_ddx_coarse || op == nir_intrinsic_ddy_coarse;
   }
   return false;
}

static bool
ir_nir_demote_terminate(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   if (in->intrinsic != nir_intrinsic_terminate &&
       in->intrinsic != nir_intrinsic_terminate_if)
      return false;
   /* Keep Mesa's demote+halt inside loops, including nested ifs and continue
    * constructs: a discarded lane must not spin in a data-dependent loop. */
   for (nir_cf_node *node = in->instr.block->cf_node.parent; node; node = node->parent)
      if (node->type == nir_cf_node_loop)
         return false;
   in->intrinsic = in->intrinsic == nir_intrinsic_terminate ?
      nir_intrinsic_demote : nir_intrinsic_demote_if;
   return true;
}

static void
ir_nir_preserve_discard_helpers(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT)
      return;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (!ir_nir_is_quad_op(instr))
               continue;
            /* Keep discarded quad partners running for subsequent derivatives.
             * Both emitters suppress their memory effects and kill outputs via
             * !demoted, just as for explicit demote-to-helper instructions. */
            nir_shader_intrinsics_pass(nir, ir_nir_demote_terminate,
                                       nir_metadata_all, NULL);
            return;
         }
      }
   }
}

/* Run before terminate/demote lowering: an elidable result must not hide a
 * killed invocation, a memory side effect, or a non-color output. Unknown
 * intrinsics are rejected unless NIR explicitly permits their elimination.
 */
static bool
ir_nir_depth_elidable(nir_shader *nir)
{
   const uint64_t colors = BITFIELD64_BIT(FRAG_RESULT_COLOR) |
      (BITFIELD64_MASK(FRAG_RESULT_DATA7 + 1) &
       ~BITFIELD64_MASK(FRAG_RESULT_DATA0)) |
      BITFIELD64_BIT(FRAG_RESULT_DUAL_SRC_BLEND);
   if (nir->info.stage != MESA_SHADER_FRAGMENT || nir->info.fs.uses_discard ||
       (nir->info.outputs_written & ~colors))
      return false;
   nir_foreach_function_impl(impl, nir) nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_call)
            return false;
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         /* Atomic-counter reads are marked eliminable by NIR, but remain
          * excluded along with every atomic operation by this proof. */
         if (strstr(nir_intrinsic_infos[in->intrinsic].name, "atomic"))
            return false;
         if (nir_intrinsic_has_access(in) &&
             (nir_intrinsic_access(in) & ACCESS_VOLATILE))
            return false;
         if (in->intrinsic == nir_intrinsic_store_output) {
            unsigned location = nir_intrinsic_io_semantics(in).location;
            if (location >= 64 || !(colors & BITFIELD64_BIT(location)))
               return false;
            continue;
         }
         if (in->intrinsic == nir_intrinsic_store_deref) {
            nir_deref_instr *deref = nir_src_as_deref(in->src[0]);
            nir_variable *var = nir_deref_instr_get_variable(deref);
            if (!nir_deref_mode_is(deref, nir_var_shader_out) || !var ||
                var->data.location >= 64 ||
                !(colors & BITFIELD64_BIT(var->data.location)))
               return false;
            continue;
         }
         if (!(nir_intrinsic_infos[in->intrinsic].flags &
               NIR_INTRINSIC_CAN_ELIMINATE))
            return false;
      }
   }
   return true;
}

/* Conservative proof for draw-level culling: gl_Position is affine in the
 * xyz of a single vertex input, i.e. a chain of float matrix products whose
 * coefficients never depend on any per-vertex value. Classes: 0 = invariant
 * (constants and uniform/buffer/push loads with invariant addresses),
 * 1 = linear in the input xyz, 2 = affine (linear + invariant). Anything else
 * (other inputs, vertex/instance ids, control flow, other ops) fails. */
enum { IR_AFF_INVARIANT = 0, IR_AFF_LINEAR = 1, IR_AFF_AFFINE = 2, IR_AFF_BAD = 3 };

static unsigned
ir_nir_affine_class(nir_scalar s, int *input, unsigned depth)
{
   if (depth > 64)
      return IR_AFF_BAD;
   s = nir_scalar_chase_movs(s);
   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_load_const)
      return IR_AFF_INVARIANT;
   if (instr->type == nir_instr_type_phi) {
      /* Selected by invariant branch conditions (checked by the caller). */
      nir_foreach_phi_src(src, nir_instr_as_phi(instr))
         if (ir_nir_affine_class(nir_get_scalar(src->src.ssa, s.comp), input, depth + 1) != IR_AFF_INVARIANT)
            return IR_AFF_BAD;
      return IR_AFF_INVARIANT;
   }
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
      switch (in->intrinsic) {
      case nir_intrinsic_load_input: {
         if (s.def->bit_size != 32 || !nir_src_is_const(in->src[0]) || nir_src_as_uint(in->src[0]))
            return IR_AFF_BAD;
         int location = nir_intrinsic_io_semantics(in).location;
         unsigned component = nir_intrinsic_component(in) + s.comp;
         if (*input >= 0 && *input != location)
            return IR_AFF_BAD;
         *input = location;
         /* xyz carry the position; w must be the format's implicit 1 and is
          * not accepted from the stream. */
         return component < 3 ? IR_AFF_LINEAR : IR_AFF_BAD;
      }
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_ubo_vec4:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_global:
      case nir_intrinsic_load_ssbo:
      case nir_intrinsic_load_uniform:
         if (nir_intrinsic_has_access(in) &&
             (nir_intrinsic_access(in) & (ACCESS_VOLATILE | ACCESS_COHERENT)))
            return IR_AFF_BAD;
         for (unsigned i = 0; i < nir_intrinsic_infos[in->intrinsic].num_srcs; i++)
            for (unsigned c = 0; c < nir_src_num_components(in->src[i]); c++)
               if (ir_nir_affine_class(nir_get_scalar(in->src[i].ssa, c), input, depth + 1) != IR_AFF_INVARIANT)
                  return IR_AFF_BAD;
         return IR_AFF_INVARIANT;
      default:
         return IR_AFF_BAD;
      }
   }
   if (instr->type != nir_instr_type_alu)
      return IR_AFF_BAD;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   unsigned n = nir_op_infos[alu->op].num_inputs;
   if (n > 4 || s.def->num_components > 4)
      return IR_AFF_BAD;
   unsigned c[4] = {0};
   for (unsigned i = 0; i < n; i++) {
      if (nir_op_infos[alu->op].input_sizes[i] > 1)
         return IR_AFF_BAD;
      c[i] = ir_nir_affine_class(nir_scalar_chase_alu_src(s, i), input, depth + 1);
      if (c[i] == IR_AFF_BAD)
         return IR_AFF_BAD;
   }
   bool all_invariant = true;
   for (unsigned i = 0; i < n; i++)
      all_invariant &= c[i] == IR_AFF_INVARIANT;
   /* Invariant subexpressions may use any pure ALU op (address math etc.). */
   if (all_invariant)
      return IR_AFF_INVARIANT;
   if (s.def->bit_size != 32)
      return IR_AFF_BAD;
   for (unsigned i = 0; i < n; i++)
      if (alu->src[i].src.ssa->bit_size != 32)
         return IR_AFF_BAD;
   switch (alu->op) {
   case nir_op_fmul:
      if (c[0] != IR_AFF_INVARIANT && c[1] != IR_AFF_INVARIANT)
         return IR_AFF_BAD;
      return MAX2(c[0], c[1]);
   case nir_op_fadd:
   case nir_op_fsub:
      return c[0] == c[1] ? c[0] : IR_AFF_AFFINE;
   case nir_op_ffma:
   case nir_op_ffma_weak: {
      if (c[0] != IR_AFF_INVARIANT && c[1] != IR_AFF_INVARIANT)
         return IR_AFF_BAD;
      unsigned product = MAX2(c[0], c[1]);
      return product == c[2] ? product : IR_AFF_AFFINE;
   }
   case nir_op_fneg:
   case nir_op_mov:
      return c[0];
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
      return c[s.comp];
   default:
      return IR_AFF_BAD;
   }
}

/* 32-bit float arithmetic whose rounding the cull intervals must enclose,
 * even when every operand is invariant (it may contract with its users). */
static bool
ir_nir_cull_arithmetic(nir_scalar s)
{
   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type != nir_instr_type_alu || s.def->bit_size != 32)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_fmul && alu->op != nir_op_fadd && alu->op != nir_op_fsub &&
       alu->op != nir_op_ffma && alu->op != nir_op_ffma_weak && alu->op != nir_op_fneg)
      return false;
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
      if (alu->src[i].src.ssa->bit_size != 32)
         return false;
   return true;
}

/* Bound the proof and its emitted interval code by unique SSA scalars:
 * shared subexpressions are evaluated once (see ir_nir_cull_interval). */
static bool
ir_nir_affine_budget(nir_scalar s, struct set *seen, unsigned *budget)
{
   s = nir_scalar_chase_movs(s);
   const void *key = (const char *)s.def + s.comp;
   bool found = false;
   _mesa_set_search_or_add(seen, key, &found);
   if (found) return true;
   if (!*budget) return false;
   --*budget;
   int input = -1;
   nir_instr *instr = nir_def_instr(s.def);
   if (ir_nir_affine_class(s, &input, 0) == IR_AFF_INVARIANT && !ir_nir_cull_arithmetic(s))
      return true;
   if (instr->type != nir_instr_type_alu) return true;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
      if (!ir_nir_affine_budget(nir_scalar_chase_alu_src(s, i), seen, budget)) return false;
   return true;
}

static uint32_t
ir_nir_position_affine(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_VERTEX || nir->info.writes_memory ||
       (nir->info.outputs_written & (VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1 |
                                      VARYING_BIT_CULL_DIST0 | VARYING_BIT_CULL_DIST1 |
                                      VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT)))
      return 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return 0;
   int input = -1;
   /* No loops, and every branch condition is invariant (e.g. descriptor
    * bounds checks), so phis of invariant values stay invariant. */
   nir_foreach_block(block, impl) {
      for (nir_cf_node *parent = block->cf_node.parent; parent; parent = parent->parent)
         if (parent->type == nir_cf_node_loop)
            return 0;
      nir_if *nif = nir_block_get_following_if(block);
      if (nif && ir_nir_affine_class(nir_get_scalar(nif->condition.ssa, 0), &input, 0) != IR_AFF_INVARIANT)
         return 0;
   }
   nir_intrinsic_instr *store = NULL;
   nir_foreach_block(block, impl) nir_foreach_instr(instr, block) {
      if (instr->type == nir_instr_type_call)
         return 0;
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
      if (in->intrinsic != nir_intrinsic_store_output ||
          nir_intrinsic_io_semantics(in).location != VARYING_SLOT_POS)
         continue;
      if (store || nir_intrinsic_component(in) ||
          nir_intrinsic_write_mask(in) != 0xf || in->src[0].ssa->num_components != 4 ||
          in->src[0].ssa->bit_size != 32 || !nir_src_is_const(in->src[1]) ||
          nir_src_as_uint(in->src[1]))
         return 0;
      /* Stored unconditionally, at function level. */
      if (block->cf_node.parent != &impl->cf_node)
         return 0;
      store = in;
   }
   if (!store)
      return 0;
   bool linear = false, fits = true;
   unsigned budget = 1024;
   struct set *seen = _mesa_pointer_set_create(NULL);
   for (unsigned c = 0; c < 4 && fits; c++) {
      unsigned k = ir_nir_affine_class(nir_get_scalar(store->src[0].ssa, c), &input, 0);
      fits = k != IR_AFF_BAD && seen &&
             ir_nir_affine_budget(nir_get_scalar(store->src[0].ssa, c), seen, &budget);
      linear |= k != IR_AFF_INVARIANT;
   }
   _mesa_set_destroy(seen, NULL);
   if (!fits)
      return 0;
   return linear && input >= 0 ? (uint32_t)input + 1 : 0;
}

/* Emit the accepted SSA expression with outward intervals. Invariant leaves
 * use the actual shader's SSA words; per-vertex xyz use the full fetched box.
 * This follows the post-lowering operations, not fitted corner coefficients. */
static unsigned ir_nir_cull_interval_id(struct ir_nir_emitter *e, nir_scalar s, unsigned *serial,
                                        struct hash_table *done, unsigned kind);

static unsigned
ir_nir_cull_interval(struct ir_nir_emitter *e, nir_scalar s, unsigned *serial, struct hash_table *done)
{
   s = nir_scalar_chase_movs(s);
   const void *key = (const char *)s.def + s.comp;
   struct hash_entry *memo = _mesa_hash_table_search(done, key);
   if (memo)
      return (unsigned)(uintptr_t)memo->data;
   int input = -1;
   unsigned kind = ir_nir_affine_class(s, &input, 0);
   unsigned id = ir_nir_cull_interval_id(e, s, serial, done, kind);
   _mesa_hash_table_insert(done, key, (void *)(uintptr_t)id);
   return id;
}

static unsigned
ir_nir_cull_interval_id(struct ir_nir_emitter *e, nir_scalar s, unsigned *serial, struct hash_table *done,
                        unsigned kind)
{
   unsigned id;
   nir_instr *instr = nir_def_instr(s.def);
   if (kind == IR_AFF_INVARIANT && !ir_nir_cull_arithmetic(s)) {
      id = (*serial)++;
      ir_nir_printf(e, "ir_cull_interval ci%u = ir_cull_point(__uint_as_float(s%u[%u]));\n", id, s.def->index, s.comp);
      return id;
   }
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
      unsigned component = nir_intrinsic_component(in) + s.comp;
      id = (*serial)++;
      ir_nir_printf(e, "ir_cull_interval ci%u = ir_cull_box(((const float*)cull_lo)[%u], ((const float*)cull_hi)[%u]);\n", id, component, component);
      return id;
   }
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   unsigned n = nir_op_infos[alu->op].num_inputs, args[4];
   /* An invariant non-arithmetic operand is the exact float the shader
    * loaded; products with it need two endpoint products. */
   char point[4][48] = {{0}};
   for (unsigned i = 0; i < n; i++) {
      nir_scalar src = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, i));
      args[i] = ir_nir_cull_interval(e, src, serial, done);
      int leaf_input = -1;
      if (src.def->bit_size == 32 && !ir_nir_cull_arithmetic(src) &&
          ir_nir_affine_class(src, &leaf_input, 0) == IR_AFF_INVARIANT)
         snprintf(point[i], sizeof(point[i]), "__uint_as_float(s%u[%u])", src.def->index, src.comp);
   }
   id = (*serial)++;
   switch (alu->op) {
   case nir_op_fmul:
      if (point[0][0])
         ir_nir_printf(e, "ir_cull_interval ci%u = ir_cull_pmul(%s, ci%u);\n", id, point[0], args[1]);
      else if (point[1][0])
         ir_nir_printf(e, "ir_cull_interval ci%u = ir_cull_pmul(%s, ci%u);\n", id, point[1], args[0]);
      else
         ir_nir_printf(e, "ir_cull_interval ci%u = ir_cull_mul(ci%u, ci%u);\n", id, args[0], args[1]);
      break;
   case nir_op_fadd:
   case nir_op_fsub:
      ir_nir_printf(e, "ir_cull_interval ci%u = ir_cull_add(ci%u, %sci%u%s);\n", id, args[0], alu->op == nir_op_fsub ? "ir_cull_neg(" : "", args[1], alu->op == nir_op_fsub ? ")" : "");
      break;
   case nir_op_ffma:
   case nir_op_ffma_weak:
      if (point[0][0])
         ir_nir_printf(e, "ir_cull_interval ci%u = ir_cull_add(ir_cull_pmul(%s, ci%u), ci%u);\n", id, point[0], args[1], args[2]);
      else if (point[1][0])
         ir_nir_printf(e, "ir_cull_interval ci%u = ir_cull_add(ir_cull_pmul(%s, ci%u), ci%u);\n", id, point[1], args[0], args[2]);
      else
         ir_nir_printf(e, "ir_cull_interval ci%u = ir_cull_add(ir_cull_mul(ci%u, ci%u), ci%u);\n", id, args[0], args[1], args[2]);
      break;
   case nir_op_fneg:
      ir_nir_printf(e, "ir_cull_interval ci%u = ir_cull_neg(ci%u);\n", id, args[0]);
      break;
   default:
      ir_nir_printf(e, "ir_cull_interval ci%u = ci%u;\n", id, args[alu->op == nir_op_vec2 || alu->op == nir_op_vec3 || alu->op == nir_op_vec4 ? s.comp : 0]);
      break;
   }
   return id;
}

/* Whitelist lane-local operations: helper values may be evaluated with a
 * different active mask in the visibility replay. Unknown intrinsics fail shut. */
static bool
ir_nir_vb_safe(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT)
      return false;
   nir_foreach_function_impl(impl, nir) nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_call)
            return false;
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         if (nir_intrinsic_has_access(in) &&
             (nir_intrinsic_access(in) & ACCESS_VOLATILE))
            return false;
         switch (in->intrinsic) {
         case nir_intrinsic_load_input:
         case nir_intrinsic_load_interpolated_input:
         case nir_intrinsic_load_barycentric_pixel:
         case nir_intrinsic_load_barycentric_centroid:
         case nir_intrinsic_load_barycentric_sample:
         case nir_intrinsic_load_frag_coord:
         case nir_intrinsic_ddx:
         case nir_intrinsic_ddx_fine:
         case nir_intrinsic_ddx_coarse:
         case nir_intrinsic_ddy:
         case nir_intrinsic_ddy_fine:
         case nir_intrinsic_ddy_coarse:
         case nir_intrinsic_load_front_face:
         case nir_intrinsic_load_point_coord:
         case nir_intrinsic_load_view_index:
         case nir_intrinsic_load_primitive_id:
         case nir_intrinsic_load_sample_id:
         case nir_intrinsic_load_sample_pos:
         case nir_intrinsic_load_ubo:
         case nir_intrinsic_load_ubo_vec4:
         case nir_intrinsic_load_ssbo:
         case nir_intrinsic_load_global:
         case nir_intrinsic_load_global_constant:
         case nir_intrinsic_load_uniform:
         case nir_intrinsic_load_push_constant:
         case nir_intrinsic_load_deref:
         case nir_intrinsic_load_output:
         case nir_intrinsic_demote:
         case nir_intrinsic_demote_if:
         case nir_intrinsic_terminate:
         case nir_intrinsic_terminate_if:
         case nir_intrinsic_store_output:
            break;
         case nir_intrinsic_store_deref:
            if (!nir_deref_mode_is_one_of(nir_src_as_deref(in->src[0]),
                                         nir_var_shader_out | nir_var_function_temp | nir_var_shader_temp))
               return false;
            break;
         default:
            return false;
         }
      }
   }
   return true;
}

char *
ir_nir_emit(const struct nir_shader *shader, const char *name,
            struct ir_nir_resources *resources,
            const struct ir_nir_emit_options *options_in, char **error)
{
   const struct ir_nir_emit_options no_options = {0};
   const struct ir_nir_emit_options *emit_options = options_in ? options_in : &no_options;
   struct ir_generic_shader **generic = emit_options->generic;
   if (resources)
      *resources = (struct ir_nir_resources){0};
   if (error)
      *error = NULL;
   struct ir_nir_emitter e = { .generic_output = generic,
                              .null_descriptors = emit_options->null_descriptors,
                              .rt_megakernel = emit_options->rt_megakernel,
                              .rt_occupancy = emit_options->rt_occupancy,
                              .rt_lean = emit_options->rt_lean,
                              .draw_cull = emit_options->draw_cull,
                              .target = emit_options->target ? emit_options->target : ir_target_conservative() };
   if (generic)
      *generic = NULL;
   nir_shader_compiler_options options = shader && shader->options ? *shader->options : (nir_shader_compiler_options){0};
   if (!shader || !name || (!isalpha((unsigned char)*name) && *name != '_')) {
      ir_nir_fail(&e, "invalid shader or function name");
      goto done;
   }
   for (const char *p = name; *p; p++)
      if (!isalnum((unsigned char)*p) && *p != '_') {
         ir_nir_fail(&e, "invalid function name");
         goto done;
      }
   if (shader->info.stage != MESA_SHADER_VERTEX &&
       shader->info.stage != MESA_SHADER_FRAGMENT &&
       shader->info.stage != MESA_SHADER_COMPUTE &&
       shader->info.stage != MESA_SHADER_GEOMETRY &&
       shader->info.stage != MESA_SHADER_TESS_CTRL &&
       shader->info.stage != MESA_SHADER_TESS_EVAL) {
      ir_nir_fail(&e, "unsupported shader stage");
      goto done;
   }
   e.nir = nir_shader_clone(NULL, shader);
   if (!e.nir) {
      ir_nir_fail(&e, "NIR clone failed");
      goto done;
   }
   /* Only globals introduced by Mesa poly lowering may enter the evaluator. */
   nir_foreach_function_impl(function, e.nir) nir_foreach_block(block, function) nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_intrinsic) continue;
      nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
      if (op == nir_intrinsic_barrier && e.nir->info.stage == MESA_SHADER_COMPUTE && !e.rt_megakernel &&
          !ir_debug(IR_DEBUG_NO_COHERENT_SYNC) &&
          nir_intrinsic_memory_scope(nir_instr_as_intrinsic(instr)) > SCOPE_WORKGROUP)
         e.device_coherent = true;
      if (op == nir_intrinsic_load_global || op == nir_intrinsic_load_global_constant ||
          op == nir_intrinsic_store_global || op == nir_intrinsic_global_atomic ||
          op == nir_intrinsic_global_atomic_swap || op == nir_intrinsic_load_tess_param_buffer_poly ||
          op == nir_intrinsic_load_vertex_param_buffer_poly || op == nir_intrinsic_load_vs_outputs_poly)
         e.generic_external_global = true;
   }
   options.lower_int64_options |= nir_lower_divmod64 | nir_lower_imul_high64 |
      nir_lower_iabs64 | nir_lower_isign64 | nir_lower_extract64 |
      nir_lower_ufind_msb64 | nir_lower_bit_count64 | nir_lower_find_lsb64 |
      nir_lower_bitfield_reverse64 | nir_lower_bitfield_extract64;
   options.lower_interpolate_at = true;
   options.lower_iabs = options.lower_isign = true;
   options.lower_bitfield_extract = options.lower_bitfield_insert = true;
   options.lower_insert_byte = options.lower_insert_word = true;
   options.lower_flrp32 = options.lower_flrp64 = true;
   options.lower_fmod = options.lower_ffract = true;
   options.lower_scmp = true;
   /* Mesa lowers packed dot4 to ALU when the selected device lacks it. */
   options.has_sdot_4x8 = options.has_udot_4x8 = (e.target->features & IR_TARGET_DOT4) != 0;
   options.has_sdot_4x8_sat = options.has_udot_4x8_sat = options.has_sdot_4x8;
   options.lower_iadd_sat = options.lower_uadd_sat = true;
   options.lower_pack_unorm_2x16 = options.lower_pack_unorm_4x8 = true;
   options.lower_pack_snorm_2x16 = options.lower_pack_snorm_4x8 = true;
   options.lower_unpack_unorm_2x16 = options.lower_unpack_unorm_4x8 = true;
   options.lower_unpack_snorm_2x16 = options.lower_unpack_snorm_4x8 = true;
   options.lower_pack_half_2x16 = true;
   /* Neither emitter retains weak FMA; Mesa materializes its selected form. */
   options.float_mul_add32 &= ~nir_float_muladd_support_keep_weak_ffma;
   options.float_mul_add64 &= ~nir_float_muladd_support_keep_weak_ffma;
   options.skip_lower_packing_ops = 0;
   e.nir->options = &options;
   nir_inline_functions(e.nir);
   if (e.nir->info.stage == MESA_SHADER_FRAGMENT) {
      bool progress;
      do {
         progress = nir_opt_copy_prop(e.nir);
         progress |= nir_opt_constant_folding(e.nir);
         progress |= nir_opt_dead_cf(e.nir);
         progress |= nir_opt_dce(e.nir);
      } while (progress);
      e.resources.depth_elidable = ir_nir_depth_elidable(e.nir);
      e.resources.vb_safe = ir_nir_vb_safe(e.nir);
   }
   ir_nir_preserve_discard_helpers(e.nir);
   nir_lower_terminate_to_demote(e.nir);
   /* Common passes and backend CFG emission consume lowered continue edges. */
   nir_lower_continue_constructs(e.nir);
   nir_lower_global_vars_to_local(e.nir);
   nir_lower_var_copies(e.nir);
   nir_lower_vars_to_ssa(e.nir);
   /* Indirect locals written only with constants become one read-only table
    * per shader. Per-invocation copies would be filled on every call and are
    * hoisted into registers, which caps occupancy of the inlining kernel. */
   nir_opt_large_constants(e.nir, glsl_get_word_size_align_bytes, 0);
   /* Keep indirect locals in bounded per-invocation storage, not if trees. */
   nir_lower_vars_to_scratch(e.nir, 0, glsl_get_word_size_align_bytes,
                             glsl_get_word_size_align_bytes);
   if (e.nir->scratch_size > 65536) {
      ir_nir_fail(&e, "local scratch exceeds the 65536-byte backend limit");
      goto done;
   }
   nir_opt_dce(e.nir);
   /* Preserve raw post-VS values for transform feedback; raster setup clamps. */
   if (e.nir->info.stage == MESA_SHADER_GEOMETRY) {
      if (e.nir->info.outputs_written & VARYING_BIT_VIEWPORT_MASK) {
         ir_nir_fail(&e, "geometry viewport mask output is unsupported");
         goto done;
      }
      if ((e.nir->info.gs.input_primitive != MESA_PRIM_POINTS &&
           e.nir->info.gs.input_primitive != MESA_PRIM_LINES &&
           e.nir->info.gs.input_primitive != MESA_PRIM_TRIANGLES &&
           e.nir->info.gs.input_primitive != MESA_PRIM_LINES_ADJACENCY &&
           e.nir->info.gs.input_primitive != MESA_PRIM_TRIANGLES_ADJACENCY) ||
          (!e.nir->info.gs.invocations || e.nir->info.gs.invocations > IR_GS_MAX_INVOCATIONS) ||
          (e.nir->info.gs.active_stream_mask & ~15u) ||
          ((e.nir->info.gs.active_stream_mask & ~1u) && e.nir->info.gs.output_primitive != MESA_PRIM_POINTS) ||
          e.nir->info.gs.vertices_out > IR_GS_MAX_VERTICES ||
          (e.nir->info.gs.output_primitive != MESA_PRIM_POINTS &&
           e.nir->info.gs.output_primitive != MESA_PRIM_LINE_STRIP &&
           e.nir->info.gs.output_primitive != MESA_PRIM_TRIANGLE_STRIP)) {
         ir_nir_fail(&e, "unsupported geometry topology, stream or invocation count");
         goto done;
      }
      nir_lower_gs_intrinsics(e.nir,
         nir_lower_gs_intrinsics_count_vertices_per_primitive);
      nir_lower_vars_to_ssa(e.nir);
   }
   nir_lower_system_values(e.nir);
   if (e.nir->info.stage == MESA_SHADER_COMPUTE) {
      const nir_lower_compute_system_values_options options = {
         .has_base_workgroup_id = true, .global_id_is_32bit = true,
      };
      nir_lower_compute_system_values(e.nir, &options);
      nir_lower_vars_to_explicit_types(e.nir, nir_var_mem_shared,
                                      glsl_get_natural_size_align_bytes);
      nir_lower_explicit_io(e.nir, nir_var_mem_shared, nir_address_format_32bit_offset);
      if (e.nir->info.zero_initialize_shared_memory) {
         e.nir->info.shared_size = align(e.nir->info.shared_size, 16);
         nir_zero_initialize_shared_memory(e.nir, e.nir->info.shared_size, 16);
         nir_lower_vars_to_ssa(e.nir);
         nir_opt_dce(e.nir);
      }
      e.resources.shared_size = e.nir->info.shared_size;
   }
   nir_lower_io(e.nir,
                nir_var_shader_in | nir_var_shader_out | nir_var_uniform,
                ir_nir_io_size, nir_lower_io_lower_64bit_to_32_new);
   /* Offset lowering clones texture instructions. Do it before recording
    * pointer-keyed tessellation descriptor proofs for those instructions. */
   const nir_lower_tex_options tex_options = {
      .lower_tg4_offsets = true,
      .lower_invalid_implicit_lod = true,
      .lower_txp = (1 << GLSL_SAMPLER_DIM_1D) | (1 << GLSL_SAMPLER_DIM_2D) |
                   (1 << GLSL_SAMPLER_DIM_3D) |
                   (1 << GLSL_SAMPLER_DIM_RECT),
   };
   nir_shader_tex_pass(e.nir, ir_nir_lower_external_rgb,
                       nir_metadata_control_flow, NULL);
   nir_lower_tex(e.nir, &tex_options);
   if ((e.nir->info.stage == MESA_SHADER_TESS_CTRL ||
        e.nir->info.stage == MESA_SHADER_TESS_EVAL) &&
       !ir_nir_capture_uniform_descriptors(&e)) {
      ir_nir_fail(&e, "tessellation descriptor proof allocation failed");
      goto done;
   }
   if (e.nir->info.stage == MESA_SHADER_TESS_CTRL ||
       e.nir->info.stage == MESA_SHADER_TESS_EVAL)
      nir_shader_intrinsics_pass(e.nir, ir_tess_primitive_base,
                                 nir_metadata_control_flow, NULL);
   if (e.nir->info.stage == MESA_SHADER_TESS_CTRL) {
      /* A single wave owns each patch. Keep the output-memory barrier: the
       * scheduler runs TCS lanes together, not serially per invocation. */
      poly_nir_lower_tcs(e.nir, false);
   } else if (e.nir->info.stage == MESA_SHADER_TESS_EVAL) {
      /* Mesa's hardware-VS path retains raw domain IDs instead of resolving
       * an index per invocation. Our compute launcher supplies those same IDs.
       */
      poly_nir_lower_tes(e.nir, true);
      e.nir->info.stage = MESA_SHADER_TESS_EVAL;
   }
   nir_lower_uniforms_to_ubo(e.nir, false, false);
   /* Named blocks retain explicit std140 offsets/strides, unlike default
    * uniforms. Lower those derefs through Mesa rather than treating them as
    * location-based generic IO.
    */
   nir_lower_explicit_io(e.nir, nir_var_mem_ubo,
                         nir_address_format_32bit_index_offset);
   nir_lower_int64(e.nir);
   ir_nir_lower_alu(e.nir);
   /* Poly's inlined address helpers contain constant slot-selection CFG and
    * repeated parameter loads. Let Mesa simplify that same post-poly NIR for
    * both emitters, rather than spending the bounded evaluator on dead paths.
    */
   if (e.nir->info.stage == MESA_SHADER_TESS_CTRL ||
       e.nir->info.stage == MESA_SHADER_TESS_EVAL) {
      bool progress;
      do {
         progress = nir_opt_copy_prop(e.nir);
         progress |= nir_opt_constant_folding(e.nir);
         progress |= nir_opt_algebraic(e.nir);
         progress |= nir_opt_cse(e.nir);
         progress |= nir_opt_dead_cf(e.nir);
         progress |= nir_opt_dce(e.nir);
      } while (progress);
   }
   nir_opt_dce(e.nir);
   nir_function_impl *impl = nir_shader_get_entrypoint(e.nir);
   if (!impl) {
      ir_nir_fail(&e, "shader has no entrypoint");
      goto done;
   }
   if (e.nir->info.stage == MESA_SHADER_FRAGMENT)
      ir_nir_hoist_derivatives(e.nir);
   /* Subgroup-uniform control flow is also quad-uniform. Mesa tracks loop
    * break/continue and merge divergence, so uniform branches and uniform
    * trip counts may use the existing shuffle derivatives safely. Immutable
    * derivatives are hoisted where possible; remaining non-uniform derivatives
    * have undefined results and do not invalidate the shader.
    */
   if (e.nir->info.stage != MESA_SHADER_TESS_CTRL &&
       e.nir->info.stage != MESA_SHADER_TESS_EVAL)
      nir_divergence_analysis(e.nir);
   bool derivatives = false;
   /* Loop-local termination still halts to avoid spinning helper invocations.
    * Quads after such a divergent halt may have undefined derivatives; emit
    * the normal shuffle rather than rejecting a valid shader or its bindings. */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_tex) {
            nir_texop op = nir_instr_as_tex(instr)->op;
            derivatives |= op == nir_texop_lod || op == nir_texop_txb;
         }
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            e.resources.needs_quads |= op == nir_intrinsic_is_helper_invocation ||
                                       op == nir_intrinsic_load_helper_invocation;
            bool derivative = op == nir_intrinsic_ddx || op == nir_intrinsic_ddy ||
                              op == nir_intrinsic_ddx_fine || op == nir_intrinsic_ddy_fine ||
                              op == nir_intrinsic_ddx_coarse || op == nir_intrinsic_ddy_coarse;
            derivatives |= derivative;
         }
      }
   }
   e.derivatives = derivatives;
   e.resources.needs_quads |= derivatives ||
      (e.nir->info.stage == MESA_SHADER_FRAGMENT && e.nir->info.fs.needs_full_quad_helper_invocations);
   /* Immutable derivatives were hoisted to participating quads above.
    * A derivative remaining in non-uniform control flow has undefined
    * results, not an invalid shader: retain its native lane shuffle. */
   e.descriptor_ranges = _mesa_pointer_hash_table_create(e.nir);
   if (!e.descriptor_ranges) {
      ir_nir_fail(&e, "texture descriptor range allocation failed");
      goto done;
   }
   if (e.generic_output) {
      e.generic_descriptors = _mesa_pointer_hash_table_create(e.nir);
      if (!e.generic_descriptors) { ir_nir_fail(&e, "generic descriptor table allocation failed"); goto done; }
   }
   struct ir_fs_quad_split quad_split = ir_fs_quad_analyze(e.nir);
   if (e.nir->info.stage == MESA_SHADER_FRAGMENT &&
       ir_debug(IR_DEBUG_COMPILE))
      mesa_logi("FS split %s: %s (%u guards)\n",
              name, quad_split.reason, quad_split.guards);
   if (quad_split.predicate) {
      char *predicate_name = ralloc_asprintf(quad_split.predicate, "%s_predicate", name);
      char *diagnostic = NULL;
      struct ir_nir_emit_options predicate_options = *emit_options;
      predicate_options.target = e.target;
      predicate_options.generic = NULL;
      char *predicate = ir_nir_emit(quad_split.predicate, predicate_name, NULL,
                                    &predicate_options, &diagnostic);
      if (predicate) {
         ir_nir_printf(&e, "%s\n", predicate);
         e.resources.fs_quad_split = true;
         e.resources.needs_quads = true;
      }
      free(predicate);
      free(diagnostic);
      ralloc_free(quad_split.predicate);
   }
   if (e.nir->info.stage == MESA_SHADER_VERTEX)
      e.resources.position_affine_input = ir_nir_position_affine(e.nir);
   nir_index_ssa_defs(impl);
   nir_index_blocks(impl);
   if (e.nir->constant_data_size) {
      const unsigned char *data = e.nir->constant_data;
      ir_nir_printf(&e, "__device__ const unsigned char %s_constants[%u] __attribute__((aligned(16))) = {",
                    name, e.nir->constant_data_size);
      for (unsigned i = 0; i < e.nir->constant_data_size; i++)
         ir_nir_printf(&e, "%s%u", i ? "," : "", data[i]);
      ir_nir_printf(&e, "};\n");
      e.constants_name = name;
   }
   e.function_name = name;
   ir_nir_plan_regions(&e, impl);
   size_t main_begin = e.len;
   ir_nir_printf(
       &e,
       "__device__ %sbool %s(const float4 *inputs, float4 *outputs, "
       "const unsigned char *const *ubos, "
       "const struct ir_shader_resources *resources, "
       "struct ir_draw_id draw_id, bool helper%s) {\nunsigned pred=~0u;\n"
       "bool demoted = false;\n",
       /* A call boundary forces the 64-slot output array through scratch
        * (3 KB/lane); it is only kept for targets that request it.
        */
       ((e.target->quirks & IR_TARGET_QUIRK_NOINLINE_VERTEX) &&
        (e.nir->info.stage == MESA_SHADER_VERTEX ||
         e.nir->info.stage == MESA_SHADER_TESS_EVAL))
           ? "__attribute__((noinline)) " : "",
       name,
       e.nir->info.stage == MESA_SHADER_COMPUTE
           ? ", uint3 group_id, uint3 group_count"
       : e.nir->info.stage == MESA_SHADER_GEOMETRY
           ? ", float4 *emitted, unsigned *indices, unsigned *streams, unsigned primitive_id, unsigned invocation_id, "
             "bool flatshade_first, const unsigned *input_indices"
       : e.nir->info.stage == MESA_SHADER_TESS_CTRL
           ? ", const poly_tess_params *tess_params, const poly_vertex_params "
             "*vertex_params, unsigned patch_id, unsigned tess_patch_base"
       : e.nir->info.stage == MESA_SHADER_TESS_EVAL
           ? ", const poly_tess_params *tess_params, const poly_vertex_params "
             "*vertex_params, unsigned tess_index, unsigned tess_patch_base"
       : e.nir->info.stage == MESA_SHADER_FRAGMENT
           ? ", struct ir_sample_info sample = {}, const struct ir_fragment_interp *interp = nullptr"
           : e.draw_cull ? ", struct ir_sample_info sample, const float4 *cull_lo, const float4 *cull_hi, struct ir_cull_interval *cull_output"
           : ", struct ir_sample_info sample = {}");
   /* Add an 8-byte sink at an 8-byte-aligned offset for invalid accesses. */
   e.scratch_pad = ((DIV_ROUND_UP(e.nir->scratch_size, 4) + 1u) & ~1u) * 4;
   if (e.nir->scratch_size)
      ir_nir_printf(&e, "unsigned scratch[%u];\n", e.scratch_pad / 4 + 2);
   if (e.nir->info.stage == MESA_SHADER_COMPUTE)
      ir_nir_printf(&e, "extern __shared__ __attribute__((aligned(16))) unsigned char ir_shared[];\n"
                       "ir_shader_buffer shared = {0, %u, 0};\n"
                       "shared.address = (unsigned long long)ir_shared;\n",
                    e.resources.shared_size);
   nir_foreach_block(block, impl) nir_foreach_instr(instr, block)
   {
      nir_def *d = nir_instr_def(instr);
      if (d) {
         if (d->bit_size != 64 && d->bit_size != 32 && d->bit_size != 16 &&
             d->bit_size != 8 && d->bit_size != 1) {
            ir_nir_fail(&e, "unsupported %u-bit SSA value", d->bit_size);
            break;
         }
         ir_nir_printf(&e, "%s s%u[%u];\n", d->bit_size == 64 ? "unsigned long long" : "unsigned", d->index,
                       d->num_components);
         if (instr->type == nir_instr_type_phi)
            ir_nir_printf(&e, "%s p%u[%u];\n", d->bit_size == 64 ? "unsigned long long" : "unsigned", d->index,
                          d->num_components);
      }
   }
   ir_nir_printf(&e, "goto b%u;\n", nir_start_block(impl)->index);
   nir_foreach_block(block, impl)
   {
      /* The previous block always ends in a jump: nothing falls into the latch. */
      if (ir_nir_loop_latch(&e, block))
         ir_nir_printf(&e, "b%u_latch:; [[clang::noconvergent]] asm volatile(\"\"); goto b%u;\n",
                       block->index, block->index);
      ir_nir_printf(&e, "b%u:;\n", block->index);
      nir_foreach_instr(instr, block)
      {
         if (instr->type != nir_instr_type_phi)
            break;
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         if (!ir_debug(IR_DEBUG_PRED_PHIS))
            break;
         nir_foreach_phi_src(src, phi)
         {
            ir_nir_printf(&e, "if (pred == %u) {\n", src->pred->index);
            for (unsigned c = 0; c < phi->def.num_components; c++)
               ir_nir_printf(&e, "p%u[%u]=s%u[%u];\n", phi->def.index, c,
                             src->src.ssa->index, c);
            ir_nir_printf(&e, "}\n");
         }
      }
      nir_foreach_instr(instr, block)
      {
         if (instr->type != nir_instr_type_phi)
            break;
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         for (unsigned c = 0; c < phi->def.num_components; c++)
            ir_nir_printf(&e, "s%u[%u]=p%u[%u];\n", phi->def.index, c,
                          phi->def.index, c);
      }
      nir_foreach_instr(instr, block) ir_nir_emit_instruction(&e, instr);
      if (block->successors[1]) {
         nir_cf_node *next = nir_cf_node_next(&block->cf_node);
         if (!next || next->type != nir_cf_node_if ||
             nir_first_phi_in_block(block->successors[0]) ||
             nir_first_phi_in_block(block->successors[1])) {
            ir_nir_fail(&e, "unsupported conditional CFG");
            break;
         }
         nir_if *cond = nir_cf_node_as_if(next);
         char x[128];
         ir_nir_source(x, sizeof(x), cond->condition, 0, 'u');
         ir_nir_printf(&e, "if (%s) {\n", x);
         ir_nir_emit_branch(&e, block, block->successors[0]);
         ir_nir_printf(&e, "} else {\n");
         ir_nir_emit_branch(&e, block, block->successors[1]);
         ir_nir_printf(&e, "}\n");
      } else if (block->successors[0])
         ir_nir_emit_branch(&e, block, block->successors[0]);
      else
         ir_nir_printf(&e, "return !demoted;\n");
   }
   ir_nir_printf(&e, "b%u:; return !demoted;\n}\n", impl->end_block->index);
   if (e.region_functions && !e.failed) {
      /* Outlined node loops precede the function that calls them. */
      char *main_text = ir_nir_take_text(&e, main_begin);
      if (main_text) {
         ir_nir_printf(&e, "%s%s", e.region_functions, main_text);
         free(main_text);
      }
   }
   free(e.region_functions);
   e.region_functions = NULL;
   if (e.nir->info.stage == MESA_SHADER_COMPUTE)
      ir_nir_emit_compute_kernel(&e, name, name);
done:
   free(e.region_functions);
   if (!e.failed && e.generic_output)
      *e.generic_output = ir_generic_serialize(&e);
   if (e.nir)
      ralloc_free(e.nir);
   if (e.failed) {
      free(e.text);
      if (error)
         *error = e.error;
      else
         free(e.error);
      return NULL;
   }
   if (resources)
      *resources = e.resources;
   return e.text;
}

/* Mesa NIR blend lowering uses util/blend.h enum types (named PIPE_* for
 * historical reasons); these are compiler utilities, not Gallium dependencies.
 * Core/kernel state still uses IR enums, checked in the frontend adapter.
 * Build separate blend functions from Mesa's shared lowering rather than copy
 * the advanced equations into the HIP rasterizer. Source and destination are
 * supplied by the tile's existing color storage, not a second rendering path.
 */
char *
ir_nir_blend_source(char **error)
{
   struct ir_nir_emitter text = {0};
   if (error)
      *error = NULL;
   const nir_shader_compiler_options compiler_options = {0};
   for (unsigned mode = IR_ADVANCED_BLEND_MULTIPLY; mode <= IR_ADVANCED_BLEND_HSL_LUMINOSITY; mode++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &compiler_options,
                                                     "instinct advanced blend");
      nir_def *src = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
         .dest_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
      nir_store_output(&b, src, nir_imm_int(&b, 0), .write_mask = 15,
         .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      nir_lower_blend_options options = {0};
      options.rt[0] = (nir_lower_blend_rt){
         .format = PIPE_FORMAT_R32G32B32A32_FLOAT, .colormask = 15,
         .advanced_blend = true, .blend_mode = mode,
         .src_premultiplied = true, .dst_premultiplied = true,
         .overlap = PIPE_BLEND_OVERLAP_UNCORRELATED,
      };
      nir_lower_blend(b.shader, &options);
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
      char name[48];
      snprintf(name, sizeof(name), "ir_advanced_blend_%u", mode);
      char *diagnostic = NULL;
      char *source = ir_nir_emit(b.shader, name, NULL, NULL, &diagnostic);
      ralloc_free(b.shader);
      if (!source) {
         free(text.text);
         free(text.error);
         if (error)
            *error = diagnostic;
         else
            free(diagnostic);
         return NULL;
      }
      free(diagnostic);
      ir_nir_printf(&text, "%s", source);
      free(source);
      if (text.failed)
         goto fail;
   }
   ir_nir_printf(&text,
      "__device__ float4 ir_advanced_blend(unsigned mode, float4 src, float4 dst) {\n"
      "float4 inputs[64] = {}, outputs[64] = {};\n"
      "inputs[%u] = src; outputs[%u] = dst;\n"
      "switch(mode) {\n", VARYING_SLOT_VAR0, FRAG_RESULT_DATA0);
   for (unsigned mode = IR_ADVANCED_BLEND_MULTIPLY; mode <= IR_ADVANCED_BLEND_HSL_LUMINOSITY; mode++)
      ir_nir_printf(&text,
         "case %u: ir_advanced_blend_%u(inputs, outputs, nullptr, nullptr, {}, false); break;\n",
         mode, mode);
   ir_nir_printf(&text, "default: return src; } return outputs[%u]; }\n", FRAG_RESULT_DATA0);
   if (text.failed)
      goto fail;
   return text.text;
fail:
   free(text.text);
   if (error)
      *error = text.error;
   else
      free(text.error);
   return NULL;
}

/* Componentwise ops only: vector operations are lowered by the shared Mesa
 * pipeline before generic admission. Half packing consumes scalar operands. */
static bool
ir_generic_alu(nir_op op)
{
   const nir_op_info *info = &nir_op_infos[op];
   if (op == nir_op_pack_half_2x16_split)
      return true;
   if (info->num_inputs > 4 || info->output_size ||
       nir_alu_type_get_type_size(info->output_type) == 64)
      return false;
   for (unsigned j = 0; j < info->num_inputs; j++)
      if (info->input_sizes[j] ||
          nir_alu_type_get_type_size(info->input_types[j]) == 64)
         return false;
   /* mov and bcsel use special emitter handling, still componentwise. */
   return true;
}

static nir_alu_instr *
ir_generic_make_alu(nir_shader *nir, nir_op op)
{
   nir_alu_instr *a = nir_alu_instr_create(nir, op);
   nir_def_init(&a->instr, &a->def, 1, 32);
   a->def.index = 0;
   for (unsigned j = 0; j < nir_op_infos[op].num_inputs; j++) {
      nir_undef_instr *u = nir_undef_instr_create(nir, 1, 32);
      u->def.index = j + 1;
      a->src[j].src = nir_src_for_ssa(&u->def);
   }
   return a;
}

/* A wide value occupies two words in the bounded 32-bit register file.
 * Bit width is per instruction; ordinary ALU storage and helpers stay 32-bit.
 */
static unsigned
ir_generic_width(nir_alu_instr *a)
{
   unsigned width = a->def.bit_size == 64 ? 1u : 0u;
   for (unsigned j = 0; j < nir_op_infos[a->op].num_inputs; j++)
      if (a->src[j].src.ssa->bit_size == 64) width |= 2u << j;
   return width;
}

static nir_alu_instr *
ir_generic_make_wide_alu(nir_shader *nir, nir_op op)
{
   const nir_op_info *info = &nir_op_infos[op];
   if (info->num_inputs > 4 || info->output_size) return NULL;
   unsigned output_bits = nir_alu_type_get_type_size(info->output_type);
   if (!output_bits) output_bits = nir_alu_type_get_base_type(info->output_type) == nir_type_bool ? 32 : 64;
   nir_alu_instr *a = ir_generic_make_alu(nir, op);
   a->def.bit_size = output_bits == 1 ? 32 : output_bits;
   for (unsigned j = 0; j < info->num_inputs; j++) {
      if (info->input_sizes[j]) return NULL;
      unsigned bits = nir_alu_type_get_type_size(info->input_types[j]);
      if (!bits) bits = (op == nir_op_bcsel && j == 0) ||
         ((op == nir_op_ishl || op == nir_op_ishr || op == nir_op_ushr) && j == 1) ||
         nir_alu_type_get_base_type(info->input_types[j]) == nir_type_bool ? 32 :
         (op == nir_op_f2f64 || op == nir_op_i2f64 || op == nir_op_u2f64 ||
          op == nir_op_i2i64 || op == nir_op_u2u64 || op == nir_op_b2f64 || op == nir_op_b2i64) ? 32 : 64;
      a->src[j].src.ssa->bit_size = bits == 1 ? 32 : bits;
   }
   return ir_generic_width(a) ? a : NULL;
}

static bool
ir_generic_wide_supported(nir_shader *nir, nir_op op, unsigned width)
{
   nir_alu_instr *a = ir_generic_make_wide_alu(nir, op);
   if (!a || ir_generic_width(a) != width) return false;
   struct ir_nir_emitter probe = {0};
   ir_nir_emit_alu(&probe, a);
   bool supported = !probe.failed;
   free(probe.text); free(probe.error);
   return supported;
}

static bool
ir_generic_alu_supported(nir_shader *nir, nir_op op)
{
   if (!ir_generic_alu(op))
      return false;
   struct ir_nir_emitter probe = {0};
   ir_nir_emit_alu(&probe, ir_generic_make_alu(nir, op));
   bool supported = !probe.failed;
   free(probe.text);
   free(probe.error);
   return supported;
}

static int
ir_generic_intrinsic(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_load_per_vertex_input: return IR_GENERIC_GS_INPUT;
   case nir_intrinsic_emit_vertex_with_counter: return IR_GENERIC_GS_EMIT_POINT;
   case nir_intrinsic_load_primitive_id: return IR_GENERIC_GS_PRIMITIVE;
   case nir_intrinsic_load_invocation_id: return IR_GENERIC_GS_INVOCATION;
   case nir_intrinsic_end_primitive_with_counter:
   case nir_intrinsic_set_vertex_and_primitive_count: return IR_GENERIC_GS_COUNTER;
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap: return IR_GENERIC_CS_ATOMIC;
   case nir_intrinsic_load_shared: return IR_GENERIC_CS_SHARED_LOAD;
   case nir_intrinsic_store_shared: return IR_GENERIC_CS_SHARED_STORE;
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap: return IR_GENERIC_CS_SHARED_ATOMIC;
   case nir_intrinsic_barrier: return IR_GENERIC_CS_MEMORY_BARRIER;
   case nir_intrinsic_load_ssbo: return IR_GENERIC_CS_LOAD;
   case nir_intrinsic_store_ssbo: return IR_GENERIC_CS_STORE;
   case nir_intrinsic_get_ssbo_size: return IR_GENERIC_CS_SIZE;
   case nir_intrinsic_load_local_invocation_id: return IR_GENERIC_CS_LOCAL_ID;
   case nir_intrinsic_load_workgroup_id: return IR_GENERIC_CS_GROUP_ID;
   case nir_intrinsic_load_num_workgroups: return IR_GENERIC_CS_GROUP_COUNT;
   case nir_intrinsic_load_workgroup_size: return IR_GENERIC_CS_GROUP_SIZE;
   case nir_intrinsic_load_base_workgroup_id: return IR_GENERIC_CS_BASE_GROUP;
   case nir_intrinsic_load_local_invocation_index: return IR_GENERIC_CS_LOCAL_INDEX;
   case nir_intrinsic_load_input: return IR_GENERIC_INPUT;
   /* Explicit interpolation needs primitive context; never drop barycentrics. */
   case nir_intrinsic_load_interpolated_input: return -1;
   case nir_intrinsic_load_output: return IR_GENERIC_OUTPUT_LOAD;
   case nir_intrinsic_store_output: return IR_GENERIC_OUTPUT_STORE;
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ubo_vec4: return IR_GENERIC_UBO;
   case nir_intrinsic_load_vertex_id: return IR_GENERIC_VERTEX_ID;
   case nir_intrinsic_load_vertex_id_zero_base: return IR_GENERIC_VERTEX_ZERO_ID;
   case nir_intrinsic_load_instance_id: return IR_GENERIC_INSTANCE_ID;
   case nir_intrinsic_load_base_vertex: return IR_GENERIC_BASE_VERTEX;
   case nir_intrinsic_load_base_instance: return IR_GENERIC_BASE_INSTANCE;
   case nir_intrinsic_load_sample_id: return IR_GENERIC_SAMPLE_ID;
   case nir_intrinsic_load_sample_pos: return IR_GENERIC_SAMPLE_POS;
   case nir_intrinsic_load_sample_mask_in: return IR_GENERIC_SAMPLE_MASK;
   case nir_intrinsic_load_front_face: return IR_GENERIC_FRONT;
   case nir_intrinsic_load_point_coord: return IR_GENERIC_POINT;
   case nir_intrinsic_load_barycentric_sample:
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid: return IR_GENERIC_ZERO;
   case nir_intrinsic_load_helper_invocation:
   case nir_intrinsic_is_helper_invocation: return IR_GENERIC_HELPER;
   case nir_intrinsic_demote: return IR_GENERIC_DEMOTE;
   case nir_intrinsic_demote_if: return IR_GENERIC_DEMOTE_IF;
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_fine: return IR_GENERIC_DDX;
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_fine: return IR_GENERIC_DDY;
   case nir_intrinsic_ddx_coarse: return IR_GENERIC_DDX_COARSE;
   case nir_intrinsic_ddy_coarse: return IR_GENERIC_DDY_COARSE;
   default: return -1;
   }
}

/* Texture operands occupy two following records: sixteen scalar register
 * indices. All three records count toward the existing instruction budget. */
#define IR_GENERIC_TEXTURE_RECORDS 2

static unsigned
ir_generic_texture_key(nir_texop op, enum glsl_sampler_dim dim, bool array, bool offset, bool shadow)
{
   return IR_GENERIC_TEXTURE + op + ((unsigned)dim << 8) +
          ((unsigned)array << 12) + ((unsigned)offset << 13) + ((unsigned)shadow << 14);
}

static nir_tex_instr *
ir_generic_make_texture(nir_shader *nir, nir_texop op,
                        enum glsl_sampler_dim dim, bool array, bool offset, bool shadow)
{
   bool size = op == nir_texop_txs, levels = op == nir_texop_query_levels;
   bool query = op == nir_texop_lod;
   bool has_lod = dim != GLSL_SAMPLER_DIM_BUF && dim != GLSL_SAMPLER_DIM_MS &&
      (op == nir_texop_txb || op == nir_texop_txl || op == nir_texop_txf || size);
   bool samples = op == nir_texop_texture_samples;
   bool has_coord = !size && !levels && !samples;
   bool compare = shadow && has_coord && !query;
   unsigned dimension = dim == GLSL_SAMPLER_DIM_1D || dim == GLSL_SAMPLER_DIM_BUF ? 1 : dim == GLSL_SAMPLER_DIM_3D ? 3 : 2;
   unsigned coordinates = (dim == GLSL_SAMPLER_DIM_CUBE ? 3 : dimension) + (array && !query);
   unsigned count = has_coord + has_lod + 2 * (op == nir_texop_txd) + offset + compare +
                    (dim == GLSL_SAMPLER_DIM_MS && op == nir_texop_txf_ms);
   nir_tex_instr *tex = nir_tex_instr_create(nir, count);
   tex->op = op; tex->sampler_dim = dim; tex->is_array = array;
   tex->is_shadow = shadow; tex->is_new_style_shadow = shadow;
   tex->is_gather_implicit_lod = false;
   tex->instr.block = nir_block_create(nir_function_impl_create_bare(nir));
   tex->coord_components = has_coord ? coordinates : 0;
   tex->dest_type = size || levels || samples ? nir_type_int32 : nir_type_float32;
   nir_def_init(&tex->instr, &tex->def, size ? dimension + array : levels || samples ? 1 : query ? 2 : op == nir_texop_tg4 ? 4 : shadow ? 1 : 4, 32);
   tex->def.index = 0;
   unsigned src = 0;
   const nir_tex_src_type types[] = {nir_tex_src_coord, op == nir_texop_txb ? nir_tex_src_bias : nir_tex_src_lod,
      nir_tex_src_ddx, nir_tex_src_ddy, nir_tex_src_offset, nir_tex_src_comparator, nir_tex_src_ms_index};
   unsigned components[] = {coordinates, 1, dim == GLSL_SAMPLER_DIM_CUBE ? 3 : dimension,
      dim == GLSL_SAMPLER_DIM_CUBE ? 3 : dimension, dimension, 1, 1};
   bool enabled[] = {has_coord, has_lod, op == nir_texop_txd, op == nir_texop_txd, offset, compare,
      dim == GLSL_SAMPLER_DIM_MS && op == nir_texop_txf_ms};
   for (unsigned j = 0; j < 7; j++) {
      if (!enabled[j]) continue;
      nir_undef_instr *u = nir_undef_instr_create(nir, components[j], 32);
      u->def.index = j + 1;
      tex->src[src].src_type = types[j];
      tex->src[src++].src = nir_src_for_ssa(&u->def);
   }
   return tex;
}

static bool
ir_generic_texture_shape(nir_texop op, enum glsl_sampler_dim dim, bool array, bool offset, bool shadow)
{
   if (op == nir_texop_tg4 && dim != GLSL_SAMPLER_DIM_2D && dim != GLSL_SAMPLER_DIM_CUBE) return false;
   if (dim == GLSL_SAMPLER_DIM_BUF) return !array && !offset && !shadow && (op == nir_texop_txf || op == nir_texop_txs);
   if (dim == GLSL_SAMPLER_DIM_MS) return !offset && !shadow && (op == nir_texop_txf_ms || op == nir_texop_txs || op == nir_texop_texture_samples);
   if (shadow && (dim == GLSL_SAMPLER_DIM_3D || op == nir_texop_txf)) return false;
   if (dim != GLSL_SAMPLER_DIM_1D && dim != GLSL_SAMPLER_DIM_2D &&
       dim != GLSL_SAMPLER_DIM_3D && dim != GLSL_SAMPLER_DIM_CUBE) return false;
   if (array && dim == GLSL_SAMPLER_DIM_3D) return false;
   if (offset && (dim == GLSL_SAMPLER_DIM_CUBE || op == nir_texop_txs ||
       op == nir_texop_query_levels || op == nir_texop_lod)) return false;
   if (op == nir_texop_txf && dim == GLSL_SAMPLER_DIM_CUBE) return false;
   return op == nir_texop_tex || op == nir_texop_txb || op == nir_texop_txl ||
          op == nir_texop_txd || op == nir_texop_txf || op == nir_texop_txs ||
          op == nir_texop_query_levels || op == nir_texop_lod || op == nir_texop_tg4;
}

static bool
ir_generic_texture(nir_shader *nir, nir_tex_instr *tex, const unsigned *regs,
                   struct ir_generic_instruction *out, unsigned operands[16])
{
   bool offset = nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0;
   if (nir_tex_instr_has_explicit_tg4_offsets(tex) ||
       !ir_generic_texture_shape(tex->op, tex->sampler_dim, tex->is_array, offset, tex->is_shadow) ||
       (tex->is_shadow && !tex->is_new_style_shadow) || tex->is_gather_implicit_lod || tex->is_sparse || tex->embedded_sampler ||
       tex->texture_index >= IR_MAX_SAMPLERS ||
       (nir_tex_instr_need_sampler(tex) && tex->sampler_index >= IR_MAX_SAMPLERS) ||
       tex->def.bit_size != 32) return false;
   nir_tex_instr *shape = ir_generic_make_texture(nir,
       tex->op, tex->sampler_dim, tex->is_array, offset, tex->is_shadow);
   if (tex->def.num_components != shape->def.num_components ||
       tex->coord_components != shape->coord_components) return false;
   bool seen[7] = {false};
   static const unsigned base[] = {0,4,5,8,11,14,15};
   for (unsigned j = 0; j < tex->num_srcs; j++) {
      nir_tex_src *src = &tex->src[j];
      /* Shared emitter ignores the canonical query_levels LOD source. */
      if (tex->op == nir_texop_query_levels && src->src_type == nir_tex_src_lod) continue;
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_MS && src->src_type == nir_tex_src_lod &&
          nir_src_is_const(src->src) && nir_src_as_uint(src->src) == 0) continue;
      if (!nir_tex_instr_need_sampler(tex) && src->src_type == nir_tex_src_sampler_offset) continue;
      int k = -1;
      for (unsigned i = 0; i < shape->num_srcs; i++)
         if (shape->src[i].src_type == src->src_type) {
            k = shape->src[i].src.ssa->index - 1;
            if (src->src.ssa->num_components != shape->src[i].src.ssa->num_components) return false;
         }
      if (k < 0 || seen[k] || src->src.ssa->bit_size != 32) return false;
      seen[k] = true;
      for (unsigned c = 0; c < src->src.ssa->num_components; c++)
         operands[base[k] + c] = regs[src->src.ssa->index] + c;
   }
   for (unsigned i = 0; i < shape->num_srcs; i++)
      if (!seen[shape->src[i].src.ssa->index - 1]) return false;
   out->op = ir_generic_texture_key(tex->op, tex->sampler_dim, tex->is_array, offset, tex->is_shadow);
   out->imm[0] = tex->texture_index; out->imm[1] = tex->sampler_index;
   out->imm[2] = tex->def.num_components;
   out->imm[3] = tex->component;
   return true;
}

static nir_intrinsic_instr *
ir_generic_make_image(nir_shader *nir, nir_intrinsic_op op, enum glsl_sampler_dim dim, bool array)
{
   nir_intrinsic_instr *in=nir_intrinsic_instr_create(nir,op);
   nir_intrinsic_set_image_dim(in,dim);nir_intrinsic_set_image_array(in,array);
   unsigned count=op==nir_intrinsic_image_size ? (dim==GLSL_SAMPLER_DIM_1D?1:dim==GLSL_SAMPLER_DIM_BUF?1:dim==GLSL_SAMPLER_DIM_3D?3:2)+array : op==nir_intrinsic_image_samples?1:4;
   in->num_components=count;nir_def_init(&in->instr,&in->def,count,32);in->def.index=0;
   for(unsigned j=0;j<nir_intrinsic_infos[op].num_srcs;j++) {
      unsigned components=j==1?4:j==3?4:1;
      nir_undef_instr *u=nir_undef_instr_create(nir,components,32);u->def.index=j+1;in->src[j]=nir_src_for_ssa(&u->def);
   }
   unsigned lod=op==nir_intrinsic_image_store?4:3;
   if(op==nir_intrinsic_image_load || op==nir_intrinsic_image_store) {
      nir_load_const_instr *constant=nir_load_const_instr_create(nir,1,32);constant->value[0].u32=0;constant->def.index=lod+1;in->src[lod]=nir_src_for_ssa(&constant->def);
   }
   return in;
}

static bool
ir_generic_image(struct ir_nir_emitter *e, nir_intrinsic_instr *in,const unsigned *regs,
                 struct ir_generic_instruction *out,unsigned operands[16])
{
   nir_intrinsic_op op=in->intrinsic;
   if(e->nir->info.stage!=MESA_SHADER_COMPUTE ||
      (op!=nir_intrinsic_image_load && op!=nir_intrinsic_image_store && op!=nir_intrinsic_image_size && op!=nir_intrinsic_image_samples))return false;
   enum glsl_sampler_dim dim=nir_intrinsic_image_dim(in);bool array=nir_intrinsic_image_array(in);
   if(dim!=GLSL_SAMPLER_DIM_1D && dim!=GLSL_SAMPLER_DIM_2D && dim!=GLSL_SAMPLER_DIM_3D && dim!=GLSL_SAMPLER_DIM_CUBE && dim!=GLSL_SAMPLER_DIM_BUF && dim!=GLSL_SAMPLER_DIM_RECT && dim!=GLSL_SAMPLER_DIM_MS)return false;
   if(array&&(dim==GLSL_SAMPLER_DIM_3D||dim==GLSL_SAMPLER_DIM_BUF||dim==GLSL_SAMPLER_DIM_RECT))return false;
   if(op==nir_intrinsic_image_load||op==nir_intrinsic_image_store) {
      unsigned lod=op==nir_intrinsic_image_store?4:3;
      if(!nir_src_is_const(in->src[lod])||nir_src_as_uint(in->src[lod])!=0)return false;
   }
   for(unsigned j=0;j<nir_intrinsic_infos[op].num_srcs;j++) {
      if(in->src[j].ssa->bit_size!=32)return false;
      if(j==1 && (op==nir_intrinsic_image_load || op==nir_intrinsic_image_store) &&
         in->src[j].ssa->num_components < nir_image_intrinsic_coord_components(in))return false;
      if(j!=1 && j<3 && in->src[j].ssa->num_components!=1)return false;
      if(j>=3)continue;
      out->src[j]=regs[in->src[j].ssa->index];
   }
   if(op==nir_intrinsic_image_store) {
      if(in->src[3].ssa->num_components!=4||in->src[3].ssa->bit_size!=32)return false;
      out->src[3]=regs[in->src[3].ssa->index];
   }
   if(op!=nir_intrinsic_image_store&&(in->def.bit_size!=32||in->def.num_components>4))return false;
   out->op=IR_GENERIC_IMAGE+op+((unsigned)dim<<10)+((unsigned)array<<14);
   out->imm[0]=nir_intrinsic_range_base(in);out->imm[1]=(op==nir_intrinsic_image_load || op==nir_intrinsic_image_store)?nir_image_intrinsic_coord_components(in):0;
   out->imm[2]=op==nir_intrinsic_image_store?0:in->def.num_components;
   return true;
}

static bool
ir_generic_append(struct util_dynarray *code, struct ir_generic_instruction instruction)
{
   if (util_dynarray_num_elements(code, struct ir_generic_instruction) >= IR_GENERIC_INSTRUCTIONS) return false;
   util_dynarray_append(code, instruction);
   return true;
}

static bool
ir_generic_tess(struct ir_nir_emitter *e, nir_intrinsic_instr *in, unsigned c,
                const unsigned *regs, struct ir_generic_instruction *out)
{
   if (e->generic_external_global || (e->nir->info.stage != MESA_SHADER_TESS_CTRL &&
       e->nir->info.stage != MESA_SHADER_TESS_EVAL)) return false;
   switch (in->intrinsic) {
   case nir_intrinsic_load_tess_param_buffer_poly: out->op=IR_GENERIC_TESS_PARAM; break;
   case nir_intrinsic_load_vertex_param_buffer_poly: out->op=IR_GENERIC_TESS_VERTEX_PARAM; break;
   case nir_intrinsic_load_vs_outputs_poly: out->op=IR_GENERIC_TESS_VS_OUTPUTS; break;
   case nir_intrinsic_load_global: out->op=IR_GENERIC_TESS_GLOBAL_LOAD; break;
   case nir_intrinsic_load_global_constant: out->op=IR_GENERIC_TESS_GLOBAL_CONSTANT; break;
   case nir_intrinsic_store_global: out->op=IR_GENERIC_TESS_GLOBAL_STORE; break;
   case nir_intrinsic_load_workgroup_id:
      if(e->nir->info.stage!=MESA_SHADER_TESS_CTRL) return false;
      out->op=IR_GENERIC_TESS_PATCH_ID; break;
   case nir_intrinsic_load_base_workgroup_id: out->op=IR_GENERIC_TESS_BASE_PATCH; break;
   case nir_intrinsic_load_vertex_id:
   case nir_intrinsic_load_global_invocation_id:
      if(e->nir->info.stage!=MESA_SHADER_TESS_EVAL) return false;
      out->op=IR_GENERIC_TESS_DOMAIN_ID; break;
   case nir_intrinsic_barrier:
      if(e->nir->info.stage!=MESA_SHADER_TESS_CTRL ||
         nir_intrinsic_memory_scope(in) > SCOPE_SUBGROUP ||
         (nir_intrinsic_memory_modes(in) & ~nir_var_mem_global) ||
         (nir_intrinsic_execution_scope(in)!=SCOPE_NONE && nir_intrinsic_execution_scope(in)!=SCOPE_SUBGROUP)) return false;
      out->op=nir_intrinsic_execution_scope(in)==SCOPE_NONE?IR_GENERIC_TESS_MEMORY_BARRIER:IR_GENERIC_TESS_SUBGROUP_BARRIER; break;
   default: return false;
   }
   bool store=in->intrinsic==nir_intrinsic_store_global;
   bool memory=out->op>=IR_GENERIC_TESS_GLOBAL_LOAD && out->op<=IR_GENERIC_TESS_GLOBAL_STORE;
   for(unsigned j=0;j<nir_intrinsic_infos[in->intrinsic].num_srcs;j++) out->src[j]=regs[in->src[j].ssa->index];
   if(memory) {
      unsigned bits=store?in->src[0].ssa->bit_size:in->def.bit_size;
      if((bits!=32 && bits!=64) || (nir_intrinsic_access(in)&ACCESS_VOLATILE) ||
         in->src[store?1:0].ssa->bit_size!=64 || in->src[store?1:0].ssa->num_components!=1) return false;
      out->imm[1]=c*(bits/8);out->imm[3]=bits==64?2:0;
      if(store) out->src[0]+=c*(bits==64?2:1);
   } else if(out->op<=IR_GENERIC_TESS_VS_OUTPUTS) {
      if(in->def.num_components!=1 || in->def.bit_size!=64) return false;
      out->imm[3]=2;
   } else out->imm[1]=c;
   return true;
}

static bool
ir_generic_block(struct ir_nir_emitter *e, nir_block *block, const unsigned *regs,
                 const unsigned *temps, struct util_dynarray *code, unsigned loops)
{
   if (!ir_generic_append(code, (struct ir_generic_instruction){.op=IR_GENERIC_BLOCK,.imm={block->index}})) return false;
   nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_phi) break;
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      nir_foreach_phi_src(src, phi) {
         for (unsigned c = 0; c < phi->def.num_components * (phi->def.bit_size == 64 ? 2 : 1); c++)
            if (!ir_generic_append(code, (struct ir_generic_instruction){.op=IR_GENERIC_PHI,
                  .dst=temps[phi->def.index]+c,.src={regs[src->src.ssa->index]+c},.imm={src->pred->index}})) return false;
      }
   }
   nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_phi) break;
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      for (unsigned c = 0; c < phi->def.num_components * (phi->def.bit_size == 64 ? 2 : 1); c++)
         if (!ir_generic_append(code, (struct ir_generic_instruction){.op=IR_GENERIC_PHI_COMMIT,
               .dst=regs[phi->def.index]+c,.src={temps[phi->def.index]+c}})) return false;
   }
   nir_foreach_instr(instr, block) {
      if (instr->type == nir_instr_type_phi) continue;
      if (instr->type == nir_instr_type_jump) {
         nir_jump_type jump = nir_instr_as_jump(instr)->type;
         unsigned op = jump == nir_jump_break ? IR_GENERIC_BREAK : jump == nir_jump_continue ? IR_GENERIC_CONTINUE : jump == nir_jump_return || jump == nir_jump_halt ? IR_GENERIC_RETURN : 0;
         if (!op || ((op == IR_GENERIC_BREAK || op == IR_GENERIC_CONTINUE) && !loops) || !ir_generic_append(code, (struct ir_generic_instruction){.op=op})) return false;
         continue;
      }
      nir_def *def = nir_instr_def(instr);
      unsigned components = def ? def->num_components : 1;
      if (instr->type == nir_instr_type_intrinsic &&
          (nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_output ||
           nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_ssbo ||
           nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_shared ||
           nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_global))
         components = nir_instr_as_intrinsic(instr)->num_components;
      if (instr->type == nir_instr_type_tex || (instr->type==nir_instr_type_intrinsic &&
          (nir_instr_as_intrinsic(instr)->intrinsic==nir_intrinsic_image_load || nir_instr_as_intrinsic(instr)->intrinsic==nir_intrinsic_image_store || nir_instr_as_intrinsic(instr)->intrinsic==nir_intrinsic_image_size || nir_instr_as_intrinsic(instr)->intrinsic==nir_intrinsic_image_samples)))
         components = 1;
      for (unsigned c = 0; c < components; c++) {
         struct ir_generic_instruction out = {.dst = def ? regs[def->index] + c * (def->bit_size == 64 ? 2 : 1) : 0};
         unsigned operands[16] = {0};
         unsigned texture_offset = ~0u, sampler_offset = ~0u;
         if (instr->type == nir_instr_type_load_const) {
            out.op = IR_GENERIC_CONST;
            if (def->bit_size == 64) {
               out.imm[0] = (unsigned)nir_instr_as_load_const(instr)->value[c].u64;
               if (!ir_generic_append(code, out)) return false;
               out.dst++; out.imm[0] = nir_instr_as_load_const(instr)->value[c].u64 >> 32;
            } else out.imm[0] = nir_instr_as_load_const(instr)->value[c].u32;
         } else if (instr->type == nir_instr_type_undef) {
            out.op = IR_GENERIC_CONST;
            if (def->bit_size == 64) { if (!ir_generic_append(code, out)) return false; out.dst++; }
         } else if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *a = nir_instr_as_alu(instr);
            out.imm[2] = (nir_alu_instr_no_contract(a) ? 1u : 0u) |
                         (nir_alu_instr_no_reassoc(a) ? 2u : 0u);
            if (a->op == nir_op_vec2 || a->op == nir_op_vec3 || a->op == nir_op_vec4) {
               out.op = IR_GENERIC_ALU + nir_op_mov;
               out.src[0] = regs[a->src[c].src.ssa->index] + a->src[c].swizzle[0] * (a->def.bit_size == 64 ? 2 : 1);
               out.imm[1] = a->def.bit_size == 64 ? 3 : 0;
            } else {
               unsigned width = ir_generic_width(a);
               if (width ? !ir_generic_wide_supported(e->nir,a->op,width) : !ir_generic_alu_supported(e->nir,a->op)) return false;
               out.imm[1] = width;
            out.op = IR_GENERIC_ALU + a->op;
            out.imm[3] = a->def.bit_size == 1;
            for (unsigned j = 0; j < nir_op_infos[a->op].num_inputs; j++) {
               out.src[j] = regs[a->src[j].src.ssa->index] + a->src[j].swizzle[c] * (a->src[j].src.ssa->bit_size == 64 ? 2 : 1);
            }
            }
         } else if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            /* Invalid non-fragment implicit LOD is normally lowered by Mesa.
             * Do not reinterpret residual VS implicit ops as fragment quads. */
            if (e->nir->info.stage != MESA_SHADER_FRAGMENT &&
                (tex->op == nir_texop_tex || tex->op == nir_texop_txb)) return false;
            if (e->nir->info.stage != MESA_SHADER_FRAGMENT && tex->op == nir_texop_lod) return false;
            if (!ir_generic_texture(e->nir, tex, regs, &out, operands)) return false;
            struct hash_entry *entry = _mesa_hash_table_search(e->generic_descriptors, tex);
            if (entry) {
               struct ir_generic_descriptors *saved = entry->data;
               if (saved->texture) texture_offset = regs[saved->texture->index];
               if (saved->sampler) sampler_offset = regs[saved->sampler->index];
            }
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (ir_generic_tess(e,in,c,regs,&out)) {
               if(in->intrinsic==nir_intrinsic_store_global && !(nir_intrinsic_write_mask(in)&(1u<<c))) continue;
               if(!ir_generic_append(code,out)) return false;
               continue;
            }
            int op = ir_generic_intrinsic(in->intrinsic);
            if(op<0) {
               if(!ir_generic_image(e,in,regs,&out,operands))return false;
               if(!ir_generic_append(code,out))return false;
               continue;
            }
            if (op >= IR_GENERIC_CS_LOAD && op <= IR_GENERIC_CS_SHARED_ATOMIC && e->nir->info.stage != MESA_SHADER_COMPUTE &&
                !(op==IR_GENERIC_CS_LOCAL_ID && e->nir->info.stage==MESA_SHADER_TESS_CTRL) &&
                !(e->nir->info.stage == MESA_SHADER_VERTEX &&
                  ((op >= IR_GENERIC_CS_LOAD && op <= IR_GENERIC_CS_SIZE) ||
                   op == IR_GENERIC_CS_ATOMIC ||
                   (op == IR_GENERIC_CS_MEMORY_BARRIER && nir_intrinsic_execution_scope(in) == SCOPE_NONE)))) return false;
            if (op >= IR_GENERIC_GS_INPUT && op <= IR_GENERIC_GS_COUNTER && e->nir->info.stage != MESA_SHADER_GEOMETRY) return false;
            if (op == IR_GENERIC_GS_EMIT_POINT) {
               op = e->nir->info.gs.output_primitive == MESA_PRIM_POINTS ? IR_GENERIC_GS_EMIT_POINT :
                    e->nir->info.gs.output_primitive == MESA_PRIM_LINE_STRIP ? IR_GENERIC_GS_EMIT_LINE : IR_GENERIC_GS_EMIT_TRIANGLE;
            }
            if (op == IR_GENERIC_CS_ATOMIC || op == IR_GENERIC_CS_SHARED_ATOMIC) out.op = op + nir_intrinsic_atomic_op(in);
            else if (op == IR_GENERIC_CS_MEMORY_BARRIER) out.op = nir_intrinsic_execution_scope(in) == SCOPE_NONE ? IR_GENERIC_CS_MEMORY_BARRIER : IR_GENERIC_CS_WORKGROUP_BARRIER;
            else out.op = op;
            for (unsigned j = 0; j < nir_intrinsic_infos[in->intrinsic].num_srcs; j++) {
               if (in->src[j].ssa->bit_size == 64 && !((op == IR_GENERIC_CS_STORE || op == IR_GENERIC_CS_SHARED_STORE) && j == 0)) return false;
               out.src[j] = regs[in->src[j].ssa->index];
            }
            if (op == IR_GENERIC_CS_LOAD || op == IR_GENERIC_CS_STORE || op == IR_GENERIC_CS_SHARED_LOAD || op == IR_GENERIC_CS_SHARED_STORE) {
               unsigned bits = (op == IR_GENERIC_CS_STORE || op == IR_GENERIC_CS_SHARED_STORE) ? in->src[0].ssa->bit_size : in->def.bit_size;
               if (bits != 32 && bits != 64) return false;
               if(bits==64) out.imm[3]=2;
               out.imm[1] = c * (bits / 8) + ((op == IR_GENERIC_CS_SHARED_LOAD || op == IR_GENERIC_CS_SHARED_STORE) ? nir_intrinsic_base(in) : 0);
               if (op == IR_GENERIC_CS_STORE || op == IR_GENERIC_CS_SHARED_STORE) {
                  if (!(nir_intrinsic_write_mask(in) & (1u<<c))) continue;
                  out.src[0] += c * (bits == 64 ? 2 : 1);
               }
            } else if (op == IR_GENERIC_CS_SHARED_ATOMIC) out.imm[1] = nir_intrinsic_base(in);
            else if (op >= IR_GENERIC_CS_LOCAL_ID && op <= IR_GENERIC_CS_BASE_GROUP) out.imm[1] = c;
            else if (op == IR_GENERIC_GS_INPUT) {
               out.imm[0] = nir_intrinsic_io_semantics(in).location;
               out.imm[1] = nir_intrinsic_component(in) + c;
               out.imm[2] = e->nir->info.gs.vertices_in;
            } else if (op >= IR_GENERIC_GS_EMIT_POINT && op <= IR_GENERIC_GS_EMIT_TRIANGLE) {
               out.imm[0] = e->nir->info.gs.vertices_out;
               out.imm[1] = nir_intrinsic_stream_id(in);
            } else if (op == IR_GENERIC_INPUT || op == IR_GENERIC_OUTPUT_LOAD || op == IR_GENERIC_OUTPUT_STORE) {
               unsigned slot = nir_intrinsic_io_semantics(in).location;
               if (nir_intrinsic_io_semantics(in).high_dvec2) return false;
               if (nir_intrinsic_io_semantics(in).dual_source_blend_index)
                  slot = FRAG_RESULT_DUAL_SRC_BLEND;
               out.imm[0] = slot;
               out.imm[1] = nir_intrinsic_component(in) + c;
               if (op == IR_GENERIC_INPUT && in->intrinsic == nir_intrinsic_load_interpolated_input)
                  out.src[0] = out.src[1];
               if (op == IR_GENERIC_OUTPUT_STORE) {
                  if (!(nir_intrinsic_write_mask(in) & (1u << c))) continue;
                  out.src[0] += c;
               }
            } else if (op == IR_GENERIC_UBO) {
               if (in->intrinsic == nir_intrinsic_load_ubo_vec4) {
                  out.imm[0] = nir_intrinsic_base(in);
                  out.imm[1] = (def->bit_size / 8) * (nir_intrinsic_component(in) + c);
                  out.imm[2] = 1;
               } else out.imm[1] = (def->bit_size / 8) * c;
            } else if (op == IR_GENERIC_POINT || op == IR_GENERIC_SAMPLE_POS)
               out.imm[1] = c;
            else if (op >= IR_GENERIC_DDX && op <= IR_GENERIC_DDY_COARSE)
               out.src[0] += c;
            if (def && def->bit_size == 64) {
               if (op != IR_GENERIC_UBO && op != IR_GENERIC_CS_LOAD && op != IR_GENERIC_CS_SHARED_LOAD) return false;
               out.imm[3] = 2;
            } else if (!((op==IR_GENERIC_CS_STORE || op==IR_GENERIC_CS_SHARED_STORE) && in->src[0].ssa->bit_size==64)) out.imm[3] = def && def->bit_size == 1;
         } else return false;
         if (util_dynarray_num_elements(code, struct ir_generic_instruction) +
             (instr->type == nir_instr_type_tex ? 4 : 1) > IR_GENERIC_INSTRUCTIONS)
            return false;
         util_dynarray_append(code, out);
         if (instr->type == nir_instr_type_tex) {
            for (unsigned record = 0; record < IR_GENERIC_TEXTURE_RECORDS; record++) {
               struct ir_generic_instruction data = {0};
               if (record == 0) { data.op = texture_offset; data.dst = sampler_offset; }
               memcpy(data.src, operands + record * 8, 4 * sizeof(unsigned));
               memcpy(data.imm, operands + record * 8 + 4, 4 * sizeof(unsigned));
               util_dynarray_append(code, data);
            }
         }
      }
   }
   return true;
}

static bool
ir_generic_cf(struct ir_nir_emitter *e, struct exec_list *list, const unsigned *regs,
              const unsigned *temps, struct util_dynarray *code, unsigned depth, unsigned loops)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         if (!ir_generic_block(e, nir_cf_node_as_block(node), regs, temps, code, loops)) return false;
      } else if (node->type == nir_cf_node_if) {
         if (depth == IR_GENERIC_STACK) return false;
         nir_if *if_node = nir_cf_node_as_if(node);
         if (!ir_generic_append(code, (struct ir_generic_instruction){.op=IR_GENERIC_IF,.src={regs[if_node->condition.ssa->index]}}) ||
             !ir_generic_cf(e, &if_node->then_list, regs, temps, code, depth+1, loops) ||
             !ir_generic_append(code, (struct ir_generic_instruction){.op=IR_GENERIC_ELSE}) ||
             !ir_generic_cf(e, &if_node->else_list, regs, temps, code, depth+1, loops) ||
             !ir_generic_append(code, (struct ir_generic_instruction){.op=IR_GENERIC_ENDIF})) return false;
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (depth == IR_GENERIC_STACK || nir_loop_has_continue_construct(loop)) return false;
         unsigned begin = util_dynarray_num_elements(code, struct ir_generic_instruction);
         if (!ir_generic_append(code, (struct ir_generic_instruction){.op=IR_GENERIC_LOOP}) ||
             !ir_generic_cf(e, &loop->body, regs, temps, code, depth+1, loops+1) ||
             !ir_generic_append(code, (struct ir_generic_instruction){.op=IR_GENERIC_ENDLOOP,.imm={begin+1}})) return false;
      } else return false;
   }
   return true;
}

static struct ir_generic_shader *
ir_generic_serialize(struct ir_nir_emitter *e)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(e->nir);
   if ((e->nir->info.stage != MESA_SHADER_VERTEX &&
        e->nir->info.stage != MESA_SHADER_FRAGMENT &&
        e->nir->info.stage != MESA_SHADER_GEOMETRY &&
        e->nir->info.stage != MESA_SHADER_COMPUTE &&
        e->nir->info.stage != MESA_SHADER_TESS_CTRL &&
        e->nir->info.stage != MESA_SHADER_TESS_EVAL) || e->nir->scratch_size || e->nir->constant_data_size ||
       e->resources.shared_size > 32768 ||
       (e->nir->info.stage == MESA_SHADER_FRAGMENT &&
        (e->nir->info.inputs_read & VARYING_BIT_PRIMITIVE_ID)))
      return NULL;
   if (e->generic_external_global && (e->nir->info.stage==MESA_SHADER_TESS_CTRL || e->nir->info.stage==MESA_SHADER_TESS_EVAL)) return NULL;
   unsigned blocks=0; bool workgroup_barrier=false;
   nir_foreach_block(block,impl) { blocks++; nir_foreach_instr(instr,block)
      if(instr->type==nir_instr_type_intrinsic && nir_instr_as_intrinsic(instr)->intrinsic==nir_intrinsic_barrier &&
         nir_intrinsic_execution_scope(nir_instr_as_intrinsic(instr))!=SCOPE_NONE) workgroup_barrier=true;
   }
   /* TCS mask execution keeps every participating patch lane at the same
    * record, including inactive/returned lanes. Compute block barriers retain
    * the stricter straight-line admission; TES has a varying outer domain loop.
    */
   if (workgroup_barrier &&
       (e->nir->info.stage == MESA_SHADER_TESS_EVAL ||
        (e->nir->info.stage != MESA_SHADER_TESS_CTRL && blocks != 1)))
      return NULL;
   unsigned *regs = calloc(impl->ssa_alloc, sizeof(*regs));
   unsigned *temps = calloc(impl->ssa_alloc, sizeof(*temps));
   if (!regs || !temps) { free(regs); free(temps); return NULL; }
   unsigned count = 0;
   nir_foreach_block(block, impl) nir_foreach_instr(instr, block) {
      nir_def *def = nir_instr_def(instr);
      if (!def) continue;
      if ((def->bit_size != 64 && def->bit_size != 32 && def->bit_size != 1) ||
          def->num_components > 4 || def->num_components * (def->bit_size == 64 ? 2 : 1) > IR_GENERIC_REGISTERS - count)
         goto fail;
      regs[def->index] = count;
      count += def->num_components * (def->bit_size == 64 ? 2 : 1);
   }
   nir_foreach_block(block, impl) nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_phi) continue;
      nir_def *def = nir_instr_def(instr);
      if (def->num_components * (def->bit_size == 64 ? 2 : 1) > IR_GENERIC_REGISTERS - count) goto fail;
      temps[def->index] = count;
      count += def->num_components * (def->bit_size == 64 ? 2 : 1);
   }
   struct util_dynarray code = UTIL_DYNARRAY_INIT;
   if (!ir_generic_cf(e, &impl->body, regs, temps, &code, 0, 0)) goto code_fail;
   struct ir_generic_shader *shader = calloc(1, sizeof(*shader) + code.size);
   if (!shader) goto code_fail;
   shader->instructions = util_dynarray_num_elements(&code, struct ir_generic_instruction);
   shader->registers = count;
   shader->reserved = e->resources.shared_size;
   shader->inputs = e->nir->info.inputs_read;
   shader->derivatives = e->derivatives;
   shader->broadcast = !!(e->nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_COLOR));
   shader->sample_mask = !!(e->nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK));
   memcpy(shader->code, code.data, code.size);
   util_dynarray_fini(&code);
   free(regs);
   free(temps);
   return shader;
code_fail:
   util_dynarray_fini(&code);
fail:
   free(regs);
   free(temps);
   return NULL;
}

char *
ir_nir_generic_source(char **error)
{
   struct ir_nir_emitter e = {.generic = true, .target = ir_target_conservative()};
   e.nir = nir_shader_create(NULL, MESA_SHADER_FRAGMENT, NULL);
   if (error) *error = NULL;
   ir_nir_printf(&e, "__device__ void ir_generic_wide(unsigned *regs, const ir_generic_instruction &ins) {\n"
                    "switch (ins.op) {\n");
   for (unsigned op = 0; op < nir_num_opcodes; op++) {
      nir_alu_instr *a = ir_generic_make_wide_alu(e.nir, op);
      if (!a || !ir_generic_wide_supported(e.nir,op,ir_generic_width(a))) continue;
      ir_nir_printf(&e, "case %u: {\n", IR_GENERIC_ALU+op);
      ir_nir_printf(&e, "%s s0[1];\n", a->def.bit_size == 64 ? "unsigned long long" : "unsigned");
      for (unsigned j=0;j<nir_op_infos[op].num_inputs;j++)
         ir_nir_printf(&e, "%s s%u[1] = {%s};\n", a->src[j].src.ssa->bit_size == 64 ? "unsigned long long" : "unsigned",j+1,
            a->src[j].src.ssa->bit_size == 64 ? "0ull" : "0u");
      for (unsigned j=0;j<nir_op_infos[op].num_inputs;j++) {
         ir_nir_printf(&e,"s%u[0] = regs[ins.src[%u]];\n",j+1,j);
         if(a->src[j].src.ssa->bit_size==64)
            ir_nir_printf(&e,"s%u[0] |= (unsigned long long)regs[ins.src[%u]+1] << 32;\n",j+1,j);
      }
      unsigned allowed = nir_op_infos[op].valid_fp_math_ctrl & (nir_fp_no_contract|nir_fp_no_reassoc);
      ir_nir_printf(&e,"switch(ins.imm[2]) {\n");
      for(unsigned flags=0;flags<(allowed?4:1);flags++) {
         a->fp_math_ctrl = ((flags&1)?nir_fp_no_contract:0)|((flags&2)?nir_fp_no_reassoc:0);
         ir_nir_printf(&e,"case %u: {\n",flags);ir_nir_emit_alu(&e,a);ir_nir_printf(&e,"break; }\n");
      }
      ir_nir_printf(&e,"} regs[ins.dst]=ins.imm[3] ? ((unsigned)s0[0]&1u) : (unsigned)s0[0];\n");
      if(a->def.bit_size==64) ir_nir_printf(&e,"regs[ins.dst+1]=(unsigned)(s0[0]>>32);\n");
      ir_nir_printf(&e,"break; }\n");
   }
   ir_nir_printf(&e,"} }\n");
   ir_nir_printf(&e, "__device__ bool ir_generic_eval(const float4 *inputs, float4 *outputs, "
                 "const unsigned char *const *ubos, const ir_shader_resources *resources, "
                 "ir_draw_id draw_id, bool helper, ir_sample_info sample = {}, "
                 "float4 *emitted=nullptr, unsigned *indices=nullptr, unsigned *streams=nullptr, "
                 "unsigned primitive_id=0, unsigned invocation_id=0, bool flatshade_first=false, const unsigned *input_indices=nullptr, uint3 group_id={}, uint3 group_count={}, const poly_tess_params *tess_params=nullptr, const poly_vertex_params *vertex_params=nullptr, unsigned patch_id=0, unsigned tess_patch_base=0, unsigned tess_index=0) {\n"
                 "const ir_generic_shader *shader = (const ir_generic_shader*)resources->generic_shader;\n"
                 "extern __shared__ __attribute__((aligned(16))) unsigned char ir_shared[];\n"
                 "ir_shader_buffer shared={0,shader->reserved,0};\n"
                 "shared.address=(unsigned long long)ir_shared;\n"
                 "unsigned regs[IR_GENERIC_REGISTERS] = {}; bool demoted = false;\n"
                 "bool active = true, alive = true; unsigned pred = ~0u, current = ~0u, sp = 0;\n"
                 "struct mask_entry { bool loop, parent, condition, live, iteration; };\n"
                 "mask_entry masks[IR_GENERIC_STACK];\n"
                 "for (unsigned pc = 0; pc < shader->instructions; pc++) {\n"
                 "const ir_generic_instruction &ins = shader->code[pc];\n"
                 "if (ins.op >= IR_GENERIC_CONTROL && ins.op < IR_GENERIC_IMAGE) {\n"
                 "switch (ins.op) {\n"
                 "case IR_GENERIC_BLOCK: if (active) { pred = current; current = ins.imm[0]; } break;\n"
                 "case IR_GENERIC_IF: masks[sp++] = {false,active,regs[ins.src[0]] != 0,false,false}; active &= masks[sp-1].condition; break;\n"
                 "case IR_GENERIC_ELSE: active = masks[sp-1].parent && !masks[sp-1].condition; break;\n"
                 "case IR_GENERIC_ENDIF: active = masks[--sp].parent; break;\n"
                 "case IR_GENERIC_LOOP: masks[sp++] = {true,active,false,active,active}; break;\n"
                 "case IR_GENERIC_BREAK: for (unsigned i=sp; i; i--) if (masks[i-1].loop) { if(active) masks[i-1].live=false; break; } active=false; break;\n"
                 "case IR_GENERIC_CONTINUE: for (unsigned i=sp; i; i--) if (masks[i-1].loop) { if(active) masks[i-1].iteration=false; break; } active=false; break;\n"
                 "case IR_GENERIC_ENDLOOP: { mask_entry &loop=masks[sp-1]; if (__ballot(loop.live && alive)) { loop.iteration=loop.live; active=loop.live; pc=ins.imm[0]-1; } else { active=loop.parent; sp--; } break; }\n"
                 "case IR_GENERIC_RETURN: if(active) alive=false; active=false; break;\n"
                 "case IR_GENERIC_PHI: if(active && pred==ins.imm[0]) regs[ins.dst]=regs[ins.src[0]]; break;\n"
                 "case IR_GENERIC_PHI_COMMIT: if(active) regs[ins.dst]=regs[ins.src[0]]; break;\n"
                 "default: return false; }\n"
                 "active &= alive; for (unsigned i=0;i<sp;i++) if(masks[i].loop) active &= masks[i].live && masks[i].iteration;\n"
                 "continue; }\n"
                 "if (ins.op >= IR_GENERIC_ALU && ins.op < IR_GENERIC_TEXTURE && ins.imm[1]) { if(active) ir_generic_wide(regs,ins); continue; }\n"
                 "bool image_op=ins.op>=IR_GENERIC_IMAGE;\n"
                 "bool texture_op = ins.op >= IR_GENERIC_TEXTURE && !image_op;\n"
                 /* All participating TCS lanes must reach the same wave barrier,
                  * even while inactive in the evaluator's software masks. */
                 "if (!active && ins.op != IR_GENERIC_TESS_SUBGROUP_BARRIER) { if(texture_op) pc += 2; continue; }\n"
                 "unsigned operand[16] = {};\n"
                 "if (texture_op) { for (unsigned r = 0; r < 2; r++) {\n"
                 "const ir_generic_instruction &data = shader->code[pc + 1 + r];\n"
                 "for (unsigned c = 0; c < 4; c++) { operand[8*r+c] = data.src[c]; operand[8*r+4+c] = data.imm[c]; } } }\n"
                 "unsigned s0[4], s1[4] = {}, s2[4] = {}, s3[3] = {}, s4[4] = {}, s5[3] = {}, s6[1], s7[1];\n"
                 "if (texture_op) { for (unsigned c = 0; c < 4; c++) s1[c] = regs[operand[c]];\n"
                 "s2[0] = regs[operand[4]]; for (unsigned c = 0; c < 3; c++) {\n"
                 "s3[c] = regs[operand[5+c]]; s4[c] = regs[operand[8+c]]; s5[c] = regs[operand[11+c]]; }\n"
                 "s6[0] = regs[operand[14]]; s7[0] = regs[operand[15]];\n"
                 "} else { s1[0] = regs[ins.src[0]]; s2[0] = regs[ins.src[1]]; s3[0] = regs[ins.src[2]]; s4[0] = regs[ins.src[3]];\n"
                 "if(image_op) {for(unsigned c=0;c<ins.imm[1];c++)s2[c]=regs[ins.src[1]+c];if(ins.imm[2]==0)for(unsigned c=0;c<4;c++)s4[c]=regs[ins.src[3]+c];} }\n"
                 "unsigned texture_index = ins.imm[0], sampler_index = ins.imm[1];\n"
                 "if (texture_op) { const ir_generic_instruction &indices = shader->code[pc+1];\n"
                 "if (indices.op != ~0u) texture_index += regs[indices.op];\n"
                 "if (indices.dst != ~0u) sampler_index += regs[indices.dst]; }\n"
                 "switch (ins.op) {\ncase IR_GENERIC_CONST: s0[0] = ins.imm[0]; break;\n");
   for (unsigned op = 0; op < nir_num_opcodes; op++) {
      if (!ir_generic_alu_supported(e.nir, op)) continue;
      ir_nir_printf(&e, "case %u: {\n", IR_GENERIC_ALU + op);
      nir_alu_instr *a = ir_generic_make_alu(e.nir, op);
      unsigned allowed = nir_op_infos[op].valid_fp_math_ctrl & (nir_fp_no_contract | nir_fp_no_reassoc);
      if (allowed) {
         ir_nir_printf(&e, "switch (ins.imm[2]) {\n");
         for (unsigned flags = 0; flags < 4; flags++) {
            a->fp_math_ctrl = ((flags & 1u) ? nir_fp_no_contract : 0) |
                             ((flags & 2u) ? nir_fp_no_reassoc : 0);
            ir_nir_printf(&e, "case %u: {\n", flags);
            ir_nir_emit_alu(&e, a);
            ir_nir_printf(&e, "break; }\n");
         }
         ir_nir_printf(&e, "}\n");
      } else {
         ir_nir_emit_alu(&e, a);
      }
      ir_nir_printf(&e, "break; }\n");
   }
   for (unsigned op = 0; op < nir_num_intrinsics; op++) {
      int generic = ir_generic_intrinsic(op);
      if (generic < 0 || op == nir_intrinsic_load_interpolated_input ||
          op == nir_intrinsic_load_ubo_vec4 || op == nir_intrinsic_load_barycentric_sample ||
          op == nir_intrinsic_load_barycentric_centroid || op == nir_intrinsic_load_helper_invocation ||
          op == nir_intrinsic_ddx_fine || op == nir_intrinsic_ddy_fine ||
          op == nir_intrinsic_set_vertex_and_primitive_count || op == nir_intrinsic_ssbo_atomic ||
          op == nir_intrinsic_ssbo_atomic_swap || op == nir_intrinsic_shared_atomic ||
          op == nir_intrinsic_shared_atomic_swap || op == nir_intrinsic_barrier) continue;
      nir_intrinsic_instr *in = nir_intrinsic_instr_create(e.nir, op);
      in->num_components = 1;
      nir_def_init(&in->instr, &in->def, 1, 32);
      in->def.index = 0;
      for (unsigned j = 0; j < nir_intrinsic_infos[op].num_srcs; j++) {
         nir_undef_instr *u = nir_undef_instr_create(e.nir, 1, 32);
         u->def.index = j + 1;
         in->src[j] = nir_src_for_ssa(&u->def);
      }
      if (op == nir_intrinsic_store_output) nir_intrinsic_set_write_mask(in, 1);
      if (generic >= IR_GENERIC_CS_LOAD && generic <= IR_GENERIC_CS_WORKGROUP_BARRIER) e.nir->info.stage = MESA_SHADER_COMPUTE;
      if (op == nir_intrinsic_store_ssbo || op == nir_intrinsic_store_shared) nir_intrinsic_set_write_mask(in,1);
      if (generic >= IR_GENERIC_CS_LOCAL_ID && generic <= IR_GENERIC_CS_BASE_GROUP) {
         in->num_components = 3; in->def.num_components = 3;
      }
      if (generic >= IR_GENERIC_GS_INPUT && generic <= IR_GENERIC_GS_COUNTER) e.nir->info.stage = MESA_SHADER_GEOMETRY;
      if (op == nir_intrinsic_emit_vertex_with_counter) e.nir->info.gs.output_primitive = MESA_PRIM_POINTS;
      ir_nir_printf(&e, "case %u: {\n", generic);
      if (op == nir_intrinsic_load_ubo)
         ir_nir_printf(&e, "unsigned long long generic_offset = ins.imm[2] ? "
                        "16ull * ((unsigned long long)s2[0] + ins.imm[0]) + ins.imm[1] : "
                        "(unsigned long long)s2[0] + ins.imm[1];\n");
      if (op == nir_intrinsic_load_ubo || op == nir_intrinsic_load_ssbo || op == nir_intrinsic_load_shared) {
         ir_nir_printf(&e, "if(ins.imm[3] == 2) { unsigned long long s0[1];\n");
         in->def.bit_size = 64;
         ir_nir_emit_intrinsic(&e, in);
         ir_nir_printf(&e, "regs[ins.dst]=(unsigned)s0[0]; regs[ins.dst+1]=(unsigned)(s0[0]>>32); continue; }\n");
         in->def.bit_size = 32;
      }
      if(op==nir_intrinsic_store_ssbo || op==nir_intrinsic_store_shared) {
         ir_nir_printf(&e,"if(ins.imm[3]==2) { unsigned long long s1[1] = {(unsigned long long)regs[ins.src[0]] | ((unsigned long long)regs[ins.src[0]+1]<<32)};\n");
         in->src[0].ssa->bit_size=64;ir_nir_emit_intrinsic(&e,in);in->src[0].ssa->bit_size=32;
         ir_nir_printf(&e,"continue; }\n");
      }
      ir_nir_emit_intrinsic(&e, in);
      ir_nir_printf(&e, "break; }\n");
      if (op == nir_intrinsic_emit_vertex_with_counter) {
         const unsigned modes[] = {MESA_PRIM_LINE_STRIP, MESA_PRIM_TRIANGLE_STRIP};
         for(unsigned j=0;j<2;j++) {
            e.nir->info.gs.output_primitive=modes[j];
            ir_nir_printf(&e,"case %u: {\n",j?IR_GENERIC_GS_EMIT_TRIANGLE:IR_GENERIC_GS_EMIT_LINE);
            ir_nir_emit_intrinsic(&e,in);ir_nir_printf(&e,"break; }\n");
         }
      }
      e.nir->info.stage=MESA_SHADER_FRAGMENT;
   }
   /* Reuse the specialized poly/global emitter, reconstructing two-word
    * pointers and scalar data locally rather than creating another frontend. */
   const nir_intrinsic_op tess_ops[]={nir_intrinsic_load_tess_param_buffer_poly,
      nir_intrinsic_load_vertex_param_buffer_poly,nir_intrinsic_load_vs_outputs_poly,
      nir_intrinsic_load_global,nir_intrinsic_load_global_constant,nir_intrinsic_store_global,
      nir_intrinsic_load_workgroup_id,nir_intrinsic_load_base_workgroup_id,nir_intrinsic_load_global_invocation_id,
      nir_intrinsic_barrier,nir_intrinsic_barrier};
   for(unsigned k=0;k<ARRAY_SIZE(tess_ops);k++) {
      unsigned op=tess_ops[k]; e.nir->info.stage=k==8?MESA_SHADER_TESS_EVAL:MESA_SHADER_TESS_CTRL;
      nir_intrinsic_instr *in=nir_intrinsic_instr_create(e.nir,op);
      in->num_components=1;nir_def_init(&in->instr,&in->def,1,32);in->def.index=0;
      for(unsigned j=0;j<nir_intrinsic_infos[op].num_srcs;j++) {
         nir_undef_instr *u=nir_undef_instr_create(e.nir,1,32);u->def.index=j+1;in->src[j]=nir_src_for_ssa(&u->def);
      }
      if(k>=6 && k<=8) in->def.num_components=3;
      if(k>=9) {nir_intrinsic_set_execution_scope(in,k==10?SCOPE_SUBGROUP:SCOPE_NONE);nir_intrinsic_set_memory_scope(in,SCOPE_SUBGROUP);}
      ir_nir_printf(&e,"case %u: {\n",IR_GENERIC_TESS_PARAM+k);
      if(k<=2) {
         in->def.bit_size=64;ir_nir_printf(&e,"unsigned long long s0[1];\n");ir_nir_emit_intrinsic(&e,in);
         ir_nir_printf(&e,"regs[ins.dst]=(unsigned)s0[0];regs[ins.dst+1]=(unsigned)(s0[0]>>32);continue;\n");
      } else if(k<=5) {
         bool store=k==5;unsigned address=store?1:0;in->src[address].ssa->bit_size=64;
         ir_nir_printf(&e,"unsigned long long s%u[1]={(unsigned long long)regs[ins.src[%u]] | ((unsigned long long)regs[ins.src[%u]+1]<<32)};\n",address+1,address,address);
         ir_nir_printf(&e,"if(ins.imm[3]==2) {\n");
         if(store) {in->src[0].ssa->bit_size=64;nir_intrinsic_set_write_mask(in,1);ir_nir_printf(&e,"unsigned long long s1[1]={(unsigned long long)regs[ins.src[0]] | ((unsigned long long)regs[ins.src[0]+1]<<32)};\n");}
         else {in->def.bit_size=64;ir_nir_printf(&e,"unsigned long long s0[1];\n");}
         ir_nir_emit_intrinsic(&e,in);
         if(!store) ir_nir_printf(&e,"regs[ins.dst]=(unsigned)s0[0];regs[ins.dst+1]=(unsigned)(s0[0]>>32);\n");
         ir_nir_printf(&e,"continue; }\n");in->def.bit_size=32;if(store)in->src[0].ssa->bit_size=32;
         ir_nir_emit_intrinsic(&e,in);if(store)ir_nir_printf(&e,"continue;\n");
      } else {ir_nir_emit_intrinsic(&e,in);if(k>=9)ir_nir_printf(&e,"continue;\n");}
      ir_nir_printf(&e,"break; }\n");
   }
   e.nir->info.stage=MESA_SHADER_COMPUTE;
   for(unsigned scope=0;scope<2;scope++) {
      nir_intrinsic_instr *in=nir_intrinsic_instr_create(e.nir,nir_intrinsic_barrier);
      nir_intrinsic_set_execution_scope(in,scope?SCOPE_WORKGROUP:SCOPE_NONE);
      nir_intrinsic_set_memory_scope(in,SCOPE_DEVICE);
      ir_nir_printf(&e,"case %u: {\n",scope?IR_GENERIC_CS_WORKGROUP_BARRIER:IR_GENERIC_CS_MEMORY_BARRIER);
      ir_nir_emit_intrinsic(&e,in);ir_nir_printf(&e,"break; }\n");
   }
   e.nir->info.stage=MESA_SHADER_COMPUTE;
   const nir_atomic_op atomic_ops[] = {nir_atomic_op_iadd,nir_atomic_op_imin,nir_atomic_op_imax,
      nir_atomic_op_umin,nir_atomic_op_umax,nir_atomic_op_iand,nir_atomic_op_ior,nir_atomic_op_ixor,
      nir_atomic_op_xchg,nir_atomic_op_cmpxchg};
   for(unsigned shared_kind=0;shared_kind<2;shared_kind++)
   for(unsigned j=0;j<ARRAY_SIZE(atomic_ops);j++) {
      nir_intrinsic_instr *in=nir_intrinsic_instr_create(e.nir,shared_kind?(atomic_ops[j]==nir_atomic_op_cmpxchg?nir_intrinsic_shared_atomic_swap:nir_intrinsic_shared_atomic):(atomic_ops[j]==nir_atomic_op_cmpxchg?nir_intrinsic_ssbo_atomic_swap:nir_intrinsic_ssbo_atomic));
      in->num_components=1;nir_def_init(&in->instr,&in->def,1,32);in->def.index=0;
      nir_intrinsic_set_atomic_op(in,atomic_ops[j]);
      for(unsigned k=0;k<nir_intrinsic_infos[in->intrinsic].num_srcs;k++) {
         nir_undef_instr *u=nir_undef_instr_create(e.nir,1,32);u->def.index=k+1;in->src[k]=nir_src_for_ssa(&u->def);
      }
      ir_nir_printf(&e,"case %u: {\n",(shared_kind?IR_GENERIC_CS_SHARED_ATOMIC:IR_GENERIC_CS_ATOMIC)+atomic_ops[j]);
      ir_nir_emit_intrinsic(&e,in);
      ir_nir_printf(&e,"break; }\n");
   }
   e.nir->info.stage=MESA_SHADER_FRAGMENT;
   static const nir_texop texture_ops[] = {
      nir_texop_tex, nir_texop_txb, nir_texop_txl, nir_texop_txd, nir_texop_txf,
      nir_texop_txs, nir_texop_query_levels, nir_texop_lod, nir_texop_tg4, nir_texop_txf_ms, nir_texop_texture_samples,
   };
   static const enum glsl_sampler_dim dimensions[] = {
      GLSL_SAMPLER_DIM_1D, GLSL_SAMPLER_DIM_2D, GLSL_SAMPLER_DIM_3D, GLSL_SAMPLER_DIM_CUBE,
      GLSL_SAMPLER_DIM_BUF, GLSL_SAMPLER_DIM_MS,
   };
   for (unsigned d = 0; d < ARRAY_SIZE(dimensions); d++)
   for (unsigned array = 0; array < 2; array++)
   for (unsigned offset = 0; offset < 2; offset++)
   for (unsigned shadow = 0; shadow < 2; shadow++)
   for (unsigned j = 0; j < ARRAY_SIZE(texture_ops); j++) {
      if (!ir_generic_texture_shape(texture_ops[j], dimensions[d], array, offset, shadow)) continue;
      ir_nir_printf(&e, "case %u: {\n",
                    ir_generic_texture_key(texture_ops[j], dimensions[d], array, offset, shadow));
      ir_nir_emit_texture_static(&e, ir_generic_make_texture(e.nir, texture_ops[j], dimensions[d], array, offset, shadow));
      ir_nir_printf(&e, "break; }\n");
   }
   e.nir->info.stage=MESA_SHADER_COMPUTE;
   const enum glsl_sampler_dim image_dims[]={GLSL_SAMPLER_DIM_1D,GLSL_SAMPLER_DIM_2D,GLSL_SAMPLER_DIM_3D,GLSL_SAMPLER_DIM_CUBE,GLSL_SAMPLER_DIM_BUF,GLSL_SAMPLER_DIM_RECT,GLSL_SAMPLER_DIM_MS};
   const nir_intrinsic_op image_ops[]={nir_intrinsic_image_load,nir_intrinsic_image_store,nir_intrinsic_image_size,nir_intrinsic_image_samples};
   for(unsigned d=0;d<ARRAY_SIZE(image_dims);d++)for(unsigned a=0;a<2;a++)for(unsigned j=0;j<ARRAY_SIZE(image_ops);j++) {
      if(a&&(image_dims[d]==GLSL_SAMPLER_DIM_3D||image_dims[d]==GLSL_SAMPLER_DIM_BUF||image_dims[d]==GLSL_SAMPLER_DIM_RECT))continue;
      nir_intrinsic_instr *in=ir_generic_make_image(e.nir,image_ops[j],image_dims[d],a);
      ir_nir_printf(&e,"case %u: {\n",IR_GENERIC_IMAGE+image_ops[j]+((unsigned)image_dims[d]<<10)+(a<<14));
      ir_nir_emit_intrinsic(&e,in);ir_nir_printf(&e,"break; }\n");
   }
   e.nir->info.stage=MESA_SHADER_FRAGMENT;
   ir_nir_printf(&e, "default: return false; }\n"
                    "if (!(image_op && ins.imm[2]==0) && !(ins.op >= IR_GENERIC_GS_EMIT_POINT && ins.op <= IR_GENERIC_GS_EMIT_TRIANGLE) && "
                    "ins.op != IR_GENERIC_CS_SHARED_STORE && ins.op != IR_GENERIC_CS_MEMORY_BARRIER && ins.op != IR_GENERIC_CS_WORKGROUP_BARRIER && ins.op != IR_GENERIC_CS_STORE && ins.op != IR_GENERIC_GS_COUNTER && ins.op != IR_GENERIC_OUTPUT_STORE && ins.op != IR_GENERIC_DEMOTE && "
                    "ins.op != IR_GENERIC_DEMOTE_IF) "
                    "for (unsigned c = 0; c < ((texture_op||image_op) ? ins.imm[2] : 1u); c++) "
                    "regs[ins.dst + c] = !texture_op && ins.imm[3] ? (s0[c] & 1u) : s0[c];\n"
                    "if (texture_op) pc += 2;\n"
                    "} return !demoted; }\n");
      ir_nir_printf(&e,"__device__ bool ir_generic_cs(const float4 *input,float4 *output,const unsigned char *const *ubos,const ir_shader_resources *resources,ir_draw_id ids,bool helper,uint3 group_id,uint3 group_count) { return ir_generic_eval(input,output,ubos,resources,ids,helper,ir_sample_info{},nullptr,nullptr,nullptr,0,0,false,nullptr,group_id,group_count); }\n");
   ir_nir_emit_compute_kernel(&e,"ir_generic_cs","ir_generic_cs");
   ralloc_free(e.nir);
   if (e.failed) {
      free(e.text);
      if (error) *error = e.error; else free(e.error);
      return NULL;
   }
   return e.text;
}
