/* Emit the supported NIR subset as HIP device functions. */
#include "ir_nir.h"
#include "ir_texture.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/glsl_types.h"
#include "util/ralloc.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

struct ir_nir_emitter {
   char *text;
   size_t len, capacity;
   char *error;
   bool failed;
   bool derivatives;
   nir_shader *nir;
   struct ir_nir_resources resources;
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

static void
ir_nir_source(char *dst, size_t size, nir_src src, unsigned component,
              char type)
{
   unsigned id = src.ssa->index;
   if (src.ssa->bit_size == 64 && type == 'f')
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
      if (a->def.bit_size != 32) {
         ir_nir_fail(e, "%s requires 32-bit operands", info->name);
         return true;
      }
      for (unsigned j = 0; j < info->num_inputs; j++) {
         if (a->src[j].src.ssa->bit_size != 32) {
            ir_nir_fail(e, "%s requires 32-bit operands", info->name);
            return true;
         }
      }
      for (unsigned c = 0; c < a->def.num_components; c++) {
         ir_nir_printf(e, "{\n");
         for (unsigned j = 0; j < info->num_inputs; j++) {
            char src[160];
            ir_nir_source(src, sizeof(src), a->src[j].src,
                          a->src[j].swizzle[c], 'u');
            ir_nir_printf(e, "unsigned %c = %s;\n", "xyzw"[j], src);
         }
         ir_nir_printf(e, "s%u[%u] = %s;\n}\n", a->def.index, c,
                       expressions[i].format);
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

   if (size != 64 && ir_nir_emit_integer(e, a))
      return;

   if (size != 64 && size != 32 && size != 1) {
      ir_nir_fail(e, "ALU %s: unsupported %u-bit result", op, size);
      return;
   }
   for (unsigned j = 0; j < info->num_inputs; j++) {
      unsigned bits = a->src[j].src.ssa->bit_size;
      if (bits != 64 && bits != 32 && bits != 1) {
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
                                    "__float_as_uint(value)");
         continue;
      } else if (a->op == nir_op_pack_64_2x32_split) {
         snprintf(expr, sizeof(expr), "((unsigned long long)%s | ((unsigned long long)%s << 32))", v[0], v[1]);
         float_result = false;
      } else if (a->op == nir_op_unpack_64_2x32_split_x ||
                 a->op == nir_op_unpack_64_2x32_split_y) {
         snprintf(expr, sizeof(expr), "(%s >> %u)", v[0],
                  a->op == nir_op_unpack_64_2x32_split_y ? 32 : 0);
         float_result = false;
      } else if (a->op == nir_op_imul_2x32_64 || a->op == nir_op_umul_2x32_64) {
         snprintf(expr, sizeof(expr), a->op == nir_op_imul_2x32_64 ?
                  "((long long)%s * (long long)%s)" :
                  "((unsigned long long)%s * (unsigned long long)%s)", v[0], v[1]);
      } else if (a->op == nir_op_f2f64 || a->op == nir_op_i2f64 || a->op == nir_op_u2f64) {
         snprintf(expr, sizeof(expr), "((double)%s)", v[0]);
      } else if (a->op == nir_op_f2f32) {
         snprintf(expr, sizeof(expr), "((float)%s)", v[0]);
      } else if (a->op == nir_op_f2i64) {
         snprintf(expr, sizeof(expr), "((long long)%s)", v[0]);
      } else if (a->op == nir_op_f2u64) {
         snprintf(expr, sizeof(expr), "((unsigned long long)%s)", v[0]);
      } else if (a->op == nir_op_i2i64 || a->op == nir_op_u2u64 ||
                 a->op == nir_op_i2i32 || a->op == nir_op_u2u32) {
         snprintf(expr, sizeof(expr), "%s", v[0]);
      } else if (a->op == nir_op_b2f64 || a->op == nir_op_b2i64) {
         snprintf(expr, sizeof(expr), "(%s ? 1 : 0)", v[0]);
      } else if (a->op == nir_op_usub_sat && size == 64) {
         ir_nir_source(v[0], sizeof(v[0]), a->src[0].src, a->src[0].swizzle[c], 'u');
         ir_nir_source(v[1], sizeof(v[1]), a->src[1].src, a->src[1].swizzle[c], 'u');
         snprintf(expr, sizeof(expr), "(%s < %s ? 0ull : %s - %s)", v[0], v[1], v[0], v[1]);
      } else if (a->op == nir_op_ishr && size == 64) {
         snprintf(expr, sizeof(expr), "(%s >> (%s & 63u))", v[0], v[1]);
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
         snprintf(expr, sizeof(expr),
                  ir_nir_op_is(op, "ishl") || ir_nir_op_is(op, "ushr")
                      ? (size == 64 ? "(%s %s (%s & 63u))" : "(%s %s (%s & 31u))")
                      : "(%s %s %s)",
                  v[0], symbol, v[1]);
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
                    float_result ? (size == 64 ? "(unsigned long long)__double_as_longlong(" : "__float_as_uint(") :
                                   (size == 64 ? "(unsigned long long)(" : "(unsigned)("), expr);
      if (size == 1)
         ir_nir_printf(e, "s%u[%u] &= 1u;\n", a->def.index, c);
      if (no_contract || no_reassoc)
         ir_nir_printf(e, "}\n");
   }
}

static void
ir_nir_emit_intrinsic(struct ir_nir_emitter *e, nir_intrinsic_instr *in)
{
   const char *op = nir_intrinsic_infos[in->intrinsic].name;
   char x[128], y[128];
   unsigned id = in->def.index, n = in->def.num_components;
   switch (in->intrinsic) {
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input:
   case nir_intrinsic_load_output: {
      unsigned slot = nir_intrinsic_io_semantics(in).location;
      unsigned component = nir_intrinsic_component(in);
      unsigned index =
          in->intrinsic == nir_intrinsic_load_interpolated_input ? 1 : 0;
      ir_nir_source(x, sizeof(x), in->src[index], 0, 'u');
      if (slot >= 64 || component + n > 4) {
         ir_nir_fail(e, "unsupported IO location/component");
         return;
      }
      ir_nir_printf(e, "{ unsigned offset = %s;\n", x);
      for (unsigned c = 0; c < n; c++)
         ir_nir_printf(e,
                       "s%u[%u] = offset < %u ? __float_as_uint(((const "
                       "float*)%s)[4u*(%u+offset)+%u]) : 0u;\n",
                       id, c, 64 - slot,
                       in->intrinsic == nir_intrinsic_load_output ? "outputs"
                                                                  : "inputs",
                       slot, component + c);
      ir_nir_printf(e, "}\n");
      return;
   }
   case nir_intrinsic_store_output: {
      unsigned slot = nir_intrinsic_io_semantics(in).location,
               component = nir_intrinsic_component(in);
      ir_nir_source(y, sizeof(y), in->src[1], 0, 'u');
      if (slot >= 64 || component + in->num_components > 4) {
         ir_nir_fail(e, "unsupported output location/component");
         return;
      }
      ir_nir_printf(e, "{ unsigned offset = %s; if (offset < %u) {\n",
                    y, 64 - slot);
      for (unsigned c = 0; c < in->num_components; c++)
         if (nir_intrinsic_write_mask(in) & (1u << c)) {
            ir_nir_source(x, sizeof(x), in->src[0], c, 'f');
            ir_nir_printf(e, "((float*)outputs)[4u*(%u+offset)+%u] = %s;\n", slot,
                          component + c, x);
         }
      ir_nir_printf(e, "}}\n");
      return;
   }
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ubo_vec4:
      ir_nir_source(x, sizeof(x), in->src[0], 0, 'u');
      ir_nir_source(y, sizeof(y), in->src[1], 0, 'u');
      if (in->def.bit_size != 32) {
         ir_nir_fail(e, "only 32-bit UBO loads supported");
         return;
      }
      for (unsigned c = 0; c < n; c++) {
         if (in->intrinsic == nir_intrinsic_load_ubo)
            ir_nir_printf(
                e, "s%u[%u] = *(const unsigned*)(ubos[%s] + %s + %u);\n", id,
                c, x, y, c * 4);
         else
            ir_nir_printf(e,
                          "s%u[%u] = *(const unsigned*)(ubos[%s] + "
                          "16u*(%s+%u) + %u);\n",
                          id, c, x, y, nir_intrinsic_base(in),
                          4 * (nir_intrinsic_component(in) + c));
      }
      return;
   case nir_intrinsic_load_vertex_id:
      ir_nir_printf(e, "s%u[0] = draw_id.vertex;\n", id);
      return;
   case nir_intrinsic_load_vertex_id_zero_base:
      ir_nir_printf(e, "s%u[0] = draw_id.vertex_zero_base;\n", id);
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
         ir_nir_printf(e, "s%u[%u] = __float_as_uint(inputs[%u].%c);\n",
                       id, c, VARYING_SLOT_PNTC, "xy"[c]);
      return;
   case nir_intrinsic_load_front_face:
      ir_nir_printf(e, "s%u[0] = __float_as_uint(inputs[%u].x)%s;\n", id,
                    VARYING_SLOT_FACE, in->def.bit_size == 1 ? " & 1u" : "");
      return;
   case nir_intrinsic_load_barycentric_pixel:
      /* The caller interpolates pixel-center inputs before invoking the
       * shader. */
      for (unsigned c = 0; c < n; c++)
         ir_nir_printf(e, "s%u[%u] = 0u;\n", id, c);
      return;
   case nir_intrinsic_load_barycentric_centroid:
      for (unsigned c = 0; c < n; c++)
         ir_nir_printf(e, "s%u[%u] = 0u;\n", id, c);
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
            "{ unsigned lane = threadIdx.x & 63u; float v = %s; "
            "float other = __shfl_xor(v, %u, 64); "
            "float d = (lane & %u) ? v - other : other - v;\n",
            x, mask, mask);
         if (coarse)
            ir_nir_printf(e, "d = __shfl(d, lane & ~17u, 64);\n");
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
   case nir_intrinsic_terminate:
      if (!e->derivatives) {
         ir_nir_printf(e, "if (!resources || !resources->needs_texture_gradients) "
                          "return false;\ndemoted = true;\n");
         return;
      }
      FALLTHROUGH;
   case nir_intrinsic_demote:
      ir_nir_printf(e, "demoted = true;\n");
      return;
   case nir_intrinsic_terminate_if:
      if (!e->derivatives) {
         ir_nir_source(x, sizeof(x), in->src[0], 0, 'u');
         ir_nir_printf(e, "if (%s) { if (!resources || !resources->needs_texture_gradients) "
                          "return false; demoted = true; }\n", x);
         return;
      }
      FALLTHROUGH;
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
   bool fetch = tex->op == nir_texop_txf_ms;
   bool size = tex->op == nir_texop_txs;
   bool samples = tex->op == nir_texop_texture_samples;
   if (e->nir->info.stage != MESA_SHADER_FRAGMENT ||
       (!fetch && !size && !samples) || tex->is_array || tex->is_shadow ||
       tex->is_sparse || tex->embedded_sampler ||
       tex->texture_index >= IR_MAX_SAMPLERS || tex->def.bit_size != 32 ||
       tex->def.num_components != (fetch ? 4 : size ? 2 : 1) ||
       (fetch ? tex->dest_type != nir_type_float32 :
                tex->dest_type != nir_type_int32 && tex->dest_type != nir_type_uint32) ||
       (fetch && tex->coord_components != 2)) {
      ir_nir_fail(e, "unsupported multisample texture operation %u", tex->op);
      return;
   }

   int coord = -1, sample = -1;
   for (unsigned i = 0; i < tex->num_srcs; i++) {
      /* TGSI TXQ supplies a constant zero LOD even for multisample size. */
      if (size && tex->src[i].src_type == nir_tex_src_lod &&
          tex->src[i].src.ssa->bit_size == 32 &&
          tex->src[i].src.ssa->num_components == 1 &&
          nir_src_is_const(tex->src[i].src) && nir_src_as_uint(tex->src[i].src) == 0)
         continue;
      int *index = NULL;
      unsigned components = 1;
      if (fetch && tex->src[i].src_type == nir_tex_src_coord) {
         index = &coord;
         components = 2;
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

   e->resources.textures |= 1u << tex->texture_index;
   if (fetch) {
      char x[160], y[160], index[160];
      ir_nir_source(x, sizeof(x), tex->src[coord].src, 0, 'i');
      ir_nir_source(y, sizeof(y), tex->src[coord].src, 1, 'i');
      ir_nir_source(index, sizeof(index), tex->src[sample].src, 0, 'i');
      ir_nir_printf(e, "{ float4 texel = ir_texel_fetch_ms(resources->textures[%u], "
                       "%s, %s, %s);\n", tex->texture_index, x, y, index);
      for (unsigned c = 0; c < 4; c++)
         ir_nir_printf(e, "s%u[%u] = __float_as_uint(texel.%c);\n",
                       tex->def.index, c, "xyzw"[c]);
      ir_nir_printf(e, "}\n");
   } else if (size) {
      for (unsigned c = 0; c < 2; c++)
         ir_nir_printf(e, "s%u[%u] = resources->textures[%u].levels[0].%s;\n",
                       tex->def.index, c, tex->texture_index, c ? "height" : "width");
   } else {
      ir_nir_printf(e, "s%u[0] = resources->textures[%u].sample_count;\n",
                    tex->def.index, tex->texture_index);
   }
}

static void
ir_nir_emit_texture(struct ir_nir_emitter *e, nir_tex_instr *tex)
{
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_MS) {
      ir_nir_emit_texture_ms(e, tex);
      return;
   }
   bool implicit = tex->op == nir_texop_tex || tex->op == nir_texop_txb;
   bool fetch = tex->op == nir_texop_txf;
   bool size_query = tex->op == nir_texop_txs;
   bool sampler = !fetch && !size_query;
   unsigned dimension = tex->sampler_dim == GLSL_SAMPLER_DIM_1D ? 1 :
                        tex->sampler_dim == GLSL_SAMPLER_DIM_3D ? 3 : 2;
   bool cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   unsigned coordinates = cube ? 3 : dimension + tex->is_array;
   if (e->nir->info.stage != MESA_SHADER_FRAGMENT ||
       (!implicit && tex->op != nir_texop_txl && tex->op != nir_texop_txd &&
        !fetch && !size_query) ||
       (tex->sampler_dim != GLSL_SAMPLER_DIM_1D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_3D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_RECT && !cube) ||
       (cube && fetch) ||
       (tex->is_array && tex->sampler_dim != GLSL_SAMPLER_DIM_2D) ||
       (tex->sampler_dim == GLSL_SAMPLER_DIM_RECT &&
        (tex->op == nir_texop_txb || tex->op == nir_texop_txl ||
         tex->op == nir_texop_txf || tex->op == nir_texop_txs)) ||
       (tex->is_shadow && (!sampler || dimension == 3)) || tex->is_sparse || tex->embedded_sampler ||
       tex->dest_type != (size_query ? nir_type_int32 : nir_type_float32) ||
       tex->def.num_components != (size_query ? (cube ? 2 : coordinates) :
                                  tex->is_shadow && tex->is_new_style_shadow ? 1 : 4) ||
       tex->def.bit_size != 32 || (!size_query && tex->coord_components != coordinates) ||
       tex->texture_index >= IR_MAX_SAMPLERS ||
       (sampler && tex->sampler_index >= IR_MAX_SAMPLERS)) {
      ir_nir_fail(e, "unsupported texture operation %u", tex->op);
      return;
   }

   int coord = -1, lod = -1, dx = -1, dy = -1, comparator = -1;
   for (unsigned i = 0; i < tex->num_srcs; i++) {
      int *index = NULL;
      unsigned components = 1;
      switch (tex->src[i].src_type) {
      case nir_tex_src_coord:
         if (!size_query)
            index = &coord;
         components = coordinates;
         break;
      case nir_tex_src_comparator:
         if (tex->is_shadow)
            index = &comparator;
         break;
      case nir_tex_src_bias:
         if (tex->op == nir_texop_txb)
            index = &lod;
         break;
      case nir_tex_src_lod:
         if (tex->op == nir_texop_txl || fetch || size_query)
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
   if ((tex->is_shadow && comparator < 0) || (!size_query && coord < 0) ||
       ((tex->op == nir_texop_txb || tex->op == nir_texop_txl || fetch || size_query) &&
        lod < 0) ||
       (tex->op == nir_texop_txd && (dx < 0 || dy < 0))) {
      ir_nir_fail(e, "missing texture source");
      return;
   }

   e->resources.textures |= 1u << tex->texture_index;
   if (size_query) {
      char level[160];
      ir_nir_source(level, sizeof(level), tex->src[lod].src, 0, 'i');
      ir_nir_printf(e, "{ int lod = %s; const ir_texture &texture = "
                       "resources->textures[%u];\n", level, tex->texture_index);
      for (unsigned c = 0; c < dimension; c++)
         ir_nir_printf(e, "s%u[%u] = lod >= 0 && (unsigned)lod <= texture.last_level ? "
                          "texture.levels[lod].%s : 0u;\n",
                       tex->def.index, c, c == 0 ? "width" : c == 1 ? "height" : "depth");
      if (tex->is_array)
         ir_nir_printf(e, "s%u[%u] = texture.layers;\n", tex->def.index, dimension);
      ir_nir_printf(e, "}\n");
      return;
   }

   if (cube) {
      char position[3][160], level[160] = "0.0f", reference[160] = "0.0f";
      for (unsigned c = 0; c < 3; c++)
         ir_nir_source(position[c], sizeof(position[c]), tex->src[coord].src, c, 'f');
      if (lod >= 0)
         ir_nir_source(level, sizeof(level), tex->src[lod].src, 0, 'f');
      if (comparator >= 0)
         ir_nir_source(reference, sizeof(reference), tex->src[comparator].src, 0, 'f');
      e->resources.samplers |= 1u << tex->sampler_index;
      e->resources.cube_samplers |= 1u << tex->sampler_index;
      if (implicit)
         e->resources.implicit_samplers |= 1u << tex->sampler_index;
      ir_nir_printf(e, "{ float3 direction = make_float3(%s, %s, %s);\n"
                       "unsigned face = ir_cube_face(direction);\n"
                       "float2 uv = ir_cube_project(direction, face);\n"
                       "float lod = %s;\n", position[0], position[1], position[2], level);
      if (implicit) {
         ir_nir_printf(e,
            "if (resources->needs_texture_gradients & (1u << %u)) {\n"
            "unsigned lane = threadIdx.x & 63u;\n"
            "float3 dx, dy;\n", tex->sampler_index);
         for (unsigned c = 0; c < 3; c++) {
            char v = "xyz"[c];
            ir_nir_printf(e,
               "{ float v = direction.%c; float x = __shfl_xor(v, 1, 64); "
               "float y = __shfl_xor(v, 16, 64);\n"
               "dx.%c = (lane & 1u) ? v - x : x - v; "
               "dy.%c = (lane & 16u) ? v - y : y - v; }\n", v, v, v);
         }
         ir_nir_printf(e, "lod += ir_cube_lod(resources->textures[%u], "
                          "resources->samplers[%u], direction, dx, dy, face); }\n",
                       tex->texture_index, tex->sampler_index);
      } else if (tex->op == nir_texop_txd) {
         char gradient[6][160];
         for (unsigned c = 0; c < 3; c++) {
            ir_nir_source(gradient[c], sizeof(gradient[c]), tex->src[dx].src, c, 'f');
            ir_nir_source(gradient[c + 3], sizeof(gradient[c + 3]), tex->src[dy].src, c, 'f');
         }
         ir_nir_printf(e, "lod = ir_cube_lod(resources->textures[%u], "
                          "resources->samplers[%u], direction, "
                          "make_float3(%s, %s, %s), make_float3(%s, %s, %s), face);\n",
                       tex->texture_index, tex->sampler_index,
                       gradient[0], gradient[1], gradient[2],
                       gradient[3], gradient[4], gradient[5]);
      }
      ir_nir_printf(e, "float4 texel = ir_sample_2d(resources, %u, %u, uv.x, uv.y, "
                       "(float)face, lod, %s, %s, %s);\n",
                    tex->texture_index, tex->sampler_index,
                    tex->is_shadow ? "true" : "false",
                    tex->is_shadow && tex->is_new_style_shadow ? "true" : "false", reference);
      for (unsigned c = 0; c < tex->def.num_components; c++)
         ir_nir_printf(e, "s%u[%u] = __float_as_uint(texel.%c);\n",
                       tex->def.index, c, "xyzw"[c]);
      ir_nir_printf(e, "}\n");
      return;
   }

   char s[160], t[160] = "0.5f", layer[160] = "0", level[160] = "0.0f";
   if (fetch) {
      ir_nir_source(s, sizeof(s), tex->src[coord].src, 0, 'i');
      strcpy(t, "0");
      if (dimension >= 2)
         ir_nir_source(t, sizeof(t), tex->src[coord].src, 1, 'i');
      if (tex->is_array || dimension == 3)
         ir_nir_source(layer, sizeof(layer), tex->src[coord].src,
                       dimension == 3 ? 2 : dimension, 'i');
      ir_nir_source(level, sizeof(level), tex->src[lod].src, 0, 'i');
      ir_nir_printf(e, "{ float4 texel = ir_texel_fetch_2d(resources->textures[%u], "
                       "%s, %s, %s, %s);\n", tex->texture_index, s, t, layer, level);
      for (unsigned c = 0; c < 4; c++)
         ir_nir_printf(e, "s%u[%u] = __float_as_uint(texel.%c);\n",
                       tex->def.index, c, "xyzw"[c]);
      ir_nir_printf(e, "}\n");
      return;
   }
   ir_nir_source(s, sizeof(s), tex->src[coord].src, 0, 'f');
   if (dimension >= 2)
      ir_nir_source(t, sizeof(t), tex->src[coord].src, 1, 'f');
   if (tex->is_array || dimension == 3)
      ir_nir_source(layer, sizeof(layer), tex->src[coord].src,
                    dimension == 3 ? 2 : dimension, 'f');
   if (lod >= 0)
      ir_nir_source(level, sizeof(level), tex->src[lod].src, 0, 'f');
   e->resources.samplers |= 1u << tex->sampler_index;
   if (dimension == 3)
      e->resources.volume_samplers |= 1u << tex->sampler_index;
   if (implicit)
      e->resources.implicit_samplers |= 1u << tex->sampler_index;
   ir_nir_printf(e, "{ float s = %s, t = %s, r = %s, lod = %s;\n", s, t, layer, level);
   if (implicit) {
      ir_nir_printf(e,
         "if (resources->needs_texture_gradients & (1u << %u)) {\n"
         "unsigned base = (threadIdx.x & 63u) & ~17u;\n"
         "float s0 = __shfl(s, base, 64), t0 = __shfl(t, base, 64);\n"
         "float dsdx = __shfl(s, base | 1u, 64) - s0;\n"
         "float dtdx = __shfl(t, base | 1u, 64) - t0;\n"
         "float dsdy = __shfl(s, base | 16u, 64) - s0;\n"
         "float dtdy = __shfl(t, base | 16u, 64) - t0;\n"
         "float r0 = __shfl(r, base, 64);\n"
         "float drdx = __shfl(r, base | 1u, 64) - r0;\n"
         "float drdy = __shfl(r, base | 16u, 64) - r0;\n"
         "lod += ir_texture_lod(resources->textures[%u], resources->samplers[%u], dsdx, dtdx, dsdy, dtdy, drdx, drdy);\n"
         "}\n", tex->sampler_index, tex->texture_index, tex->sampler_index);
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
      ir_nir_printf(e, "lod = ir_texture_lod(resources->textures[%u], resources->samplers[%u], %s, %s, %s, %s, %s, %s);\n",
                    tex->texture_index, tex->sampler_index, gradient[0], gradient[1],
                    gradient[2], gradient[3], gradient[4], gradient[5]);
   }
   char reference[160] = "0.0f";
   if (comparator >= 0)
      ir_nir_source(reference, sizeof(reference), tex->src[comparator].src, 0, 'f');
   ir_nir_printf(e, "float4 texel = ir_sample_2d(resources, %u, %u, s, t, %s, lod, %s, %s, %s);\n",
                 tex->texture_index, tex->sampler_index, layer,
                 tex->is_shadow ? "true" : "false",
                 tex->is_shadow && tex->is_new_style_shadow ? "true" : "false",
                 reference);
   for (unsigned c = 0; c < tex->def.num_components; c++)
      ir_nir_printf(e, "s%u[%u] = __float_as_uint(texel.%c);\n",
                    tex->def.index, c, "xyzw"[c]);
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
      for (unsigned i = 0; i < c->def.num_components; i++)
         ir_nir_printf(e, "s%u[%u] = 0x%08xu;\n", c->def.index, i,
                       c->value[i].u32);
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
          jump->type != nir_jump_return)
         ir_nir_fail(e, "unsupported NIR jump type %u", jump->type);
      break;
   }
   default:
      ir_nir_fail(e, "unsupported NIR instruction type %u", instr->type);
      break;
   }
}

static void
ir_nir_emit_branch(struct ir_nir_emitter *e, nir_block *block,
                   nir_block *dest)
{
   ir_nir_printf(e, "pred = %u; goto b%u;\n", block->index, dest->index);
}

static unsigned
ir_nir_io_size(const struct glsl_type *type, bool bindless)
{
   (void)bindless;
   return glsl_count_attribute_slots(type, false);
}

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

char *
ir_nir_emit(const struct nir_shader *shader, const char *name,
            struct ir_nir_resources *resources, char **error)
{
   if (resources)
      *resources = (struct ir_nir_resources){0};
   if (error)
      *error = NULL;
   struct ir_nir_emitter e = { 0 };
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
       shader->info.stage != MESA_SHADER_FRAGMENT) {
      ir_nir_fail(&e, "only vertex and fragment shaders are supported");
      goto done;
   }
   e.nir = nir_shader_clone(NULL, shader);
   if (!e.nir) {
      ir_nir_fail(&e, "NIR clone failed");
      goto done;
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
   nir_lower_continue_constructs(e.nir);
   nir_lower_var_copies(e.nir);
   nir_lower_vars_to_ssa(e.nir);
   if (e.nir->info.stage == MESA_SHADER_VERTEX)
      nir_lower_point_size(e.nir, 1.0f, 8.0f);
   nir_lower_system_values(e.nir);
   nir_lower_io(e.nir,
                nir_var_shader_in | nir_var_shader_out | nir_var_uniform,
                ir_nir_io_size, 0);
   nir_lower_uniforms_to_ubo(e.nir, false, false);
   const nir_lower_tex_options tex_options = {
      .lower_txp = (1 << GLSL_SAMPLER_DIM_1D) | (1 << GLSL_SAMPLER_DIM_2D) |
                   (1 << GLSL_SAMPLER_DIM_3D) |
                   (1 << GLSL_SAMPLER_DIM_RECT),
   };
   nir_lower_tex(e.nir, &tex_options);
   nir_lower_int64(e.nir);
   ir_nir_lower_alu(e.nir);
   nir_opt_dce(e.nir);
   nir_function_impl *impl = nir_shader_get_entrypoint(e.nir);
   if (!impl) {
      ir_nir_fail(&e, "shader has no entrypoint");
      goto done;
   }
   /* Without quad-uniform analysis, branches and loops in a shader using
    * derivatives may strand shuffle partners. Base-level tex needs no gradient.
    */
   bool derivatives = false, control_flow = false;
   nir_foreach_block(block, impl) {
      control_flow |= block->successors[1] != NULL ||
                      block->cf_node.parent->type != nir_cf_node_function;
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            e.resources.needs_quads |= op == nir_intrinsic_is_helper_invocation ||
                                       op == nir_intrinsic_load_helper_invocation;
            derivatives |= op == nir_intrinsic_ddx || op == nir_intrinsic_ddy ||
                           op == nir_intrinsic_ddx_fine || op == nir_intrinsic_ddy_fine ||
                           op == nir_intrinsic_ddx_coarse || op == nir_intrinsic_ddy_coarse;
         }
      }
   }
   e.derivatives = derivatives;
   e.resources.needs_quads |= derivatives;
   e.resources.has_control_flow = control_flow;
   if (derivatives && control_flow) {
      ir_nir_fail(&e, "derivatives with shader control flow need quad-uniform analysis");
      goto done;
   }
   nir_index_ssa_defs(impl);
   nir_index_blocks(impl);
   ir_nir_printf(&e,
                 "__device__ bool %s(const float4 *inputs, float4 *outputs, "
                 "const unsigned char *const *ubos, "
                 "const struct ir_shader_resources *resources, "
                 "struct ir_draw_id draw_id, bool helper) {\nunsigned pred=~0u;\n"
                 "bool demoted = false;\n",
                 name);
   nir_foreach_block(block, impl) nir_foreach_instr(instr, block)
   {
      nir_def *d = nir_instr_def(instr);
      if (d) {
         if (d->bit_size != 32 && d->bit_size != 1) {
            ir_nir_fail(&e, "unsupported %u-bit SSA value", d->bit_size);
            break;
         }
         ir_nir_printf(&e, "unsigned s%u[%u];\n", d->index,
                       d->num_components);
         if (instr->type == nir_instr_type_phi)
            ir_nir_printf(&e, "unsigned p%u[%u];\n", d->index,
                          d->num_components);
      }
   }
   ir_nir_printf(&e, "goto b%u;\n", nir_start_block(impl)->index);
   nir_foreach_block(block, impl)
   {
      ir_nir_printf(&e, "b%u:;\n", block->index);
      nir_foreach_instr(instr, block)
      {
         if (instr->type != nir_instr_type_phi)
            break;
         nir_phi_instr *phi = nir_instr_as_phi(instr);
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
         if (!next || next->type != nir_cf_node_if) {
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
done:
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
