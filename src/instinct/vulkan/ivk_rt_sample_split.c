/* SPDX-License-Identifier: MIT */
/* Sample splitting is deliberately a recognizer, not a speculative loop pass.
 * All analysis runs on a clone before continuation and payload lowering. */
#include "ivk_rt_pipeline.h"
#include "ivk_descriptor_set.h"
#include "nir_builder.h"
#include "nir_control_flow.h"
#include "c11/threads.h"
#include "util/hash_table.h"
#include "util/log.h"
#include "util/u_math.h"
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>

#define SS_MAX_PHIS 31
struct ss_phi {
   nir_phi_instr *phi;
   nir_phi_src *entry, *back;
   nir_op op;
   bool carry, reset;
   unsigned field, word, flag_bit;
   nir_intrinsic_instr *load, *store;
   nir_variable *flag;
   struct hash_table *allowed;
};
struct ss_analysis {
   nir_shader *nir;
   nir_loop *loop;
   nir_alu_instr *test;
   nir_def *bound;
   struct ss_phi phis[SS_MAX_PHIS];
   unsigned count, induction, words;
   struct hash_table *allowed;
   nir_intrinsic_instr *trace;
   nir_variable *payload;
   const char *reason;
   bool canonical_shape;
};

static bool ss_stack_info;
static once_flag ss_stack_info_once = ONCE_FLAG_INIT;

static void
ss_init_stack_info(void)
{
   ss_stack_info = getenv("IVK_RT_STACK_INFO") != NULL;
}

static bool
ss_stack_info_enabled(void)
{
   call_once(&ss_stack_info_once, ss_init_stack_info);
   return ss_stack_info;
}

static bool
ss_inside(nir_cf_node *node, nir_loop *loop)
{
   for (; node; node = node->parent)
      if (node == &loop->cf_node)
         return true;
   return false;
}

static bool
ss_invariant(nir_def *def, nir_loop *loop, unsigned depth)
{
   if (depth > 128)
      return false;
   nir_instr *instr = nir_def_instr(def);
   if (!ss_inside(&instr->block->cf_node, loop))
      return true;
   if (instr->type == nir_instr_type_load_const || instr->type == nir_instr_type_undef)
      return true;
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
      if (!ss_invariant(alu->src[i].src.ssa, loop, depth + 1))
         return false;
   return true;
}

static bool
ss_op(nir_op op)
{
   switch (op) {
   case nir_op_fadd: case nir_op_iadd: case nir_op_ior: case nir_op_iand:
   case nir_op_ixor: case nir_op_fmax: case nir_op_fmin: case nir_op_umax:
   case nir_op_umin: case nir_op_imax: case nir_op_imin:
      return true;
   default: return false;
   }
}

/* Only a direct, whole struct field is accepted; arrays, casts, and partial
 * writes require a more general alias analysis and are not eligible. */
static bool
ss_field(nir_def *def, unsigned *field, nir_variable **var)
{
   if (nir_def_instr(def)->type != nir_instr_type_deref)
      return false;
   nir_deref_instr *d = nir_instr_as_deref(nir_def_instr(def));
   if (d->deref_type != nir_deref_type_struct)
      return false;
   nir_deref_instr *parent = nir_deref_instr_parent(d);
   if (!parent || parent->deref_type != nir_deref_type_var)
      return false;
   *field = d->strct.index;
   *var = parent->var;
   return true;
}

struct ss_phi_deps { struct ss_analysis *analysis; unsigned depth; bool depends; };
static bool ss_phi_dep(nir_def *def, struct ss_analysis *a, unsigned depth);
static bool
ss_phi_dep_src(nir_src *src, void *data)
{
   struct ss_phi_deps *d = data;
   d->depends |= ss_phi_dep(src->ssa, d->analysis, d->depth + 1);
   return !d->depends;
}

/* C7: operands/conditions may not depend on any loop header phi. */
static bool
ss_phi_dep(nir_def *def, struct ss_analysis *a, unsigned depth)
{
   if (depth > 128) return true;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_phi && instr->block == nir_loop_first_block(a->loop)) {
      /* The original canonical sample index is not accumulated state: mask
       * operands such as 1 << (i & 31) must retain this dependence. */
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      bool entry_zero = false, back_one = false;
      nir_foreach_phi_src(src, phi) {
         if (!ss_inside(&src->pred->cf_node, a->loop)) {
            entry_zero = nir_src_is_const(src->src) && nir_src_as_uint(src->src) == 0;
         } else if (nir_def_instr(src->src.ssa)->type == nir_instr_type_alu) {
            nir_alu_instr *step = nir_instr_as_alu(nir_def_instr(src->src.ssa));
            back_one = step->op == nir_op_iadd && step->src[0].src.ssa == def &&
               nir_src_is_const(step->src[1].src) && nir_src_as_uint(step->src[1].src) == 1;
         }
      }
      return !(entry_zero && back_one);
   }
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      for (unsigned n = 0; n < nir_op_infos[alu->op].num_inputs; n++)
         if (ss_phi_dep(alu->src[n].src.ssa, a, depth + 1)) return true;
   } else if (instr->type == nir_instr_type_phi) {
      nir_foreach_phi_src(src, nir_instr_as_phi(instr))
         if (ss_phi_dep(src->src.ssa, a, depth + 1)) return true;
   } else if (instr->type == nir_instr_type_intrinsic &&
              nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_deref) {
      /* Payload values are taint-tracked, but their addresses must not use
       * accumulated state. C2 separately proves the local memory accesses. */
      struct ss_phi_deps data = {a, depth, false};
      nir_foreach_src(instr, ss_phi_dep_src, &data);
      return data.depends;
   } else {
      struct ss_phi_deps data = {a, depth, false};
      nir_foreach_src(instr, ss_phi_dep_src, &data);
      return data.depends;
   }
   return false;
}
static bool
ss_swizzle(nir_alu_instr *alu, unsigned input, unsigned components)
{
   nir_def *src = alu->src[input].src.ssa;
   if (src->num_components != 1 && src->num_components != components) return false;
   for (unsigned c = 0; c < components; c++)
      if (alu->src[input].swizzle[c] != (src->num_components == 1 ? 0 : c)) return false;
   return true;
}

static bool
ss_tree(struct ss_analysis *a, struct ss_phi *p, nir_def *def, unsigned depth)
{
   if (depth > 128)
      return false;
   if (def == &p->phi->def)
      return true;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_phi) {
      _mesa_hash_table_insert(p->allowed, instr, instr);
      nir_foreach_phi_src(src, nir_instr_as_phi(instr))
         if (!ss_tree(a, p, src->src.ssa, depth + 1))
            return false;
      return true;
   }
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_bcsel) {
         /* C8: scalar select and identity (or scalar broadcast) swizzles. */
         if (alu->src[0].src.ssa->num_components != 1 || alu->src[0].swizzle[0] != 0 ||
             ss_phi_dep(alu->src[0].src.ssa, a, 0) ||
             !ss_swizzle(alu, 1, p->phi->def.num_components) ||
             !ss_swizzle(alu, 2, p->phi->def.num_components)) return false;
         /* Reset selects are accepted only with flat leaves: recursively
          * selected resets need a correspondingly recursive flag select. */
         for (unsigned arm = 1; arm < 3; arm++) {
            nir_instr *leaf = nir_def_instr(alu->src[arm].src.ssa);
            if (leaf->type == nir_instr_type_phi ||
                (leaf->type == nir_instr_type_alu && nir_instr_as_alu(leaf)->op == nir_op_bcsel))
               return false;
         }
         _mesa_hash_table_insert(p->allowed, instr, instr);
         return ss_tree(a, p, alu->src[1].src.ssa, depth + 1) &&
                ss_tree(a, p, alu->src[2].src.ssa, depth + 1);
      }
      if (ss_op(alu->op)) {
         unsigned side = alu->src[0].src.ssa == &p->phi->def ? 0 : 1;
         if (alu->src[side].src.ssa == &p->phi->def) {
            if (nir_alu_instr_is_exact(alu) || (p->op != nir_num_opcodes && p->op != alu->op))
               return false;
            /* Reduction operand must use each matching vector component. */
            for (unsigned c = 0; c < p->phi->def.num_components; c++)
               if (alu->src[side].swizzle[c] != c)
                  return false;
            if (ss_phi_dep(alu->src[1-side].src.ssa, a, 0) ||
                !ss_swizzle(alu, 1-side, p->phi->def.num_components)) return false;
            p->op = alu->op;
            _mesa_hash_table_insert(p->allowed, instr, instr);
            return true;
         }
      }
   }
   /* Ordered reset reductions are not commutative: a reset in a later group
    * discards the entire earlier prefix. Record that fact explicitly. */
   if (ss_invariant(def, a->loop, 0)) {
      p->reset = true;
      return true;
   }
   return false;
}

static bool
ss_effect(nir_intrinsic_instr *intr)
{
   if (intr->intrinsic == nir_intrinsic_store_deref) {
      nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
      return !nir_deref_mode_is_one_of(d, nir_var_function_temp |
         nir_var_shader_temp | nir_var_shader_call_data);
   }
   if (intr->intrinsic == nir_intrinsic_trace_ray ||
       intr->intrinsic == nir_intrinsic_load_deref)
      return false;
   if (nir_intrinsic_writes_external_memory(intr))
      return true;
   return !nir_intrinsic_has_semantic(intr, NIR_INTRINSIC_CAN_ELIMINATE);
}

static bool
ss_reject(struct ss_analysis *a, const char *reason)
{
   if (!a->reason) {
      if (ss_stack_info_enabled())
         fprintf(stderr, "IVK_RT_SSP rejected reason=%s\n", reason);
      a->reason = reason;
   }
   return false;
}

/* This diagnostics-only precheck must not change rejection order or lower NIR. */
static bool
ss_pipeline_shape(struct ivk_rt_pipeline *pipeline)
{
   unsigned raygens = 0;
   for (unsigned s = 0; s < pipeline->stage_count; s++) {
      nir_shader *nir = pipeline->stages[s].ss_front;
      if (!nir)
         return false;
      if (nir->info.stage == MESA_SHADER_RAYGEN)
         raygens++;
      else if (nir->info.stage != MESA_SHADER_CLOSEST_HIT && nir->info.stage != MESA_SHADER_MISS)
         return false;
   }
   return raygens == 1;
}

static bool
ss_analyze(struct ss_analysis *a)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(a->nir);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_loop) {
         if (a->loop)
            return ss_reject(a, "multiple top-level loops");
         a->loop = nir_cf_node_as_loop(node);
      }
   }
   if (!a->loop || nir_loop_has_continue_construct(a->loop))
      return ss_reject(a, "no canonical top-level loop");
   nir_metadata_require(impl, nir_metadata_block_index | nir_metadata_dominance);
   nir_index_instrs(impl);
   unsigned traces = 0, breaks = 0;
   nir_block *header = nir_loop_first_block(a->loop);
   nir_foreach_block(block, impl) {
      bool inside = ss_inside(&block->cf_node, a->loop);
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_jump && inside) {
            nir_jump_instr *j = nir_instr_as_jump(instr);
            if (j->type != nir_jump_break || ++breaks != 1)
               return ss_reject(a, "noncanonical loop exit");
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_execute_callable)
            return ss_reject(a, "callable invocation");
         if (intr->intrinsic == nir_intrinsic_trace_ray) {
            if (!inside)
               return ss_reject(a, "trace outside loop");
            traces++;
            a->trace = intr;
            a->payload = nir_deref_instr_get_variable(nir_src_as_deref(intr->src[10]));
         }
         if ((inside || block->index < header->index) &&
             (ss_effect(intr) || nir_intrinsic_has_semantic(intr, NIR_INTRINSIC_SUBGROUP)))
            return ss_reject(a, "raygen side effect before/inside loop");
      }
   }
   if (traces != 1 || breaks != 1)
      return ss_reject(a, "requires one trace and one exit");
   /* Shape is known; subsequent failures reject an SSP candidate. */
   a->canonical_shape = true;
   a->induction = UINT_MAX;
   nir_foreach_instr(instr, header) {
      if (instr->type != nir_instr_type_phi)
         break;
      if (a->count == SS_MAX_PHIS)
         return ss_reject(a, "too many loop phis");
      struct ss_phi *p = &a->phis[a->count++];
      p->phi = nir_instr_as_phi(instr);
      p->op = nir_num_opcodes;
      p->allowed = _mesa_pointer_hash_table_create(a->allowed);
      nir_foreach_phi_src(src, p->phi) {
         if (ss_inside(&src->pred->cf_node, a->loop)) {
            if (p->back) return ss_reject(a, "multiple backedges");
            p->back = src;
         } else {
            if (p->entry) return ss_reject(a, "multiple entries");
            p->entry = src;
         }
      }
      if (!p->entry || !p->back || p->phi->def.bit_size != 32 || p->phi->def.num_components > 4)
         return ss_reject(a, "unsupported phi shape/width");
      nir_instr *back = nir_def_instr(p->back->src.ssa);
      if (back->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(back);
         if (alu->op == nir_op_iadd && alu->src[0].src.ssa == &p->phi->def &&
             nir_src_is_const(alu->src[1].src) && nir_src_as_uint(alu->src[1].src) == 1 &&
             nir_src_is_const(p->entry->src) && nir_src_as_uint(p->entry->src) == 0) {
            if (a->induction != UINT_MAX)
               return ss_reject(a, "ambiguous induction");
            a->induction = a->count - 1;
            continue;
         }
      }
      if (back->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(back)->intrinsic == nir_intrinsic_load_deref) {
         p->load = nir_instr_as_intrinsic(back);
         nir_variable *payload;
         if (!ss_field(p->load->src[0].ssa, &p->field, &payload) || payload != a->payload || p->field >= 32)
            return ss_reject(a, "non-field carry");
         nir_foreach_use_including_if(src, &p->phi->def) {
            if (nir_src_is_if(src)) return ss_reject(a, "carry control consumer");
            nir_instr *use = nir_src_use_instr(src);
            if (!ss_inside(&use->block->cf_node, a->loop)) continue;
            if (use->type != nir_instr_type_intrinsic)
               return ss_reject(a, "carry non-store use");
            nir_intrinsic_instr *store = nir_instr_as_intrinsic(use);
            unsigned field; nir_variable *var;
            if (store->intrinsic != nir_intrinsic_store_deref || src != &store->src[1] ||
                !ss_field(store->src[0].ssa, &field, &var) || var != payload || field != p->field ||
                nir_intrinsic_write_mask(store) != BITFIELD_MASK(p->phi->def.num_components) || p->store)
               return ss_reject(a, "carry not a single whole matching store");
            p->store = store;
         }
         if (!p->store || p->store->instr.block != p->load->instr.block ||
             p->store->instr.index >= p->load->instr.index)
            return ss_reject(a, "carry store/load order");
         p->carry = true;
      } else {
         if (!ss_tree(a, p, p->back->src.ssa, 0) || p->op == nir_num_opcodes) {
            return ss_reject(a, "unclassified loop phi");
         }
      }
   }
   if (a->induction == UINT_MAX)
      return ss_reject(a, "no zero/+1 induction");
   nir_def *i = &a->phis[a->induction].phi->def;
   nir_foreach_instr(instr, header) {
      if (instr->type != nir_instr_type_alu) continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_ult && alu->src[0].src.ssa == i &&
          ss_invariant(alu->src[1].src.ssa, a->loop, 0)) {
         if (a->test) return ss_reject(a, "multiple induction bounds");
         a->test = alu; a->bound = alu->src[1].src.ssa;
      }
   }
   if (!a->test) return ss_reject(a, "no canonical unsigned bound");
   if (ss_inside(&nir_def_instr(a->bound)->block->cf_node, a->loop))
      return ss_reject(a, "bound must dominate loop entry");
   nir_cf_node *next = nir_cf_node_next(&header->cf_node);
   if (!next || next->type != nir_cf_node_if ||
       nir_cf_node_as_if(next)->condition.ssa != &a->test->def)
      return ss_reject(a, "bound does not control loop exit");
   nir_if *exit = nir_cf_node_as_if(next);
   nir_block *else_first = nir_if_first_else_block(exit);
   nir_instr *jump = nir_block_last_instr(else_first);
   if (!jump || jump->type != nir_instr_type_jump || nir_instr_as_jump(jump)->type != nir_jump_break)
      return ss_reject(a, "exit is not false bound branch");
   for (unsigned n = 0; n < a->count; n++) {
      struct ss_phi *p = &a->phis[n];
      if (p->carry || n == a->induction) continue;
      nir_foreach_use_including_if(src, &p->phi->def) {
         nir_cf_node *node = nir_src_is_if(src) ? &nir_src_use_if(src)->cf_node :
            &nir_src_use_instr(src)->block->cf_node;
         if (!ss_inside(node, a->loop)) continue;
         if (nir_src_is_if(src) || !_mesa_hash_table_search(p->allowed, nir_src_use_instr(src)))
            return ss_reject(a, "reduction phi has body consumer");
      }
   }
   /* C7: no intermediate reduction node may escape its own tree. */
   for (unsigned n = 0; n < a->count; n++) {
      struct ss_phi *p = &a->phis[n];
      if (p->carry || n == a->induction) continue;
      hash_table_foreach(p->allowed, entry) {
         nir_instr *instr = (nir_instr *)entry->key;
         nir_def *def = nir_instr_def(instr);
         nir_foreach_use_including_if(src, def) {
            if (nir_src_is_if(src)) return ss_reject(a, "reduction tree control escape");
            nir_instr *use = nir_src_use_instr(src);
            if (use != &p->phi->instr && !_mesa_hash_table_search(p->allowed, use))
               return ss_reject(a, "reduction tree value escape");
         }
      }
   }
   nir_foreach_block(block, impl) nir_foreach_instr(instr, block) {
      if (!ss_inside(&block->cf_node, a->loop)) continue;
      nir_def *def = nir_instr_def(instr);
      if (!def) continue;
      bool header_phi = instr->type == nir_instr_type_phi && block == header;
      nir_foreach_use_including_if(src, def) {
         nir_cf_node *node = nir_src_is_if(src) ? &nir_src_use_if(src)->cf_node : &nir_src_use_instr(src)->block->cf_node;
         /* C10: only classified header phis may leave the loop. */
         if (!ss_inside(node, a->loop) && !header_phi)
            return ss_reject(a, "loop-defined epilogue operand");
      }
   }
   return true;
}

struct ss_dep { unsigned field; bool depends; struct hash_table *visited, *locals; };
static bool ss_dep_walk(nir_def *def, struct ss_dep *data);
static bool
ss_dep_src(nir_src *src, void *data)
{
   struct ss_dep *d = data;
   d->depends |= ss_dep_walk(src->ssa, d);
   return !d->depends;
}
static bool
ss_dep_walk(nir_def *def, struct ss_dep *data)
{
   if (_mesa_hash_table_search(data->visited, def)) return false;
   _mesa_hash_table_insert(data->visited, def, def);
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_deref) {
         unsigned f; nir_variable *var;
         if (ss_field(intr->src[0].ssa, &f, &var) && var->data.mode == nir_var_shader_call_data)
            return f == data->field;
         if (nir_deref_mode_is_one_of(nir_src_as_deref(intr->src[0]),
                                     nir_var_function_temp | nir_var_shader_temp)) {
            nir_variable *var = nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0]));
            if (!var || _mesa_hash_table_search(data->locals, var)) return true;
         }
      }
   }
   nir_foreach_src(instr, ss_dep_src, data);
   return data->depends;
}
static bool
ss_dep_def(nir_def *def, unsigned field, unsigned depth)
{
   (void)depth;
   /* SSA graphs contain loop phi cycles and shared subexpressions. A visited
    * reachability walk is exact and bounded; a recursive tree expansion is
    * neither and can take exponential time on independent loop conditions. */
   nir_function_impl *impl = nir_cf_node_get_function(&nir_def_instr(def)->block->cf_node);
   struct hash_table *locals = _mesa_pointer_hash_table_create(NULL);
   bool changed;
   do {
      changed = false;
      nir_foreach_block(block, impl) nir_foreach_instr(access, block) {
         if (access->type != nir_instr_type_deref) continue;
         nir_deref_instr *d = nir_instr_as_deref(access);
         if (!nir_deref_mode_is_one_of(d, nir_var_function_temp | nir_var_shader_temp)) continue;
         nir_variable *var = nir_deref_instr_get_variable(d);
         if (!var || _mesa_hash_table_search(locals, var)) continue;
         struct ss_dep probe = {.field = field, .locals = locals, .visited = _mesa_pointer_hash_table_create(NULL)};
         bool dependent = false;
         nir_foreach_use_including_if(src, &d->def) {
            if (nir_src_is_if(src)) { dependent = true; break; }
            nir_instr *use = nir_src_use_instr(src);
            if (use->type == nir_instr_type_deref) {
               dependent |= nir_instr_as_deref(use)->deref_type == nir_deref_type_cast ||
                  ss_dep_walk(&nir_instr_as_deref(use)->def, &probe);
            } else if (use->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *op = nir_instr_as_intrinsic(use);
               if (op->intrinsic == nir_intrinsic_store_deref)
                  dependent |= src != &op->src[0] || ss_dep_walk(op->src[1].ssa, &probe);
               else if (op->intrinsic != nir_intrinsic_load_deref || src != &op->src[0]) dependent = true;
            } else dependent = true;
         }
         _mesa_hash_table_destroy(probe.visited, NULL);
         if (dependent) { _mesa_hash_table_insert(locals, var, var); changed = true; }
      }
   } while (changed);
   struct ss_dep data = {.field = field, .locals = locals, .visited = _mesa_pointer_hash_table_create(NULL)};
   bool depends = ss_dep_walk(def, &data);
   _mesa_hash_table_destroy(data.visited, NULL);
   _mesa_hash_table_destroy(locals, NULL);
   return depends;
}
static bool
ss_phi_control_walk(nir_block *block, nir_block *stop, nir_block *merge,
                    unsigned field, struct hash_table *visited)
{
   if (block == merge || _mesa_hash_table_search(visited, block)) return true;
   _mesa_hash_table_insert(visited, block, block);
   nir_cf_node *next = nir_cf_node_next(&block->cf_node);
   if (next && next->type == nir_cf_node_if &&
       ss_dep_def(nir_cf_node_as_if(next)->condition.ssa, field, 0)) return false;
   if (block == stop) return true;
   nir_foreach_pred(pred, block)
      if (!ss_phi_control_walk(pred, stop, merge, field, visited)) return false;
   return true;
}
static bool
ss_phi_control(nir_phi_instr *phi, unsigned field)
{
   nir_function_impl *impl = nir_cf_node_get_function(&phi->instr.block->cf_node);
   nir_metadata_require(impl, nir_metadata_dominance);
   struct hash_table *visited = _mesa_pointer_hash_table_create(NULL);
   bool valid = true;
   nir_foreach_phi_src(src, phi)
      valid &= ss_phi_control_walk(src->pred, phi->instr.block->imm_dom,
                                   phi->instr.block, field, visited);
   _mesa_hash_table_destroy(visited, NULL);
   return valid;
}
static bool
ss_final(nir_def *def, unsigned field, unsigned depth)
{
   if (depth > 128) return false;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      unsigned f; nir_variable *var;
      if (intr->intrinsic == nir_intrinsic_load_deref &&
          ss_field(intr->src[0].ssa, &f, &var) && var->data.mode == nir_var_shader_call_data && f == field)
         return true;
   }
   if (instr->type == nir_instr_type_phi) {
      if (!ss_phi_control(nir_instr_as_phi(instr), field)) return false;
      nir_foreach_phi_src(src, nir_instr_as_phi(instr))
         if (!ss_final(src->src.ssa, field, depth + 1)) return false;
      return true;
   }
   if (instr->type == nir_instr_type_alu && nir_instr_as_alu(instr)->op == nir_op_bcsel) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (ss_dep_def(alu->src[0].src.ssa, field, 0) ||
          alu->src[0].src.ssa->num_components != 1 ||
          !ss_swizzle(alu, 1, alu->def.num_components) || !ss_swizzle(alu, 2, alu->def.num_components)) return false;
      return ss_final(alu->src[1].src.ssa, field, depth + 1) && ss_final(alu->src[2].src.ssa, field, depth + 1);
   }
   return !ss_dep_def(def, field, 0);
}

/* C12: recognize nested struct leaves, but never casts/vector aliases. */
static bool
ss_payload_path(nir_deref_instr *d, nir_variable **var, unsigned *top)
{
   *top = UINT_MAX;
   while (d && d->deref_type == nir_deref_type_struct) {
      *top = d->strct.index;
      d = nir_deref_instr_parent(d);
   }
   if (!d || d->deref_type != nir_deref_type_var || *top == UINT_MAX) return false;
   *var = d->var;
   return true;
}
/* C2/C5: local memory cannot carry invisible state across iterations. */
static bool
ss_memory(struct ss_analysis *a, struct ivk_rt_pipeline *pipeline)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(a->nir);
   nir_foreach_block(block, impl) nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_intrinsic) continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_load_deref && intr->intrinsic != nir_intrinsic_store_deref) continue;
      nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
      if (!nir_deref_mode_is_one_of(d, nir_var_function_temp | nir_var_shader_temp)) continue;
      nir_variable *var = nir_deref_instr_get_variable(d);
      bool in = ss_inside(&block->cf_node, a->loop);
      if (!in && block->index < nir_loop_first_block(a->loop)->index) continue;
      if (var != a->payload || !in) return ss_reject(a, "local memory or post-loop payload access");
      unsigned top; nir_variable *root;
      if (!ss_payload_path(d, &root, &top)) return ss_reject(a, "unrecognized payload alias");
      for (unsigned n = 0; n < a->count; n++) {
         struct ss_phi *carry = &a->phis[n];
         if (!carry->carry || carry->field != top) continue;
         if (intr != carry->load && intr != carry->store) return ss_reject(a, "multiple or aliased carry accesses");
         if (carry->store->instr.index >= a->trace->instr.index || carry->load->instr.index <= a->trace->instr.index)
            return ss_reject(a, "carry not around trace");
      }
   }
   /* Every incoming payload leaf read by any stage needs a full dominating
    * store of exactly that path before the raygen trace, each iteration. */
   for (unsigned stage = 0; stage < pipeline->stage_count; stage++) {
      nir_shader *nir = pipeline->stages[stage].ss_front;
      if (!nir || nir->info.stage == MESA_SHADER_RAYGEN) continue;
      nir_foreach_block(block, nir_shader_get_entrypoint(nir)) nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic) continue;
         nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
         if (load->intrinsic != nir_intrinsic_load_deref) continue;
         nir_deref_instr *d = nir_src_as_deref(load->src[0]);
         if (!nir_deref_mode_is(d, nir_var_shader_call_data)) continue;
         unsigned top; nir_variable *root;
         if (!ss_payload_path(d, &root, &top)) return ss_reject(a, "unrecognized incoming payload read");
         bool found = false;
         nir_foreach_block(rb, impl) nir_foreach_instr(ri, rb) {
            if (ri->type != nir_instr_type_intrinsic) continue;
            nir_intrinsic_instr *store = nir_instr_as_intrinsic(ri);
            if (store->intrinsic != nir_intrinsic_store_deref || !ss_inside(&rb->cf_node, a->loop) ||
                !nir_block_dominates(rb, a->trace->instr.block) || ri->index >= a->trace->instr.index ||
                nir_intrinsic_write_mask(store) != BITFIELD_MASK(load->def.num_components)) continue;
            nir_deref_instr *rd = nir_src_as_deref(store->src[0]);
            if (nir_deref_instr_get_variable(rd) != a->payload) continue;
            nir_deref_instr *x = rd, *y = d;
            while (x->deref_type == nir_deref_type_struct && y->deref_type == nir_deref_type_struct && x->strct.index == y->strct.index) {
               x = nir_deref_instr_parent(x); y = nir_deref_instr_parent(y);
            }
            found |= x->deref_type == nir_deref_type_var && y->deref_type == nir_deref_type_var;
         }
         if (!found) return ss_reject(a, "payload input lacks full per-iteration store");
      }
   }
   return true;
}
/* C3: incoming carry values only forward unchanged through phi/select trees
 * to a whole store of the same field. Any arithmetic/other consumer rejects. */
static bool
ss_forward(nir_def *def, unsigned field, unsigned depth)
{
   if (depth > 128) return false;
   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src)) return false;
      nir_instr *use = nir_src_use_instr(src);
      if (use->type == nir_instr_type_phi) {
         if (!ss_forward(&nir_instr_as_phi(use)->def, field, depth + 1)) return false;
      } else if (use->type == nir_instr_type_alu && nir_instr_as_alu(use)->op == nir_op_bcsel) {
         nir_alu_instr *alu = nir_instr_as_alu(use);
         if (src == &alu->src[0].src || !ss_swizzle(alu, src == &alu->src[1].src ? 1 : 2, alu->def.num_components) ||
             !ss_forward(&alu->def, field, depth + 1)) return false;
      } else if (use->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *store = nir_instr_as_intrinsic(use);
         unsigned f; nir_variable *var;
         if (store->intrinsic != nir_intrinsic_store_deref || src != &store->src[1] ||
             !ss_field(store->src[0].ssa, &f, &var) || var->data.mode != nir_var_shader_call_data || f != field ||
             nir_intrinsic_write_mask(store) != BITFIELD_MASK(def->num_components)) return false;
      } else return false;
   }
   return true;
}
/* C6: a data-independent store is fresh even if its bits equal the guess.
 * Mirror its SSA select/phi tree into an exact provenance boolean. */
static nir_def *
ss_fresh_value(nir_builder *b, nir_def *def, unsigned field)
{
   nir_instr *instr = nir_def_instr(def);
   if (!ss_dep_def(def, field, 0)) return nir_imm_int(b, 1);
   if (instr->type == nir_instr_type_intrinsic) return nir_imm_int(b, 0);
   if (instr->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_phi_instr_create(b->shader);
      nir_def_init(&phi->instr, &phi->def, 1, 32);
      nir_cursor saved = b->cursor;
      nir_foreach_phi_src(src, nir_instr_as_phi(instr)) {
         b->cursor = nir_after_block_before_jump(src->pred);
         nir_phi_instr_add_src(phi, src->pred, ss_fresh_value(b, src->src.ssa, field));
      }
      nir_instr_insert(nir_before_instr(instr), &phi->instr);
      b->cursor = saved;
      return &phi->def;
   }
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   return nir_bcsel(b, alu->src[0].src.ssa, ss_fresh_value(b, alu->src[1].src.ssa, field), ss_fresh_value(b, alu->src[2].src.ssa, field));
}
void
ivk_rt_ss_instrument(nir_shader *nir, uint32_t fields)
{
   nir_builder b = nir_builder_create(nir_shader_get_entrypoint(nir));
   nir_foreach_block(block, b.impl) nir_foreach_instr_safe(instr, block) {
      if (instr->type != nir_instr_type_intrinsic) continue;
      nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
      unsigned field; nir_variable *var;
      if (store->intrinsic != nir_intrinsic_store_deref || !ss_field(store->src[0].ssa, &field, &var) ||
          var->data.mode != nir_var_shader_call_data || !(fields & (1u << field))) continue;
      b.cursor = nir_before_instr(instr);
      nir_def *fresh = ss_fresh_value(&b, store->src[1].ssa, field);
      /* Private sentinel offsets are lowered to shared per-lane megakernel
       * state, never actual scratch addresses. Stores are not removable. */
      nir_push_if(&b, nir_ine_imm(&b, fresh, 0));
      nir_store_scratch(&b, nir_imm_int(&b, 1), nir_imm_int(&b, UINT32_MAX - field), .write_mask = 1, .align_mul = 4);
      nir_pop_if(&b, NULL);
   }
   /* Nested calls use different payloads. Preserve the outer trace's fresh
    * provenance across the nested continuation, rather than sharing guesses. */
   nir_foreach_block(block, b.impl) nir_foreach_instr_safe(instr, block) {
      if (instr->type != nir_instr_type_intrinsic || nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_trace_ray) continue;
      nir_def *saved[32] = {0};
      b.cursor = nir_before_instr(instr);
      for (unsigned field = 0; field < 32; field++) if (fields & (1u << field))
         saved[field] = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, UINT32_MAX - field), .align_mul = 4);
      b.cursor = nir_after_instr(instr);
      for (unsigned field = 0; field < 32; field++) if (saved[field])
         nir_store_scratch(&b, saved[field], nir_imm_int(&b, UINT32_MAX - field), .write_mask = 1, .align_mul = 4);
   }
   nir_metadata_invalidate(nir);
}

static nir_def *
ss_arg(nir_builder *b, unsigned offset, unsigned bits)
{
   unsigned base = sizeof(struct ir_descriptor_root) + sizeof(VkTraceRaysIndirectCommand2KHR) + 8;
   return nir_load_ubo(b, 1, bits, nir_imm_int(b, 0), nir_imm_int(b, base + offset),
                       .align_mul = bits / 8, .range = bits / 8);
}
static nir_def *
ss_identity(nir_builder *b, struct ss_phi *p)
{
   nir_def *v;
   switch (p->op) {
   case nir_op_fadd: v = nir_imm_float(b, -0.0f); break;
   case nir_op_fmax: v = nir_imm_float(b, -INFINITY); break;
   case nir_op_fmin: v = nir_imm_float(b, INFINITY); break;
   case nir_op_imin: v = nir_imm_int(b, INT32_MAX); break;
   case nir_op_imax: v = nir_imm_int(b, INT32_MIN); break;
   case nir_op_iand: case nir_op_umin: v = nir_imm_int(b, -1); break;
   default: v = nir_imm_int(b, 0); break;
   }
   return nir_replicate(b, v, p->phi->def.num_components);
}

static nir_def *
ss_flag_load(nir_builder *b, struct ss_phi *p)
{
   return nir_ine_imm(b, nir_iand_imm(b, nir_load_var(b, p->flag), 1u << p->flag_bit), 0);
}
static void
ss_flag_store(nir_builder *b, struct ss_phi *p, nir_def *value)
{
   uint32_t bit = 1u << p->flag_bit;
   nir_def *previous = nir_iand_imm(b, nir_load_var(b, p->flag), ~bit);
   nir_store_var(b, p->flag, nir_ior(b, previous,
      nir_bcsel(b, value, nir_imm_int(b, bit), nir_imm_int(b, 0))), 1);
}

/* Set seen_reset exactly on the selected reset leaf, not at the phi merge. */
static void
ss_mark_resets(nir_builder *b, struct ss_analysis *a, struct ss_phi *p,
               nir_def *def, nir_cursor cursor)
{
   if (def == &p->phi->def) return;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_phi) {
      nir_foreach_phi_src(src, nir_instr_as_phi(instr))
         ss_mark_resets(b, a, p, src->src.ssa, nir_after_block_before_jump(src->pred));
   } else if (instr->type == nir_instr_type_alu && nir_instr_as_alu(instr)->op == nir_op_bcsel) {
      /* Both arms may be computed eagerly; use the same select for the flag. */
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      b->cursor = nir_after_instr(instr);
      nir_def *r1 = nir_imm_bool(b, ss_invariant(alu->src[1].src.ssa, a->loop, 0));
      nir_def *r2 = nir_imm_bool(b, ss_invariant(alu->src[2].src.ssa, a->loop, 0));
      ss_flag_store(b, p, nir_ior(b, ss_flag_load(b, p), nir_bcsel(b, alu->src[0].src.ssa, r1, r2)));
   } else if (ss_invariant(def, a->loop, 0)) {
      b->cursor = cursor;
      ss_flag_store(b, p, nir_imm_true(b));
   }
}

static nir_def *
ss_address(nir_builder *b, nir_def *partial, nir_def *S, nir_def *P,
           nir_def *pixel, nir_def *group, unsigned word)
{
   nir_def *plane = nir_u2u64(b, nir_iadd(b, nir_imul_imm(b, S, word), group));
   nir_def *index = nir_iadd(b, nir_imul(b, plane, P), nir_u2u64(b, pixel));
   return nir_iadd(b, partial, nir_imul_imm(b, index, 4));
}
static nir_def *
ss_load(nir_builder *b, nir_def *partial, nir_def *S, nir_def *P,
        nir_def *pixel, nir_def *group, unsigned word, unsigned components)
{
   nir_def *v[4];
   for (unsigned c = 0; c < components; c++)
      v[c] = nir_load_global(b, 1, 32, ss_address(b, partial, S, P, pixel, group, word + c), .align_mul = 4);
   return nir_vec(b, v, components);
}
static void
ss_store(nir_builder *b, nir_def *partial, nir_def *S, nir_def *P,
         nir_def *pixel, nir_def *group, unsigned word, nir_def *value)
{
   for (unsigned c = 0; c < value->num_components; c++)
      nir_store_global(b, nir_channel(b, value, c), ss_address(b, partial, S, P, pixel, group, word + c),
                       .write_mask = 1, .align_mul = 4);
}

static void
ss_transform(struct ss_analysis *a, bool reducer, bool repair)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(a->nir);
   nir_builder b = nir_builder_create(impl);
   b.cursor = nir_before_cf_node(&a->loop->cf_node);
   nir_def *S = ss_arg(&b, offsetof(struct ivk_rt_ss_args, S), 32);
   nir_def *id = nir_vec3(&b, nir_load_reloc_const_intel(&b, .param_idx = 0),
                          nir_load_reloc_const_intel(&b, .param_idx = 1),
                          nir_load_reloc_const_intel(&b, .param_idx = 2));
   nir_def *g = nir_umod(&b, nir_channel(&b, id, 0), S);
   nir_def *zero = nir_ieq_imm(&b, g, 0);
   /* Runtime only chooses powers of two. Retain 64-bit products, but avoid
    * software 64-bit division in every continuation of the sample loop. */
   nir_def *shift = nir_ufind_msb(&b, S);
   nir_def *lo = nir_u2u32(&b, nir_ushr(&b, nir_imul(&b, nir_u2u64(&b, g), nir_u2u64(&b, a->bound)), shift));
   nir_def *hi = nir_u2u32(&b, nir_ushr(&b, nir_imul(&b, nir_u2u64(&b, nir_iadd_imm(&b, g, 1)), nir_u2u64(&b, a->bound)), shift));
   nir_src_rewrite(&a->phis[a->induction].entry->src, lo);
   nir_src_rewrite(&a->test->src[1].src, hi);
   nir_variable *state = nir_local_variable_create(impl, glsl_uint_type(), "ss flags");
   nir_store_var(&b, state, nir_imm_int(&b, 0), 1);
   struct ss_phi taint = {.flag = state, .flag_bit = 31};
   for (unsigned n = 0; n < a->count; n++) {
      struct ss_phi *p = &a->phis[n];
      if (n == a->induction) continue;
      p->word = a->words;
      a->words += p->phi->def.num_components;
      if (p->carry || p->reset) {
         p->flag = state;
         p->flag_bit = n;
         ss_flag_store(&b, p, p->carry ? nir_inot(&b, zero) : nir_imm_false(&b));
         a->words++;
      }
      if (!p->carry)
         nir_src_rewrite(&p->entry->src, nir_bcsel(&b, zero, p->entry->src.ssa, ss_identity(&b, p)));
   }
   unsigned taint_word = a->words++;
   if (repair) {
      nir_def *launch = nir_load_ray_launch_id(&b);
      nir_def *size = nir_load_ray_launch_size(&b);
      nir_def *w = nir_channel(&b, size, 0), *h = nir_channel(&b, size, 1);
      nir_def *P = nir_imul(&b, nir_u2u64(&b, w), nir_imul(&b, nir_u2u64(&b, h), nir_u2u64(&b, nir_channel(&b, size, 2))));
      nir_def *pixel = nir_iadd(&b, nir_channel(&b, launch, 0), nir_imul(&b, w, nir_iadd(&b, nir_channel(&b, launch, 1), nir_imul(&b, h, nir_channel(&b, launch, 2)))));
      nir_def *partial = ss_arg(&b, offsetof(struct ivk_rt_ss_args, partial), 64);
      /* Carry planes are immutable throughout repair: all groups may seed
       * concurrently from pass-one exits without a read/write race. */
      nir_push_if(&b, nir_ieq_imm(&b, ss_load(&b, partial, S, P, pixel, g, taint_word, 1), 0));
      nir_jump(&b, nir_jump_return);
      nir_pop_if(&b, NULL);
      nir_variable *seed[SS_MAX_PHIS] = {0};
      for (unsigned n = 0; n < a->count; n++) {
         struct ss_phi *p = &a->phis[n];
         if (!p->carry) continue;
         seed[n] = nir_local_variable_create(impl, glsl_vector_type(GLSL_TYPE_UINT, p->phi->def.num_components), "ss exact seed");
         nir_store_var(&b, seed[n], ss_load(&b, partial, S, P, pixel, nir_imm_int(&b, 0), p->word, p->phi->def.num_components), BITFIELD_MASK(p->phi->def.num_components));
      }
      nir_variable *scan = nir_local_variable_create(impl, glsl_uint_type(), "ss first tainted group");
      nir_store_var(&b, scan, nir_imm_int(&b, 0), 1);
      nir_push_loop(&b);
      nir_def *sg = nir_load_var(&b, scan);
      nir_break_if(&b, nir_uge(&b, sg, g));
      for (unsigned n = 0; n < a->count; n++) {
         struct ss_phi *p = &a->phis[n];
         if (!p->carry) continue;
         nir_def *flag = ss_load(&b, partial, S, P, pixel, sg, p->word + p->phi->def.num_components, 1);
         nir_def *v = ss_load(&b, partial, S, P, pixel, sg, p->word, p->phi->def.num_components);
         nir_store_var(&b, seed[n], nir_bcsel(&b, nir_ieq_imm(&b, flag, 0), v, nir_load_var(&b, seed[n])), BITFIELD_MASK(p->phi->def.num_components));
      }
      nir_store_var(&b, scan, nir_iadd_imm(&b, sg, 1), 1);
      nir_pop_loop(&b, NULL);
      for (unsigned n = 0; n < a->count; n++) {
         struct ss_phi *p = &a->phis[n];
         if (!p->carry) continue;
         nir_src_rewrite(&p->entry->src, nir_load_var(&b, seed[n]));
         ss_flag_store(&b, p, nir_imm_false(&b));
      }
   }

   for (unsigned n = 0; n < a->count; n++) {
      struct ss_phi *p = &a->phis[n];
      if (p->reset)
         ss_mark_resets(&b, a, p, p->back->src.ssa, nir_after_block_before_jump(p->back->pred));
      if (!p->carry) continue;
      b.cursor = nir_after_instr(&p->load->instr);
      nir_def *fresh = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, UINT32_MAX - p->field), .align_mul = 4);
      ss_flag_store(&b, p, nir_iand(&b, ss_flag_load(&b, p), nir_ieq_imm(&b, fresh, 0)));
      b.cursor = nir_before_instr(&a->trace->instr);
      nir_store_scratch(&b, nir_imm_int(&b, 0), nir_imm_int(&b, UINT32_MAX - p->field), .write_mask = 1, .align_mul = 4);
      /* Each consumer records taint in its own block, preserving control
       * dependence (a miss path that never reads gBuffer is not tainted). */
      nir_foreach_use_including_if_safe(src, &p->load->def) {
         nir_cf_node *node = nir_src_is_if(src) ? &nir_src_use_if(src)->cf_node : &nir_src_use_instr(src)->block->cf_node;
         if (!ss_inside(node, a->loop)) continue;
         if (!nir_src_is_if(src)) {
            nir_instr *use = nir_src_use_instr(src);
            if (use == &p->phi->instr || use == &p->store->instr) continue;
            b.cursor = use->type == nir_instr_type_phi ?
               nir_after_block_before_jump(list_entry(src, nir_phi_src, src)->pred) : nir_before_instr(use);
         } else {
            b.cursor = nir_before_cf_node(&nir_src_use_if(src)->cf_node);
         }
         ss_flag_store(&b, &taint, nir_ior(&b, ss_flag_load(&b, &taint), ss_flag_load(&b, p)));
      }
   }
   b.cursor = nir_after_cf_node_and_phis(&a->loop->cf_node);
   /* Epilogue-only addressing must not become live across every trace. */
   id = nir_vec3(&b, nir_load_reloc_const_intel(&b, .param_idx = 0),
                          nir_load_reloc_const_intel(&b, .param_idx = 1),
                          nir_load_reloc_const_intel(&b, .param_idx = 2));
   g = nir_umod(&b, nir_channel(&b, id, 0), S);
   if (reducer) {
      S = ss_arg(&b, offsetof(struct ivk_rt_ss_args, S), 32);
      id = nir_load_global_invocation_id(&b, 32);
      g = nir_imm_int(&b, 0);
   }
   nir_def *size = nir_load_ray_launch_size(&b);
   nir_def *w = nir_channel(&b, size, 0), *h = nir_channel(&b, size, 1);
   nir_def *P = nir_imul(&b, nir_u2u64(&b, w), nir_imul(&b, nir_u2u64(&b, h), nir_u2u64(&b, nir_channel(&b, size, 2))));
   if (repair) id = nir_load_ray_launch_id(&b);
   nir_def *pixel = reducer ? nir_load_reloc_const_intel(&b, .param_idx = 3) :
      nir_iadd(&b, repair ? nir_channel(&b, id, 0) : nir_udiv(&b, nir_channel(&b, id, 0), S),
         nir_imul(&b, w, nir_iadd(&b, nir_channel(&b, id, 1), nir_imul(&b, h, nir_channel(&b, id, 2)))));
   nir_def *partial = ss_arg(&b, offsetof(struct ivk_rt_ss_args, partial), 64);

   /* Capture epilogue uses before adding reduction uses. */
   struct util_dynarray uses[SS_MAX_PHIS];
   for (unsigned n = 0; n < a->count; n++) {
      util_dynarray_init(&uses[n], NULL);
      nir_foreach_use_including_if(src, &a->phis[n].phi->def) {
         nir_cf_node *node = nir_src_is_if(src) ? &nir_src_use_if(src)->cf_node : &nir_src_use_instr(src)->block->cf_node;
         if (!ss_inside(node, a->loop)) util_dynarray_append(&uses[n], src);
      }
   }
   if (!reducer) {
      for (unsigned n = 0; n < a->count; n++) {
      struct ss_phi *p = &a->phis[n];
      if (n == a->induction || (repair && p->carry)) continue;
      ss_store(&b, partial, S, P, pixel, g, p->word, &p->phi->def);
      if (p->flag)
         ss_store(&b, partial, S, P, pixel, g, p->word + p->phi->def.num_components, nir_b2i32(&b, ss_flag_load(&b, p)));
   }
   ss_store(&b, partial, S, P, pixel, g, taint_word, nir_b2i32(&b, ss_flag_load(&b, &taint)));
      nir_push_if(&b, nir_imm_true(&b));
      nir_jump(&b, nir_jump_return);
      nir_pop_if(&b, NULL);
      for (unsigned n = 0; n < a->count; n++) util_dynarray_fini(&uses[n]);
      nir_metadata_invalidate(a->nir);
      nir_lower_returns(a->nir);
      nir_opt_dead_cf(a->nir);
      nir_opt_dce(a->nir);
      return;
   }
   /* Dispatch ordering supplies release/acquire between RT and reducer. */
   nir_variable *result[SS_MAX_PHIS] = {0};
   for (unsigned n = 0; n < a->count; n++) {
      struct ss_phi *p = &a->phis[n];
      if (n == a->induction) continue;
      result[n] = nir_local_variable_create(impl, glsl_vector_type(GLSL_TYPE_UINT, p->phi->def.num_components), "ss reduction");
      nir_store_var(&b, result[n], ss_load(&b, partial, S, P, pixel, nir_imm_int(&b, 0), p->word, p->phi->def.num_components), BITFIELD_MASK(p->phi->def.num_components));
   }
   ss_flag_store(&b, &taint, nir_imm_false(&b));
   nir_variable *group = nir_local_variable_create(impl, glsl_uint_type(), "ss reducer group");
   nir_store_var(&b, group, nir_imm_int(&b, 0), 1);
   nir_push_loop(&b);
   nir_def *rg = nir_load_var(&b, group);
   nir_break_if(&b, nir_uge(&b, rg, S));
   nir_def *t = ss_load(&b, partial, S, P, pixel, rg, taint_word, 1);
   ss_flag_store(&b, &taint, nir_ior(&b, ss_flag_load(&b, &taint), nir_ine_imm(&b, t, 0)));
   nir_push_if(&b, nir_ine_imm(&b, rg, 0));
   for (unsigned n = 0; n < a->count; n++) {
      struct ss_phi *p = &a->phis[n];
      if (n == a->induction) continue;
      nir_def *v = ss_load(&b, partial, S, P, pixel, rg, p->word, p->phi->def.num_components);
      nir_def *previous = nir_load_var(&b, result[n]);
      nir_def *combined = p->carry ? v : nir_build_alu2(&b, p->op, previous, v);
      if (p->flag) {
         nir_def *flag = ss_load(&b, partial, S, P, pixel, rg, p->word + p->phi->def.num_components, 1);
         combined = p->carry ? nir_bcsel(&b, nir_ieq_imm(&b, flag, 0), v, previous) :
                              nir_bcsel(&b, nir_ine_imm(&b, flag, 0), v, combined);
      }
      nir_store_var(&b, result[n], combined, BITFIELD_MASK(p->phi->def.num_components));
   }
   nir_pop_if(&b, NULL);
   nir_store_var(&b, group, nir_iadd_imm(&b, rg, 1), 1);
   nir_pop_loop(&b, NULL);
   nir_push_if(&b, ss_flag_load(&b, &taint));
   nir_def *fix_count = ss_arg(&b, offsetof(struct ivk_rt_ss_args, fix_count), 64);
   nir_def *slot = nir_global_atomic(&b, 32, fix_count, nir_imm_int(&b, 1), .atomic_op = nir_atomic_op_iadd);
   nir_def *list = ss_arg(&b, offsetof(struct ivk_rt_ss_args, fix_list), 64);
   nir_store_global(&b, pixel, nir_iadd(&b, list, nir_imul_imm(&b, nir_u2u64(&b, slot), 4)), .write_mask = 1, .align_mul = 4);
   /* The following dispatch re-renders the exact legacy list. */
   nir_jump(&b, nir_jump_return);
   nir_pop_if(&b, NULL);
   for (unsigned n = 0; n < a->count; n++) {
      nir_def *v = n == a->induction ? a->bound : nir_load_var(&b, result[n]);
      util_dynarray_foreach(&uses[n], nir_src *, src) nir_src_rewrite(*src, v);
      util_dynarray_fini(&uses[n]);
   }
   if (reducer) nir_cf_node_remove(&a->loop->cf_node);
   nir_metadata_invalidate(a->nir);
   nir_validate_shader(a->nir, "sample split");
}

bool
ivk_rt_sample_split(struct ivk_rt_pipeline *pipeline, nir_shader *raygen, unsigned *words, nir_shader **reduce, nir_shader **repair)
{
   *repair = NULL;
   struct ss_analysis a = {.nir = raygen};
   a.allowed = _mesa_pointer_hash_table_create(NULL);
   nir_lower_indirect_derefs_to_if_else_trees(raygen, nir_var_function_temp | nir_var_shader_temp, 64);
   nir_lower_vars_to_ssa(raygen);
   nir_opt_copy_prop(raygen); nir_opt_dce(raygen);
   bool valid = ss_analyze(&a);
   if (valid) valid = ss_memory(&a, pipeline);
   unsigned raygens = 0;
   for (unsigned s = 0; valid && s < pipeline->stage_count; s++) {
      nir_shader *nir = pipeline->stages[s].ss_front;
      if (!nir) { valid = ss_reject(&a, "missing pre-lowering stage"); break; }
      if (pipeline->stages[s].canonical == s && nir->info.stage != MESA_SHADER_RAYGEN) {
         /* Analysis snapshots only: make local constant-array reads explicit
          * SSA so unknown-memory conservatism does not fake carry dependence. */
         nir_lower_indirect_derefs_to_if_else_trees(nir, nir_var_function_temp | nir_var_shader_temp, 64);
         nir_lower_vars_to_ssa(nir); nir_opt_copy_prop(nir); nir_opt_dce(nir);
      }
      if (nir->info.stage == MESA_SHADER_RAYGEN) { raygens++; continue; }
      if (nir->info.stage != MESA_SHADER_CLOSEST_HIT && nir->info.stage != MESA_SHADER_MISS) {
         valid = ss_reject(&a, "callable/any-hit/intersection stage"); break;
      }
      nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic) continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_trace_ray) { continue; }
            if (ss_effect(intr)) {
               if (!a.reason && ss_stack_info_enabled()) {
                  fprintf(stderr, "IVK_RT_SSP side_effect stage_index=%u stage=%s intrinsic=%s",
                          s, _mesa_shader_stage_to_string(nir->info.stage),
                          nir_intrinsic_infos[intr->intrinsic].name);
                  if (intr->intrinsic == nir_intrinsic_barrier)
                     fprintf(stderr, " execution_scope=%u memory_scope=%u memory_semantics=0x%x memory_modes=0x%x",
                             nir_intrinsic_execution_scope(intr), nir_intrinsic_memory_scope(intr),
                             nir_intrinsic_memory_semantics(intr), nir_intrinsic_memory_modes(intr));
                  fprintf(stderr, "\n");
               }
               valid = ss_reject(&a, "hit/miss side effect");
               break;
            }
            if (intr->intrinsic == nir_intrinsic_load_deref && nir_deref_mode_is(nir_src_as_deref(intr->src[0]), nir_var_shader_call_data)) {
               unsigned f; nir_variable *v;
               if (!ss_payload_path(nir_src_as_deref(intr->src[0]), &v, &f)) valid = ss_reject(&a, "unrecognized call-data alias");
               for (unsigned n = 0; n < a.count; n++) if (a.phis[n].carry && a.phis[n].field == f && !ss_forward(&intr->def, f, 0))
                  valid = ss_reject(&a, "incoming carry consumer");
            }
            if (intr->intrinsic != nir_intrinsic_store_deref) continue;
            unsigned field; nir_variable *var;
            if (nir_deref_mode_is(nir_src_as_deref(intr->src[0]), nir_var_shader_call_data) &&
                !ss_payload_path(nir_src_as_deref(intr->src[0]), &var, &field)) { valid = ss_reject(&a, "unrecognized incoming store alias"); continue; }
            if (!ss_field(intr->src[0].ssa, &field, &var) || var->data.mode != nir_var_shader_call_data) continue;
            for (unsigned n = 0; n < a.count; n++) {
               struct ss_phi *p = &a.phis[n];
               if (p->carry && p->field == field &&
                   (nir_intrinsic_write_mask(intr) != BITFIELD_MASK(p->phi->def.num_components) ||
                    !ss_final(intr->src[1].ssa, field, 0)))
                  valid = ss_reject(&a, "incoming payload data dependence");
            }
         }
      }
   }
   if (valid && raygens != 1) valid = ss_reject(&a, "requires exactly one raygen stage");
   if (!valid && a.canonical_shape && ss_pipeline_shape(pipeline)) {
      static atomic_flag warned = ATOMIC_FLAG_INIT;
      if (!atomic_flag_test_and_set_explicit(&warned, memory_order_relaxed))
         mesa_logw("instinct: ray tracing pipeline not sample-split (%s); performance may be reduced", a.reason);
   }
   if (valid) {
      pipeline->ss_carry_fields = 0;
      for (unsigned n = 0; n < a.count; n++) if (a.phis[n].carry) pipeline->ss_carry_fields |= 1u << a.phis[n].field;
      *reduce = nir_shader_clone(NULL, raygen);
      struct ss_analysis r = {.nir = *reduce};
      r.allowed = _mesa_pointer_hash_table_create(NULL);
      bool recognized = ss_analyze(&r);
      assert(recognized);
      ss_transform(&r, true, false);
      _mesa_hash_table_destroy(r.allowed, NULL);
      *repair = nir_shader_clone(NULL, raygen);
      struct ss_analysis fix = {.nir = *repair};
      fix.allowed = _mesa_pointer_hash_table_create(NULL);
      recognized = ss_analyze(&fix);
      assert(recognized);
      ss_transform(&fix, false, true);
      _mesa_hash_table_destroy(fix.allowed, NULL);
      ss_transform(&a, false, false);
      *words = a.words;
   }
   _mesa_hash_table_destroy(a.allowed, NULL);
   return valid;
}
