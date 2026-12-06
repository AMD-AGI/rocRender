/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * Copyright © 2024 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

/* Software intersections adapted from lavapipe (Valve, MIT).
 * Mesa shader-call continuations run in a per-ray compute state machine.
 */
#include "ivk_rt_pipeline.h"
#include "ivk_acceleration_structure.h"
#include "ivk_nir.h"
#include "ivk_shader.h"
#include "ivk_cmd_buffer.h"
#include "ivk_descriptor_set.h"
#include "ivk_entrypoints.h"
#include "ir_debug.h"
#include "ir_target.h"
#include "vk_pipeline_layout.h"
#include "compiler/spirv/spirv.h"
#include "util/hash_table.h"
#include "util/u_math.h"
#include "nir_serialize.h"
#include "util/blob.h"

/* Bound traversal parking so long shading chains cannot stall parked lanes. */
#define IVK_RT_PARK_MAX 8
/* rt_trace_ray call index of a trace executed in place (ivk_inline_trace). */
#define IVK_RT_INLINE_TRACE 0xFFFFu

static bool
ivk_lower_ray_tracing_derefs(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);

   bool progress = false;

   nir_builder _b = nir_builder_at(nir_before_impl(impl));
   nir_builder *b = &_b;

   nir_def *arg_offset = nir_load_shader_call_data_offset_lvp(b);

   nir_foreach_block (block, impl) {
      nir_foreach_instr_safe (instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;

         nir_deref_instr *deref = nir_instr_as_deref(instr);
         if (!nir_deref_mode_is_one_of(deref, nir_var_shader_call_data |
                                       nir_var_ray_hit_attrib))
            continue;

         bool is_shader_call_data = nir_deref_mode_is(deref, nir_var_shader_call_data);

         deref->modes = nir_var_shader_temp;
         progress = true;

         if (deref->deref_type == nir_deref_type_var) {
            b->cursor = nir_before_instr(&deref->instr);
            nir_def *offset = is_shader_call_data ? arg_offset : nir_imm_int(b, 0);
            nir_deref_instr *replacement =
               nir_build_deref_cast(b, offset, nir_var_shader_temp, deref->var->type, 0);
            nir_def_replace(&deref->def, &replacement->def);
         }
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

static bool
ivk_move_ray_tracing_intrinsic(nir_builder *b, nir_intrinsic_instr *instr, void *data)
{
   switch (instr->intrinsic) {
   case nir_intrinsic_load_shader_record_ptr:
   case nir_intrinsic_load_ray_flags:
   case nir_intrinsic_load_ray_object_origin:
   case nir_intrinsic_load_ray_world_origin:
   case nir_intrinsic_load_ray_t_min:
   case nir_intrinsic_load_ray_object_direction:
   case nir_intrinsic_load_ray_world_direction:
   case nir_intrinsic_load_ray_t_max:
      nir_instr_move(nir_before_impl(b->impl), &instr->instr);
      return true;
   default:
      return false;
   }
}

static nir_def *
ivk_load_trace_ray_command_field(nir_builder *b, uint32_t command_offset,
                                 uint32_t num_components, uint32_t bit_size)
{
   nir_def *value = nir_load_ubo(b, num_components, bit_size, nir_imm_int(b, 0),
                        nir_imm_int(b, sizeof(struct ir_descriptor_root) + command_offset),
                        .align_mul = 4, .range = sizeof(VkTraceRaysIndirectCommand2KHR));
   if (command_offset == offsetof(VkTraceRaysIndirectCommand2KHR, width)) {
      nir_def *address = nir_load_ubo(b, 1, 64, nir_imm_int(b, 0),
         nir_imm_int(b, sizeof(struct ir_descriptor_root) + sizeof(VkTraceRaysIndirectCommand2KHR)),
         .align_mul = 8, .range = 8);
      nir_variable *size = nir_local_variable_create(b->impl, glsl_vector_type(GLSL_TYPE_UINT, 3), "trace dimensions");
      nir_store_var(b, size, value, 7);
      nir_push_if(b, nir_ine_imm(b, address, 0));
      nir_store_var(b, size, nir_load_global(b, num_components, bit_size, address, .align_mul = 4), 7);
      nir_pop_if(b, NULL);
      value = nir_load_var(b, size);
   }
   return value;
}

nir_def *
ivk_ss_arg(nir_builder *b, unsigned offset, unsigned bits)
{
   unsigned base = sizeof(struct ir_descriptor_root) +
      sizeof(VkTraceRaysIndirectCommand2KHR) + sizeof(uint64_t);
   return nir_load_ubo(b, 1, bits, nir_imm_int(b, 0), nir_imm_int(b, base + offset),
                       .align_mul = bits / 8, .range = bits / 8);
}

static nir_def *
ivk_ss_launch_id(nir_builder *b, enum ivk_rt_variant_mode mode)
{
   nir_def *id = nir_load_global_invocation_id(b, 32);
   if (mode == IVK_RT_VARIANT_LEGACY)
      return id;
   nir_def *x = nir_channel(b, id, 0);
   if (mode == IVK_RT_VARIANT_SPLIT)
      return nir_vec3(b, nir_udiv(b, x, ivk_ss_arg(b, offsetof(struct ivk_rt_ss_args, S), 32)),
                      nir_channel(b, id, 1), nir_channel(b, id, 2));
   nir_def *list = ivk_ss_arg(b, mode == IVK_RT_VARIANT_REDUCE_LIST ? offsetof(struct ivk_rt_ss_args, input_list) : offsetof(struct ivk_rt_ss_args, fix_list), 64);
   if (mode == IVK_RT_VARIANT_REPAIR) x = nir_udiv(b, x, ivk_ss_arg(b, offsetof(struct ivk_rt_ss_args, S), 32));
   nir_def *p = mode == IVK_RT_VARIANT_REDUCE ? x : nir_load_global(b, 1, 32, nir_iadd(b, list, nir_imul_imm(b, nir_u2u64(b, x), 4)), .align_mul = 4);
   nir_def *size = ivk_load_trace_ray_command_field(b, offsetof(VkTraceRaysIndirectCommand2KHR, width), 3, 32);
   nir_def *w = nir_channel(b, size, 0), *h = nir_channel(b, size, 1);
   nir_def *yz = nir_udiv(b, p, w);
   return nir_vec3(b, nir_umod(b, p, w), nir_umod(b, yz, h), nir_udiv(b, yz, h));
}

struct ivk_sbt_entry {
   nir_def *value;
   nir_def *shader_record_ptr;
};

/* region: the command's SBT region fields, already loaded (or NULL). */
static struct ivk_sbt_entry
ivk_load_sbt_entry_region(nir_builder *b, nir_def *index, uint32_t command_offset,
                          uint32_t index_offset, nir_def *region)
{
   nir_def *addr;
   if (index && region) {
      addr = nir_pack_64_2x32_split(b, nir_channel(b, region, 0), nir_channel(b, region, 1));
      addr = nir_iadd(b, addr, nir_u2u64(b, nir_imul(b, index, nir_channel(b, region, 4))));
   } else if (index && !ir_debug(IR_DEBUG_NO_RT_LATENCY)) {
      /* Address, size and stride in one load: every command field load is
       * a chain of dependent descriptor-root loads, and hit SBT lookups sit
       * on the traversal's any-hit and intersection path. */
      nir_def *region = ivk_load_trace_ray_command_field(b, command_offset, 5, 32);
      addr = nir_pack_64_2x32_split(b, nir_channel(b, region, 0), nir_channel(b, region, 1));
      /* The 32 high bits of stride can be ignored. */
      addr = nir_iadd(b, addr, nir_u2u64(b, nir_imul(b, index, nir_channel(b, region, 4))));
   } else {
      addr = ivk_load_trace_ray_command_field(b, command_offset, 1, 64);
      if (index) {
         /* The 32 high bits of stride can be ignored. */
         nir_def *stride = ivk_load_trace_ray_command_field(
            b, command_offset + sizeof(VkDeviceSize) * 2, 1, 32);
         addr = nir_iadd(b, addr, nir_u2u64(b, nir_imul(b, index, stride)));
      }
   }

   return (struct ivk_sbt_entry) {
      .value = nir_load_global(b, 1, 32, nir_iadd_imm(b, addr, index_offset)),
      .shader_record_ptr = nir_iadd_imm(b, addr, IVK_RAY_TRACING_GROUP_HANDLE_SIZE),
   };
}

static struct ivk_sbt_entry
ivk_load_sbt_entry(nir_builder *b, nir_def *index,
                   uint32_t command_offset, uint32_t index_offset)
{
   return ivk_load_sbt_entry_region(b, index, command_offset, index_offset, NULL);
}

struct ivk_ray_traversal_state {
   nir_variable *origin;
   nir_variable *dir;
   nir_variable *inv_dir;
   nir_variable *bvh_base;
   nir_variable *current_node;
   nir_variable *stack_base;
   nir_variable *stack_ptr;
   nir_variable *stack;
   nir_variable *lds_stack;
   nir_variable *hit;

   nir_variable *instance_addr;
   nir_variable *sbt_offset_and_flags;
};

struct ivk_ray_tracing_state {
   nir_variable *bvh_base;
   nir_variable *flags;
   nir_variable *cull_mask;
   nir_variable *sbt_offset;
   nir_variable *sbt_stride;
   nir_variable *miss_index;
   nir_variable *origin;
   nir_variable *tmin;
   nir_variable *dir;
   nir_variable *tmax;

   nir_variable *instance_addr;
   nir_variable *primitive_addr;
   nir_variable *primitive_id;
   nir_variable *geometry_id_and_flags;
   nir_variable *hit_kind;
   nir_variable *sbt_index;

   nir_variable *shader_record_ptr;
   nir_variable *stack_ptr;
   nir_variable *shader_call_data_offset;

   nir_variable *accept;
   nir_variable *terminate;
   nir_variable *opaque;

   nir_variable *ahit_valid, *ahit_instance, *ahit_record, *ahit_geometry, *ahit_kind;
   nir_variable *ahit_accept, *ahit_terminate;

   struct ivk_ray_traversal_state traversal;
};

struct ivk_ray_tracing_pipeline_compiler {
   struct ivk_rt_pipeline *pipeline;
   VkPipelineCreateFlags2KHR flags;

   struct ivk_ray_tracing_state state;

   struct hash_table *functions;

   uint32_t raygen_size;
   uint32_t ahit_size;
   uint32_t chit_size;
   uint32_t miss_size;
   uint32_t isec_size;
   uint32_t callable_size;
   nir_variable *next_pc;
   nir_variable *call_depth;
   nir_variable *return_pc;
   nir_variable *return_sp;
   nir_variable *return_payload;
   uint32_t current_resume;
   uint32_t current_frame;
   uint32_t traversal_pc;
   nir_variable *ss_fresh[32];
   enum ivk_rt_variant_mode ss_mode;
   /* Legacy variant: the logical launch id (persistent lanes take several). */
   nir_variable *launch_id;
   /* INSTINCT_DEBUG=rtstats lane counters (IVK_RT_STAT_*), NULL otherwise. */
   nir_variable *stats[IVK_RT_STAT_COUNT];
   /* Suspendable traversal: lane has an unfinished traversal / left it this time. */
   nir_variable *trav_live, *trav_suspended;
   unsigned suspend_percent;
   /* Hit SBT region (address lo/hi, size lo/hi, stride) loaded before a
    * pipeline traversal loop, for its any-hit/intersection lookups. */
   nir_def *hit_sbt_region;
   /* The pipeline (non-inline) traversal loop, for ivk_rt_hoist_root_loads. */
   nir_loop *traversal_loop;
   /* Register-capped (IR_KERNEL_RT_LEAN) variant. */
   bool lean;
};

static uint32_t
ivk_ray_tracing_pipeline_compiler_get_stack_size(
   struct ivk_ray_tracing_pipeline_compiler *compiler, nir_function *function)
{
   hash_table_foreach(compiler->functions, entry) {
      if (entry->data == function) {
         const nir_shader *shader = entry->key;
         return shader->scratch_size;
      }
   }
   return 0;
}

static void
ivk_ray_tracing_state_init(nir_shader *nir, struct ivk_ray_tracing_pipeline_compiler *compiler)
{
   struct ivk_ray_tracing_state *state = &compiler->state;

   state->bvh_base = nir_variable_create(nir, nir_var_shader_temp, glsl_uint64_t_type(), "bvh_base");
   state->flags = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "flags");
   state->cull_mask = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "cull_mask");
   state->sbt_offset = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "sbt_offset");
   state->sbt_stride = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "sbt_stride");
   state->miss_index = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "miss_index");
   state->origin = nir_variable_create(nir, nir_var_shader_temp, glsl_vec_type(3), "origin");
   state->tmin = nir_variable_create(nir, nir_var_shader_temp, glsl_float_type(), "tmin");
   state->dir = nir_variable_create(nir, nir_var_shader_temp, glsl_vec_type(3), "dir");
   state->tmax = nir_variable_create(nir, nir_var_shader_temp, glsl_float_type(), "tmax");

   state->instance_addr = nir_variable_create(nir, nir_var_shader_temp, glsl_uint64_t_type(), "instance_addr");
   state->primitive_id = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "primitive_id");
   state->geometry_id_and_flags = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "geometry_id_and_flags");
   state->hit_kind = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "hit_kind");
   state->sbt_index = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "sbt_index");

   state->shader_record_ptr = nir_variable_create(nir, nir_var_shader_temp, glsl_uint64_t_type(), "shader_record_ptr");
   state->stack_ptr = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "stack_ptr");
   state->shader_call_data_offset = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "shader_call_data_offset");

   state->accept = nir_variable_create(nir, nir_var_shader_temp, glsl_bool_type(), "accept");
   state->terminate = nir_variable_create(nir, nir_var_shader_temp, glsl_bool_type(), "terminate");
   state->opaque = nir_variable_create(nir, nir_var_shader_temp, glsl_bool_type(), "opaque");

   if (compiler->pipeline->ahit_memo) {
      state->ahit_valid = nir_variable_create(nir, nir_var_shader_temp, glsl_bool_type(), "ahit_valid");
      state->ahit_instance = nir_variable_create(nir, nir_var_shader_temp, glsl_uint64_t_type(), "ahit_instance");
      state->ahit_record = nir_variable_create(nir, nir_var_shader_temp, glsl_uint64_t_type(), "ahit_record");
      state->ahit_geometry = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "ahit_geometry");
      state->ahit_kind = nir_variable_create(nir, nir_var_shader_temp, glsl_uint_type(), "ahit_kind");
      state->ahit_accept = nir_variable_create(nir, nir_var_shader_temp, glsl_bool_type(), "ahit_accept");
      state->ahit_terminate = nir_variable_create(nir, nir_var_shader_temp, glsl_bool_type(), "ahit_terminate");
   }

   struct ivk_device *device = container_of(compiler->pipeline->vk.base.device, struct ivk_device, vk);
   if (device->vk.enabled_features.rayTracingPositionFetch)
      state->primitive_addr = nir_variable_create(nir, nir_var_shader_temp, glsl_uint64_t_type(), "primitive_addr");
}

static void
ivk_ray_traversal_state_init(nir_function_impl *impl, struct ivk_ray_traversal_state *state)
{
   state->origin = nir_local_variable_create(impl, glsl_vec_type(3), "traversal.origin");
   state->dir = nir_local_variable_create(impl, glsl_vec_type(3), "traversal.dir");
   state->inv_dir = nir_local_variable_create(impl, glsl_vec_type(3), "traversal.inv_dir");
   state->bvh_base = nir_local_variable_create(impl, glsl_uint64_t_type(), "traversal.bvh_base");
   state->current_node = nir_local_variable_create(impl, glsl_uint_type(), "traversal.current_node");
   state->stack_base = nir_local_variable_create(impl, glsl_uint_type(), "traversal.stack_base");
   state->stack_ptr = nir_local_variable_create(impl, glsl_uint_type(), "traversal.stack_ptr");
   state->stack = nir_local_variable_create(impl, glsl_array_type(glsl_uint_type(), ivk_bvh_stack_entries(), 0), "traversal.stack");
   state->lds_stack = ivk_rt_create_lds_stack(impl->function->shader);
   state->hit = nir_local_variable_create(impl, glsl_bool_type(), "traversal.hit");

   state->instance_addr = nir_local_variable_create(impl, glsl_uint64_t_type(), "traversal.instance_addr");
   state->sbt_offset_and_flags = nir_local_variable_create(impl, glsl_uint_type(), "traversal.sbt_offset_and_flags");
}

static bool ivk_lower_ray_tracing_instr(nir_builder *b, nir_instr *instr, void *data);

static void
ivk_call_ray_tracing_stage_sync(nir_builder *b, struct ivk_ray_tracing_pipeline_compiler *compiler, nir_shader *stage,
                                bool synchronous);
static void
ivk_call_ray_tracing_stage(nir_builder *b, struct ivk_ray_tracing_pipeline_compiler *compiler, nir_shader *stage)
{
   ivk_call_ray_tracing_stage_sync(b, compiler, stage, false);
}
/* synchronous: call the stage as a function (any-hit/intersection always; a
 * miss shader without shader calls for an inline trace). */
static void
ivk_call_ray_tracing_stage_sync(nir_builder *b, struct ivk_ray_tracing_pipeline_compiler *compiler, nir_shader *stage,
                                bool synchronous)
{
   if (!synchronous && stage->info.stage != MESA_SHADER_ANY_HIT && stage->info.stage != MESA_SHADER_INTERSECTION) {
      for (uint32_t i = 0; i < compiler->pipeline->stage_count; i++)
         if (compiler->pipeline->stages[i].nir == stage) {
            nir_store_var(b, compiler->next_pc, nir_imm_int(b, compiler->pipeline->stages[i].pc), 1);
            return;
         }
      UNREACHABLE("unknown RT stage");
   }
   nir_function *function;

   struct hash_entry *entry = _mesa_hash_table_search(compiler->functions, stage);
   if (entry) {
      function = entry->data;
   } else {
      nir_function_impl *stage_entrypoint = nir_shader_get_entrypoint(stage);
      nir_function_impl *copy = nir_function_impl_clone(b->shader, stage_entrypoint);

      struct hash_table *var_remap = _mesa_pointer_hash_table_create(NULL);

      nir_foreach_block(block, copy) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;

            nir_deref_instr *deref = nir_instr_as_deref(instr);
            if (deref->deref_type != nir_deref_type_var ||
                deref->var->data.mode == nir_var_function_temp)
               continue;

            struct hash_entry *entry =
               _mesa_hash_table_search(var_remap, deref->var);
            if (!entry) {
               nir_variable *new_var = nir_variable_clone(deref->var, b->shader);
               nir_shader_add_variable(b->shader, new_var);
               entry = _mesa_hash_table_insert(var_remap,
                                               deref->var, new_var);
            }
            deref->var = entry->data;
         }
      }

      function = nir_function_create(
         b->shader, _mesa_shader_stage_to_string(stage->info.stage));
      nir_function_set_impl(function, copy);
      nir_builder lower = nir_builder_create(copy);
      nir_foreach_block(block, copy) {
         nir_foreach_instr_safe(instr, block)
            ivk_lower_ray_tracing_instr(&lower, instr, compiler);
      }

      ralloc_free(var_remap);

      _mesa_hash_table_insert(compiler->functions, stage, function);
   }

   nir_build_call(b, function, 0, NULL);

   switch(stage->info.stage) {
   case MESA_SHADER_RAYGEN:
      compiler->raygen_size = MAX2(compiler->raygen_size, stage->scratch_size);
      break;
   case MESA_SHADER_ANY_HIT:
      compiler->ahit_size = MAX2(compiler->ahit_size, stage->scratch_size);
      break;
   case MESA_SHADER_CLOSEST_HIT:
      compiler->chit_size = MAX2(compiler->chit_size, stage->scratch_size);
      break;
   case MESA_SHADER_MISS:
      compiler->miss_size = MAX2(compiler->miss_size, stage->scratch_size);
      break;
   case MESA_SHADER_INTERSECTION:
      compiler->isec_size = MAX2(compiler->isec_size, stage->scratch_size);
      break;
   case MESA_SHADER_CALLABLE:
      compiler->callable_size = MAX2(compiler->callable_size, stage->scratch_size);
      break;
   default:
      UNREACHABLE("Invalid ray tracing stage");
      break;
   }
}

static void
ivk_execute_callable(nir_builder *b, struct ivk_ray_tracing_pipeline_compiler *compiler,
                     nir_intrinsic_instr *instr)
{
   struct ivk_ray_tracing_state *state = &compiler->state;

   nir_def *sbt_index = instr->src[0].ssa;
   nir_def *payload = instr->src[1].ssa;

   struct ivk_sbt_entry callable_entry = ivk_load_sbt_entry(
      b,
      sbt_index,
      offsetof(VkTraceRaysIndirectCommand2KHR, callableShaderBindingTableAddress),
      offsetof(struct ivk_ray_tracing_group_handle, recursive));
   nir_store_var(b, compiler->state.shader_record_ptr, callable_entry.shader_record_ptr, 0x1);

   uint32_t stack_size = compiler->current_frame;
   nir_def *stack_ptr = nir_load_var(b, state->stack_ptr);
   nir_def *depth = nir_load_var(b, compiler->call_depth);
   nir_store_deref(b, nir_build_deref_array(b, nir_build_deref_var(b, compiler->return_pc), depth), nir_imm_int(b, compiler->current_resume), 1);
   nir_store_deref(b, nir_build_deref_array(b, nir_build_deref_var(b, compiler->return_sp), depth), stack_ptr, 1);
   nir_store_deref(b, nir_build_deref_array(b, nir_build_deref_var(b, compiler->return_payload), depth), nir_load_var(b, state->shader_call_data_offset), 1);
   nir_store_var(b, compiler->call_depth, nir_iadd_imm(b, depth, 1), 1);
   nir_store_var(b, state->stack_ptr, nir_iadd_imm(b, stack_ptr, stack_size), 0x1);

   nir_store_var(b, state->shader_call_data_offset, nir_iadd_imm(b, payload, -stack_size), 0x1);

   nir_store_var(b, compiler->next_pc, callable_entry.value, 1);


}

struct ivk_lower_isec_intrinsic_state {
   struct ivk_ray_tracing_pipeline_compiler *compiler;
   nir_shader *ahit;
};

static bool
ivk_lower_isec_intrinsic(nir_builder *b, nir_intrinsic_instr *instr, void *data)
{
   if (instr->intrinsic != nir_intrinsic_report_ray_intersection)
      return false;

   struct ivk_lower_isec_intrinsic_state *isec_state = data;
   struct ivk_ray_tracing_pipeline_compiler *compiler = isec_state->compiler;
   struct ivk_ray_tracing_state *state = &compiler->state;

   b->cursor = nir_after_instr(&instr->instr);

   nir_def *t = instr->src[0].ssa;
   nir_def *hit_kind = instr->src[1].ssa;

   nir_def *prev_accept = nir_load_var(b, state->accept);
   nir_def *prev_tmax = nir_load_var(b, state->tmax);
   nir_def *prev_hit_kind = nir_load_var(b, state->hit_kind);

   nir_variable *commit = nir_local_variable_create(b->impl, glsl_bool_type(), "commit");
   nir_store_var(b, commit, nir_imm_false(b), 0x1);

   nir_def *in_range = nir_iand(b, nir_fge(b, t, nir_load_var(b, state->tmin)), nir_fge(b, nir_load_var(b, state->tmax), t));
   nir_def *terminated = nir_iand(b, nir_load_var(b, state->terminate), nir_load_var(b, state->accept));
   nir_push_if(b, nir_iand(b, in_range, nir_inot(b, terminated)));
   {
      nir_store_var(b, state->accept, nir_imm_true(b), 0x1);

      nir_store_var(b, state->tmax, t, 1);
      nir_store_var(b, state->hit_kind, hit_kind, 1);

      if (isec_state->ahit) {
         nir_def *prev_terminate = nir_load_var(b, state->terminate);
         nir_store_var(b, state->terminate, nir_imm_false(b), 0x1);

         nir_push_if(b, nir_inot(b, nir_load_var(b, state->opaque)));
         {
            ivk_call_ray_tracing_stage(b, compiler, isec_state->ahit);
         }
         nir_pop_if(b, NULL);

         nir_def *terminate = nir_load_var(b, state->terminate);
         nir_store_var(b, state->terminate, nir_ior(b, terminate, prev_terminate), 0x1);

         nir_push_if(b, terminate);
         nir_jump(b, nir_jump_return);
         nir_pop_if(b, NULL);
      }

      nir_push_if(b, nir_load_var(b, state->accept));
      {
         nir_store_var(b, commit, nir_imm_true(b), 0x1);
      }
      nir_push_else(b, NULL);
      {
         nir_store_var(b, state->accept, prev_accept, 0x1);
         nir_store_var(b, state->tmax, prev_tmax, 1);
         nir_store_var(b, state->hit_kind, prev_hit_kind, 1);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   nir_def_replace(&instr->def, nir_load_var(b, commit));

   return true;
}

static void
ivk_handle_aabb_intersection(nir_builder *b, struct ivk_leaf_intersection *intersection,
                             const struct ivk_ray_traversal_args *args,
                             const struct ivk_ray_flags *ray_flags)
{
   struct ivk_ray_tracing_pipeline_compiler *compiler = args->data;
   struct ivk_ray_tracing_state *state = &compiler->state;

   bool has_isec = false;
   for (uint32_t i = 0; i < compiler->pipeline->group_count; i++) {
      struct ivk_ray_tracing_group *group = compiler->pipeline->groups + i;
      if (group->isec_index != VK_SHADER_UNUSED_KHR) {
         has_isec = true;
         break;
      }
   }

   if (!has_isec)
      return;

   nir_store_var(b, state->accept, nir_imm_false(b), 0x1);
   nir_store_var(b, state->terminate, ray_flags->terminate_on_first_hit, 0x1);
   nir_store_var(b, state->opaque, intersection->opaque, 0x1);

   nir_def *prev_instance_addr = nir_load_var(b, state->instance_addr);
   nir_def *prev_primitive_id = nir_load_var(b, state->primitive_id);
   nir_def *prev_geometry_id_and_flags = nir_load_var(b, state->geometry_id_and_flags);

   nir_store_var(b, state->instance_addr, nir_load_var(b, state->traversal.instance_addr), 0x1);
   nir_store_var(b, state->primitive_id, intersection->primitive_id, 0x1);
   nir_store_var(b, state->geometry_id_and_flags, intersection->geometry_id_and_flags, 0x1);

   nir_def *geometry_id = nir_iand_imm(b, intersection->geometry_id_and_flags, IVK_GEOMETRY_INDEX_MASK);
   nir_def *sbt_index =
      nir_iadd(b,
               nir_iadd(b, nir_load_var(b, state->sbt_offset),
                        nir_iand_imm(b, nir_load_var(b, state->traversal.sbt_offset_and_flags), IVK_INSTANCE_SBT_OFFSET_MASK)),
               nir_imul(b, nir_load_var(b, state->sbt_stride), geometry_id));

   struct ivk_sbt_entry isec_entry = ivk_load_sbt_entry_region(
      b,
      sbt_index,
      offsetof(VkTraceRaysIndirectCommand2KHR, hitShaderBindingTableAddress),
      offsetof(struct ivk_ray_tracing_group_handle, index),
      compiler->hit_sbt_region);
   nir_store_var(b, compiler->state.shader_record_ptr, isec_entry.shader_record_ptr, 0x1);

   for (uint32_t i = 0; i < compiler->pipeline->group_count; i++) {
      struct ivk_ray_tracing_group *group = compiler->pipeline->groups + i;
      if (group->isec_index == VK_SHADER_UNUSED_KHR)
         continue;

      nir_shader *stage = compiler->pipeline->stages[group->isec_index].nir;

      nir_push_if(b, nir_ieq_imm(b, isec_entry.value, group->handle.index));
      ivk_call_ray_tracing_stage(b, compiler, stage);
      nir_pop_if(b, NULL);

      nir_shader *ahit_stage = NULL;
      if (group->ahit_index != VK_SHADER_UNUSED_KHR)
         ahit_stage = compiler->pipeline->stages[group->ahit_index].nir;

      struct ivk_lower_isec_intrinsic_state isec_state = {
         .compiler = compiler,
         .ahit = ahit_stage,
      };
      nir_shader_intrinsics_pass(b->shader, ivk_lower_isec_intrinsic,
                                 nir_metadata_none, &isec_state);
   }

   nir_push_if(b, nir_load_var(b, state->accept));
   {
      nir_store_var(b, state->sbt_index, sbt_index, 0x1);
      nir_store_var(b, state->traversal.hit, nir_imm_true(b), 0x1);

      if (!ir_debug(IR_DEBUG_NO_RT_LATENCY)) {
         /* Leave through the loop's own exit: an empty stack and no current
          * node end the traversal at the next iteration's top. One exit edge
          * fewer means fewer exec-mask merges in every iteration. */
         nir_push_if(b, nir_load_var(b, state->terminate));
         nir_store_var(b, state->traversal.stack_ptr, nir_imm_int(b, 0), 0x1);
         nir_store_var(b, state->traversal.current_node, nir_imm_int(b, IVK_BVH_INVALID_NODE), 0x1);
         nir_pop_if(b, NULL);
      } else {
         nir_break_if(b, nir_load_var(b, state->terminate));
      }
   }
   nir_push_else(b, NULL);
   {
      nir_store_var(b, state->instance_addr, prev_instance_addr, 0x1);
      nir_store_var(b, state->primitive_id, prev_primitive_id, 0x1);
      nir_store_var(b, state->geometry_id_and_flags, prev_geometry_id_and_flags, 0x1);
   }
   nir_pop_if(b, NULL);
}

static void
ivk_handle_triangle_intersection(nir_builder *b,
                                 struct ivk_triangle_intersection *intersection,
                                 const struct ivk_ray_traversal_args *args,
                                 const struct ivk_ray_flags *ray_flags)
{
   struct ivk_ray_tracing_pipeline_compiler *compiler = args->data;
   struct ivk_ray_tracing_state *state = &compiler->state;

   nir_store_var(b, state->accept, nir_imm_true(b), 0x1);
   nir_store_var(b, state->terminate, ray_flags->terminate_on_first_hit, 0x1);

   nir_def *barycentrics_offset = nir_load_var(b, state->stack_ptr);

   nir_def *prev_tmax = nir_load_var(b, state->tmax);
   nir_def *prev_instance_addr = nir_load_var(b, state->instance_addr);
   nir_def *prev_primitive_id = nir_load_var(b, state->primitive_id);
   nir_def *prev_geometry_id_and_flags = nir_load_var(b, state->geometry_id_and_flags);
   nir_def *prev_hit_kind = nir_load_var(b, state->hit_kind);
   nir_def *prev_barycentrics = nir_load_scratch(b, 2, 32, barycentrics_offset);

   nir_store_var(b, state->tmax, intersection->t, 0x1);
   nir_store_var(b, state->instance_addr, nir_load_var(b, state->traversal.instance_addr), 0x1);
   nir_store_var(b, state->primitive_id, intersection->base.primitive_id, 0x1);
   nir_store_var(b, state->geometry_id_and_flags, intersection->base.geometry_id_and_flags, 0x1);
   nir_store_var(b, state->hit_kind,
                 nir_bcsel(b, intersection->frontface, nir_imm_int(b, 0xFE), nir_imm_int(b, 0xFF)), 0x1);

   nir_def *prev_primitive_addr = NULL;
   if (state->primitive_addr) {
      prev_primitive_addr = nir_load_var(b, state->primitive_addr);
      nir_store_var(b, state->primitive_addr, intersection->base.node_addr, 0x1);
   }

   nir_store_scratch(b, intersection->barycentrics, barycentrics_offset);

   nir_def *geometry_id = nir_iand_imm(b, intersection->base.geometry_id_and_flags, IVK_GEOMETRY_INDEX_MASK);
   nir_def *sbt_index =
      nir_iadd(b,
               nir_iadd(b, nir_load_var(b, state->sbt_offset),
                        nir_iand_imm(b, nir_load_var(b, state->traversal.sbt_offset_and_flags), IVK_INSTANCE_SBT_OFFSET_MASK)),
               nir_imul(b, nir_load_var(b, state->sbt_stride), geometry_id));

   nir_push_if(b, nir_inot(b, intersection->base.opaque));
   {
      struct ivk_sbt_entry ahit_entry = ivk_load_sbt_entry_region(
         b,
         sbt_index,
         offsetof(VkTraceRaysIndirectCommand2KHR, hitShaderBindingTableAddress),
         offsetof(struct ivk_ray_tracing_group_handle, ahit),
         compiler->hit_sbt_region);
      nir_store_var(b, compiler->state.shader_record_ptr, ahit_entry.shader_record_ptr, 0x1);

      for (uint32_t i = 0; i < compiler->pipeline->stage_count; i++) {
         struct ivk_rt_stage *stage = compiler->pipeline->stages + i;
         if (stage->canonical != i || stage->nir->info.stage != MESA_SHADER_ANY_HIT)
            continue;

         nir_push_if(b, nir_ieq_imm(b, ahit_entry.value, i + 1));
         if (state->ahit_valid && stage->ahit_memo_eligible) {
            nir_def *instance = nir_load_var(b, state->traversal.instance_addr);
            nir_def *kind = nir_load_var(b, state->hit_kind);
            nir_def *match = nir_iand(b, nir_load_var(b, state->ahit_valid),
               nir_iand(b, nir_ieq(b, instance, nir_load_var(b, state->ahit_instance)),
               nir_iand(b, nir_ieq(b, geometry_id, nir_load_var(b, state->ahit_geometry)),
               nir_iand(b, nir_ieq(b, kind, nir_load_var(b, state->ahit_kind)),
                           nir_ieq(b, ahit_entry.shader_record_ptr, nir_load_var(b, state->ahit_record))))));
            nir_push_if(b, match);
            nir_store_var(b, state->accept, nir_load_var(b, state->ahit_accept), 1);
            nir_store_var(b, state->terminate, nir_load_var(b, state->ahit_terminate), 1);
            nir_push_else(b, NULL);
            ivk_call_ray_tracing_stage(b, compiler, stage->nir);
            nir_store_var(b, state->ahit_instance, instance, 1);
            nir_store_var(b, state->ahit_geometry, geometry_id, 1);
            nir_store_var(b, state->ahit_kind, kind, 1);
            nir_store_var(b, state->ahit_record, ahit_entry.shader_record_ptr, 1);
            nir_store_var(b, state->ahit_accept, nir_load_var(b, state->accept), 1);
            nir_store_var(b, state->ahit_terminate, nir_load_var(b, state->terminate), 1);
            nir_store_var(b, state->ahit_valid, nir_imm_true(b), 1);
            nir_pop_if(b, NULL);
         } else {
            ivk_call_ray_tracing_stage(b, compiler, stage->nir);
         }
         nir_pop_if(b, NULL);
      }
   }
   nir_pop_if(b, NULL);

   nir_push_if(b, nir_load_var(b, state->accept));
   {
      nir_store_var(b, state->sbt_index, sbt_index, 0x1);
      nir_store_var(b, state->traversal.hit, nir_imm_true(b), 0x1);

      if (!ir_debug(IR_DEBUG_NO_RT_LATENCY)) {
         /* Leave through the loop's own exit: an empty stack and no current
          * node end the traversal at the next iteration's top. One exit edge
          * fewer means fewer exec-mask merges in every iteration. */
         nir_push_if(b, nir_load_var(b, state->terminate));
         nir_store_var(b, state->traversal.stack_ptr, nir_imm_int(b, 0), 0x1);
         nir_store_var(b, state->traversal.current_node, nir_imm_int(b, IVK_BVH_INVALID_NODE), 0x1);
         nir_pop_if(b, NULL);
      } else {
         nir_break_if(b, nir_load_var(b, state->terminate));
      }
   }
   nir_push_else(b, NULL);
   {
      nir_store_var(b, state->tmax, prev_tmax, 0x1);
      nir_store_var(b, state->instance_addr, prev_instance_addr, 0x1);
      nir_store_var(b, state->primitive_id, prev_primitive_id, 0x1);
      nir_store_var(b, state->geometry_id_and_flags, prev_geometry_id_and_flags, 0x1);
      nir_store_var(b, state->hit_kind, prev_hit_kind, 0x1);
      nir_store_scratch(b, prev_barycentrics, barycentrics_offset);
      if (state->primitive_addr)
         nir_store_var(b, state->primitive_addr, prev_primitive_addr, 0x1);
   }
   nir_pop_if(b, NULL);
}

static void
ivk_trace_ray(nir_builder *b, struct ivk_ray_tracing_pipeline_compiler *compiler,
              nir_intrinsic_instr *instr)
{
   struct ivk_ray_tracing_state *state = &compiler->state;

   nir_def *accel_struct = instr->src[0].ssa;
   nir_def *flags = instr->src[1].ssa;
   nir_def *cull_mask = instr->src[2].ssa;
   nir_def *sbt_offset = nir_iand_imm(b, instr->src[3].ssa, 0xF);
   nir_def *sbt_stride = nir_iand_imm(b, instr->src[4].ssa, 0xF);
   nir_def *miss_index = nir_iand_imm(b, instr->src[5].ssa, 0xFFFF);
   nir_def *origin = instr->src[6].ssa;
   nir_def *tmin = instr->src[7].ssa;
   nir_def *dir = instr->src[8].ssa;
   nir_def *tmax = instr->src[9].ssa;
   nir_def *payload = instr->src[10].ssa;

   uint32_t stack_size = compiler->current_frame;
   nir_def *stack_ptr = nir_load_var(b, state->stack_ptr);
   nir_def *depth = nir_load_var(b, compiler->call_depth);
   nir_store_deref(b, nir_build_deref_array(b, nir_build_deref_var(b, compiler->return_pc), depth), nir_imm_int(b, compiler->current_resume), 1);
   nir_store_deref(b, nir_build_deref_array(b, nir_build_deref_var(b, compiler->return_sp), depth), stack_ptr, 1);
   nir_store_deref(b, nir_build_deref_array(b, nir_build_deref_var(b, compiler->return_payload), depth), nir_load_var(b, state->shader_call_data_offset), 1);
   nir_store_var(b, compiler->call_depth, nir_iadd_imm(b, depth, 1), 1);
   nir_store_var(b, state->stack_ptr, nir_iadd_imm(b, stack_ptr, stack_size), 0x1);

   nir_store_var(b, state->shader_call_data_offset, nir_iadd_imm(b, payload, -stack_size), 0x1);

   nir_store_var(b, state->bvh_base, accel_struct, 0x1);
   nir_store_var(b, state->flags, flags, 0x1);
   nir_store_var(b, state->cull_mask, cull_mask, 0x1);
   nir_store_var(b, state->sbt_offset, sbt_offset, 0x1);
   nir_store_var(b, state->sbt_stride, sbt_stride, 0x1);
   nir_store_var(b, state->miss_index, miss_index, 0x1);
   nir_store_var(b, state->origin, origin, 0x7);
   nir_store_var(b, state->tmin, tmin, 0x1);
   nir_store_var(b, state->dir, dir, 0x7);
   nir_store_var(b, state->tmax, tmax, 0x1);
   nir_store_var(b, compiler->next_pc, nir_imm_int(b, compiler->traversal_pc), 1);
}

/* An in-place trace (closest-hit skipped) whose candidates can never reach an
 * any-hit shader observes only hit/miss and its intersection-shader calls:
 * which candidate is accepted first, and whether the walk goes on to find a
 * closer one, cannot be seen (the miss shader runs iff nothing is accepted,
 * and no hit attribute survives the trace). Without intersection shaders the
 * first accepted triangle may therefore end it, TerminateOnFirstHit or not,
 * and in any order. Returns whether the trace may use the any-hit walk. */
static bool
ivk_rt_trace_is_any_hit(struct ivk_ray_tracing_pipeline_compiler *compiler, uint32_t flags,
                        bool *isec_possible_out)
{
   if (ir_debug(IR_DEBUG_NO_RT_LEAN))
      return false;
   bool has_ahit = false, has_isec = false;
   for (uint32_t i = 0; i < compiler->pipeline->stage_count; i++) {
      if (compiler->pipeline->stages[i].canonical != i || !compiler->pipeline->stages[i].nir)
         continue;
      mesa_shader_stage st = compiler->pipeline->stages[i].nir->info.stage;
      has_ahit |= st == MESA_SHADER_ANY_HIT;
      has_isec |= st == MESA_SHADER_INTERSECTION;
   }
   for (uint32_t i = 0; i < compiler->pipeline->group_count; i++)
      has_isec |= compiler->pipeline->groups[i].isec_index != VK_SHADER_UNUSED_KHR;
   /* Non-opaque triangles can call any-hit unless forced opaque or culled. */
   bool ahit_possible = has_ahit &&
      !(flags & (SpvRayFlagsOpaqueKHRMask | SpvRayFlagsCullNoOpaqueKHRMask | SpvRayFlagsSkipTrianglesKHRMask)) &&
      !(compiler->flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_TRIANGLES_BIT_KHR);
   /* Intersection shaders run for every AABB candidate, opaque or not. */
   bool isec_possible = has_isec && !(flags & SpvRayFlagsSkipAABBsKHRMask) &&
      !(compiler->flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_AABBS_BIT_KHR);
   *isec_possible_out = isec_possible;
   /* An intersection shader is observable (it may have side effects): without
    * TerminateOnFirstHit every AABB closer than the closest hit must reach it,
    * so the first accepted candidate may end only a TerminateOnFirstHit trace. */
   return !ahit_possible && (!isec_possible || (flags & SpvRayFlagsTerminateOnFirstHitKHRMask));
}

/* Every trace continuation dispatches to one shared traversal body.
 * inline_flags: the constant ray flags of an in-place trace, or -1. */
static void
ivk_rt_traverse(nir_builder *b, struct ivk_ray_tracing_pipeline_compiler *compiler, bool inline_call,
                int64_t inline_flags)
{
   struct ivk_ray_tracing_state *state = &compiler->state;
   nir_def *accel_struct = nir_load_var(b, state->bvh_base);
   nir_def *flags = nir_load_var(b, state->flags);
   nir_def *cull_mask = nir_load_var(b, state->cull_mask);
   nir_def *origin = nir_load_var(b, state->origin);
   nir_def *tmin = nir_load_var(b, state->tmin);
   nir_def *dir = nir_load_var(b, state->dir);
   nir_def *miss_index = nir_load_var(b, state->miss_index);
   ivk_ray_traversal_state_init(b->impl, &state->traversal);
   /* Define the private traversal array once per kernel invocation. LLVM
    * may speculate its loads through the flattened dispatch CFG; undefined
    * slots can otherwise poison even traversals that never pop empty slots.
    * Later traversals need only reset their logical stack pointer. */
   /* An inline trace runs inside a stage: the dispatcher's traversal already
    * defines the array at kernel entry. */
   nir_cursor traversal_cursor = b->cursor;
   b->cursor = nir_before_impl(b->impl);
   for (unsigned i = 0; !inline_call && i < ivk_bvh_stack_entries(); i++)
      nir_store_deref(b, nir_build_deref_array_imm(b, nir_build_deref_var(b, state->traversal.stack), i),
                      nir_imm_int(b, IVK_BVH_INVALID_NODE), 1);
   if (!inline_call && state->ahit_valid) {
      nir_store_var(b, state->ahit_valid, nir_imm_false(b), 1);
      nir_store_var(b, state->ahit_instance, nir_imm_int64(b, 0), 1);
      nir_store_var(b, state->ahit_record, nir_imm_int64(b, 0), 1);
      nir_store_var(b, state->ahit_geometry, nir_imm_int(b, 0), 1);
      nir_store_var(b, state->ahit_kind, nir_imm_int(b, 0), 1);
      nir_store_var(b, state->ahit_accept, nir_imm_false(b), 1);
      nir_store_var(b, state->ahit_terminate, nir_imm_false(b), 1);
   }
   b->cursor = traversal_cursor;
   nir_variable *trav_live = inline_call ? NULL : compiler->trav_live;
   /* A lane resuming a suspended traversal keeps all traversal state. */
   if (trav_live)
      nir_push_if(b, nir_inot(b, nir_load_var(b, trav_live)));
   nir_store_var(b, state->traversal.bvh_base, accel_struct, 0x1);
   nir_store_var(b, state->traversal.origin, origin, 0x7);
   nir_store_var(b, state->traversal.dir, dir, 0x7);
   nir_store_var(b, state->traversal.inv_dir, nir_frcp(b, dir), 0x7);
   nir_store_var(b, state->traversal.current_node, nir_imm_int(b, ivk_bvh_root_node()), 0x1);
   nir_store_var(b, state->traversal.stack_base, nir_imm_int(b, -1), 0x1);
   nir_store_var(b, state->traversal.stack_ptr, nir_imm_int(b, 0), 0x1);

   nir_store_var(b, state->traversal.hit, nir_imm_false(b), 0x1);
   if (state->ahit_valid)
      nir_store_var(b, state->ahit_valid, nir_imm_false(b), 1);
   if (trav_live) {
      nir_store_var(b, trav_live, nir_imm_true(b), 1);
      nir_pop_if(b, NULL);
   }

   struct ivk_ray_traversal_vars vars = {
      .tmax = nir_build_deref_var(b, state->tmax),
      .origin = nir_build_deref_var(b, state->traversal.origin),
      .dir = nir_build_deref_var(b, state->traversal.dir),
      .inv_dir = nir_build_deref_var(b, state->traversal.inv_dir),
      .bvh_base = nir_build_deref_var(b, state->traversal.bvh_base),
      .current_node = nir_build_deref_var(b, state->traversal.current_node),
      .stack_base = nir_build_deref_var(b, state->traversal.stack_base),
      .stack_ptr = nir_build_deref_var(b, state->traversal.stack_ptr),
      .stack = nir_build_deref_var(b, state->traversal.stack),
      .lds_stack = nir_build_deref_var(b, state->traversal.lds_stack),
      .instance_addr = nir_build_deref_var(b, state->traversal.instance_addr),
      .sbt_offset_and_flags = nir_build_deref_var(b, state->traversal.sbt_offset_and_flags),
   };
   if (compiler->stats[0]) {
      nir_variable **s = compiler->stats;
      nir_def *occlusion = nir_test_mask(b, flags, SpvRayFlagsTerminateOnFirstHitKHRMask);
      ivk_rt_stat_add(b, nir_build_deref_var(b, s[IVK_RT_STAT_RAYS_OCCLUSION]), nir_b2i32(b, occlusion));
      ivk_rt_stat_add(b, nir_build_deref_var(b, s[IVK_RT_STAT_RAYS_CLOSEST]), nir_b2i32(b, nir_inot(b, occlusion)));
      vars.stat_iters = nir_build_deref_var(b, s[IVK_RT_STAT_ITERS]);
      vars.stat_box = nir_build_deref_var(b, s[IVK_RT_STAT_BOX]);
      vars.stat_leaf = nir_build_deref_var(b, s[IVK_RT_STAT_LEAF]);
      vars.stat_inst = nir_build_deref_var(b, s[IVK_RT_STAT_INSTANCE]);
      vars.stat_wave_iters = nir_build_deref_var(b, s[IVK_RT_STAT_WAVE_ITERS]);
      if (inline_call) {
         vars.stat_occ_iters = nir_build_deref_var(b, s[IVK_RT_STAT_OCC_ITERS]);
         vars.stat_occ_wave_iters = nir_build_deref_var(b, s[IVK_RT_STAT_OCC_WAVE_ITERS]);
      }
      /* per wave-level traversal entry: one elected count, every entering lane */
      ivk_rt_stat_add(b, nir_build_deref_var(b, s[IVK_RT_STAT_TRAV_CALLS]), nir_b2i32(b, nir_elect(b, 1)));
      ivk_rt_stat_add(b, nir_build_deref_var(b, s[IVK_RT_STAT_TRAV_LANES]), nir_imm_int(b, 1));
      if (inline_call)
         ivk_rt_stat_add(b, nir_build_deref_var(b, s[IVK_RT_STAT_INLINE_LANES]), nir_imm_int(b, 1));
   }

   struct ivk_ray_traversal_args args = {
      .root_bvh_base = accel_struct,
      .flags = flags,
      .cull_mask = nir_ishl_imm(b, cull_mask, 24),
      .origin = origin,
      .tmin = tmin,
      .dir = dir,
      .vars = vars,
      .aabb_cb = (compiler->flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_AABBS_BIT_KHR) ?
                 NULL : ivk_handle_aabb_intersection,
      .triangle_cb = (compiler->flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_TRIANGLES_BIT_KHR) ?
                     NULL : ivk_handle_triangle_intersection,
      /* The call boundary costs an uncapped kernel more than it saves. */
      .outline = compiler->lean,
      /* Pays only at the occupancy of a register-capped kernel. */
      .defer_callbacks = compiler->lean && !ir_debug(IR_DEBUG_NO_RT_DEFER),
      .data = compiler,
      .hoist_ray_setup = !ir_debug(IR_DEBUG_NO_RT_LATENCY),
      .loop = inline_call ? NULL : &compiler->traversal_loop,
   };
   bool isec_possible = true;
   bool any_hit_walk = inline_call && inline_flags >= 0 &&
                       ivk_rt_trace_is_any_hit(compiler, (uint32_t)inline_flags, &isec_possible);
   if (inline_call && ir_debug(IR_DEBUG_RT))
      fprintf(stderr, "IVK_RT_INLINE flags=%lld any_hit_walk=%d\n", (long long)inline_flags, any_hit_walk);
   if (any_hit_walk) {
      /* No AABB can be accepted without an intersection shader. With one,
       * ivk_handle_aabb_intersection sets traversal.hit and, terminating on
       * the first hit, ends the walk on acceptance. */
      if (!isec_possible)
         args.aabb_cb = NULL;
      args.found = nir_build_deref_var(b, state->traversal.hit);
      args.unordered = !ir_debug(IR_DEBUG_RT_ORDERED);
      args.cooperative = ir_debug(IR_DEBUG_RT_COOP);
   }
   if (trav_live) {
      /* Leave once fewer than this share of the lanes that entered are still
       * traversing: finished lanes shade and return with new rays, and the
       * park vote merges them with the suspended ones. */
      nir_def *mask = nir_ballot(b, 2, 32, nir_imm_true(b));
      nir_def *entered = nir_iadd(b, nir_bit_count(b, nir_channel(b, mask, 0)), nir_bit_count(b, nir_channel(b, mask, 1)));
      args.suspend_below = nir_udiv_imm(b, nir_imul_imm(b, entered, compiler->suspend_percent), 100);
      args.suspended = nir_build_deref_var(b, compiler->trav_suspended);
      nir_store_var(b, compiler->trav_suspended, nir_imm_false(b), 1);
   }

   nir_push_if(b, nir_ine_imm(b, accel_struct, 0));
   /* Each any-hit/intersection candidate indexes the hit SBT, whose region
    * is a per-dispatch constant: load it once, not per candidate. Pipeline
    * traversals only. In in-place traversals these calls are rare, and the
    * same hoist changed the battery_try rt image although a per-candidate
    * reload compared equal on every candidate, and not with rtstats code:
    * a code generation problem, see results/RT-LATENCY.md. */
   if (!inline_call && !ir_debug(IR_DEBUG_NO_RT_LATENCY)) {
      bool calls = false;
      for (uint32_t i = 0; i < compiler->pipeline->stage_count; i++) {
         mesa_shader_stage stage = compiler->pipeline->stages[i].nir->info.stage;
         calls |= stage == MESA_SHADER_ANY_HIT || stage == MESA_SHADER_INTERSECTION;
      }
      if (calls)
         compiler->hit_sbt_region = ivk_load_trace_ray_command_field(
            b, offsetof(VkTraceRaysIndirectCommand2KHR, hitShaderBindingTableAddress), 5, 32);
   }
   ivk_build_ray_traversal(b, &args);
   compiler->hit_sbt_region = NULL;
   nir_pop_if(b, NULL);

   if (trav_live) {
      nir_push_if(b, nir_load_var(b, compiler->trav_suspended));
      nir_store_var(b, compiler->next_pc, nir_imm_int(b, compiler->traversal_pc), 1);
      nir_push_else(b, NULL);
      nir_store_var(b, trav_live, nir_imm_false(b), 1);
   }
   nir_push_if(b, nir_load_var(b, state->traversal.hit));
   {
      /* Inline traces have constant SkipClosestHitShader flags. */
      nir_def *skip_chit = inline_call ? nir_imm_true(b) : nir_test_mask(b, flags, SpvRayFlagsSkipClosestHitShaderKHRMask);
      nir_push_if(b, nir_inot(b, skip_chit));

      struct ivk_sbt_entry chit_entry = ivk_load_sbt_entry(
         b,
         nir_load_var(b, state->sbt_index),
         offsetof(VkTraceRaysIndirectCommand2KHR, hitShaderBindingTableAddress),
         offsetof(struct ivk_ray_tracing_group_handle, index));
      nir_store_var(b, compiler->state.shader_record_ptr, chit_entry.shader_record_ptr, 0x1);

      for (uint32_t i = 0; i < compiler->pipeline->group_count; i++) {
         struct ivk_ray_tracing_group *group = compiler->pipeline->groups + i;
         if (group->recursive_index == VK_SHADER_UNUSED_KHR)
            continue;

         nir_shader *stage = compiler->pipeline->stages[group->recursive_index].nir;
         if (stage->info.stage != MESA_SHADER_CLOSEST_HIT)
            continue;

         nir_push_if(b, nir_ieq_imm(b, chit_entry.value, group->handle.index));
         ivk_call_ray_tracing_stage(b, compiler, stage);
         nir_pop_if(b, NULL);
      }

      nir_pop_if(b, NULL);
   }
   nir_push_else(b, NULL);
   {
      struct ivk_sbt_entry miss_entry = ivk_load_sbt_entry(
         b,
         miss_index,
         offsetof(VkTraceRaysIndirectCommand2KHR, missShaderBindingTableAddress),
         offsetof(struct ivk_ray_tracing_group_handle, index));
      nir_store_var(b, compiler->state.shader_record_ptr, miss_entry.shader_record_ptr, 0x1);

      for (uint32_t i = 0; i < compiler->pipeline->group_count; i++) {
         struct ivk_ray_tracing_group *group = compiler->pipeline->groups + i;
         if (group->recursive_index == VK_SHADER_UNUSED_KHR)
            continue;

         nir_shader *stage = compiler->pipeline->stages[group->recursive_index].nir;
         if (stage->info.stage != MESA_SHADER_MISS)
            continue;

         nir_push_if(b, nir_ieq_imm(b, miss_entry.value, group->handle.index));
         ivk_call_ray_tracing_stage_sync(b, compiler, stage, inline_call);
         nir_pop_if(b, NULL);
      }
   }
   nir_pop_if(b, NULL);
   if (trav_live)
      nir_pop_if(b, NULL);


}

/* A trace whose constant flags skip the closest-hit shader runs only traversal
 * (with synchronous any-hit/intersection calls) and then, without a hit, a
 * miss shader which itself makes no shader calls. Run it in place instead of
 * as a continuation: no frame spills around it, no dispatcher round trip. The
 * callee frames sit above the caller's frame exactly as for a continuation, and
 * every caller-visible traversal/hit variable is restored afterwards. */
static void
ivk_inline_trace(nir_builder *b, struct ivk_ray_tracing_pipeline_compiler *compiler,
                 nir_intrinsic_instr *instr)
{
   struct ivk_ray_tracing_state *state = &compiler->state;
   nir_variable *saved_vars[] = {
      state->bvh_base, state->flags, state->cull_mask, state->sbt_offset, state->sbt_stride,
      state->miss_index, state->origin, state->tmin, state->dir, state->tmax,
      state->instance_addr, state->primitive_addr, state->primitive_id, state->geometry_id_and_flags,
      state->hit_kind, state->sbt_index, state->shader_record_ptr, state->stack_ptr,
      state->shader_call_data_offset, state->accept, state->terminate, state->opaque,
   };
   nir_def *saved[ARRAY_SIZE(saved_vars)];
   for (unsigned i = 0; i < ARRAY_SIZE(saved_vars); i++)
      saved[i] = saved_vars[i] ? nir_load_var(b, saved_vars[i]) : NULL;

   uint32_t stack_size = nir_intrinsic_stack_size(instr);
   nir_def *stack_ptr = saved[17];
   nir_store_var(b, state->stack_ptr, nir_iadd_imm(b, stack_ptr, stack_size), 0x1);
   nir_store_var(b, state->shader_call_data_offset, nir_iadd_imm(b, instr->src[10].ssa, -stack_size), 0x1);
   nir_store_var(b, state->bvh_base, instr->src[0].ssa, 0x1);
   nir_store_var(b, state->flags, instr->src[1].ssa, 0x1);
   nir_store_var(b, state->cull_mask, instr->src[2].ssa, 0x1);
   nir_store_var(b, state->sbt_offset, nir_iand_imm(b, instr->src[3].ssa, 0xF), 0x1);
   nir_store_var(b, state->sbt_stride, nir_iand_imm(b, instr->src[4].ssa, 0xF), 0x1);
   nir_store_var(b, state->miss_index, nir_iand_imm(b, instr->src[5].ssa, 0xFFFF), 0x1);
   nir_store_var(b, state->origin, instr->src[6].ssa, 0x7);
   nir_store_var(b, state->tmin, instr->src[7].ssa, 0x1);
   nir_store_var(b, state->dir, instr->src[8].ssa, 0x7);
   nir_store_var(b, state->tmax, instr->src[9].ssa, 0x1);

   ivk_rt_traverse(b, compiler, true,
                   nir_src_is_const(instr->src[1]) ? (int64_t)nir_src_as_uint(instr->src[1]) : -1);

   for (unsigned i = 0; i < ARRAY_SIZE(saved_vars); i++)
      if (saved_vars[i])
         nir_store_var(b, saved_vars[i], saved[i], nir_component_mask(saved[i]->num_components));
}

static bool
ivk_lower_ray_tracing_instr(nir_builder *b, nir_instr *instr, void *data)
{
   struct ivk_ray_tracing_pipeline_compiler *compiler = data;
   struct ivk_ray_tracing_state *state = &compiler->state;

   if (instr->type == nir_instr_type_jump) {
      nir_jump_instr *jump = nir_instr_as_jump(instr);
      if (jump->type == nir_jump_halt) {
         jump->type = nir_jump_return;
         return true;
      }
      return false;
   } else if (instr->type != nir_instr_type_intrinsic) {
      return false;
   }

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

   nir_def *def = NULL;

   b->cursor = nir_before_instr(instr);

   switch (intr->intrinsic) {
   /* Ray tracing instructions */
   case nir_intrinsic_rt_execute_callable:
      compiler->current_resume = compiler->pipeline->current_resume_base + nir_intrinsic_call_idx(intr);
      compiler->current_frame = nir_intrinsic_stack_size(intr);
      ivk_execute_callable(b, compiler, intr);
      break;
   case nir_intrinsic_rt_trace_ray:
      if (nir_intrinsic_call_idx(intr) == IVK_RT_INLINE_TRACE) {
         ivk_inline_trace(b, compiler, intr);
         break;
      }
      compiler->current_resume = compiler->pipeline->current_resume_base + nir_intrinsic_call_idx(intr);
      compiler->current_frame = nir_intrinsic_stack_size(intr);
      ivk_trace_ray(b, compiler, intr);
      break;
   case nir_intrinsic_rt_resume:
      break;
   case nir_intrinsic_ignore_ray_intersection: {
      nir_store_var(b, state->accept, nir_imm_false(b), 0x1);

      nir_push_if(b, nir_imm_true(b));
      nir_jump(b, nir_jump_return);
      nir_pop_if(b, NULL);
      break;
   }
   case nir_intrinsic_terminate_ray: {
      nir_store_var(b, state->accept, nir_imm_true(b), 0x1);
      nir_store_var(b, state->terminate, nir_imm_true(b), 0x1);

      nir_push_if(b, nir_imm_true(b));
      nir_jump(b, nir_jump_return);
      nir_pop_if(b, NULL);
      break;
   }
   /* Ray tracing system values */
   case nir_intrinsic_load_reloc_const_intel: {
      /* Private sample-split raw launch component, rematerializable by Mesa. */
      unsigned component = nir_intrinsic_param_idx(intr);
      if (component == 3) {
         def = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
         if (nir_intrinsic_base(intr)) {
            nir_def *list = ivk_ss_arg(b, offsetof(struct ivk_rt_ss_args, input_list), 64);
            def = nir_load_global(b, 1, 32, nir_iadd(b, list, nir_imul_imm(b, nir_u2u64(b, def), 4)), .align_mul = 4);
         }
      } else {
         assert(compiler->ss_mode == IVK_RT_VARIANT_SPLIT || compiler->ss_mode == IVK_RT_VARIANT_REPAIR);
         def = nir_channel(b, nir_load_global_invocation_id(b, 32), component);
      }
      break;
   }
   case nir_intrinsic_load_ray_launch_id:
      def = compiler->launch_id ? nir_load_var(b, compiler->launch_id) : ivk_ss_launch_id(b, compiler->ss_mode);
      break;
   case nir_intrinsic_load_ray_launch_size:
      def = ivk_load_trace_ray_command_field(
         b, offsetof(VkTraceRaysIndirectCommand2KHR, width), 3, 32);
      break;
   case nir_intrinsic_load_shader_record_ptr:
      def = nir_load_var(b, state->shader_record_ptr);
      break;
   case nir_intrinsic_load_ray_t_min:
      def = nir_load_var(b, state->tmin);
      break;
   case nir_intrinsic_load_ray_t_max:
      def = nir_load_var(b, state->tmax);
      break;
   case nir_intrinsic_load_ray_world_origin:
      def = nir_load_var(b, state->origin);
      break;
   case nir_intrinsic_load_ray_world_direction:
      def = nir_load_var(b, state->dir);
      break;
   case nir_intrinsic_load_ray_instance_custom_index:
      def = ivk_load_instance_custom_index(b, nir_load_var(b, state->instance_addr));
      break;
   case nir_intrinsic_load_primitive_id:
      def = nir_load_var(b, state->primitive_id);
      break;
   case nir_intrinsic_load_ray_geometry_index:
      def = nir_load_var(b, state->geometry_id_and_flags);
      def = nir_iand_imm(b, def, IVK_GEOMETRY_INDEX_MASK);
      break;
   case nir_intrinsic_load_instance_id:
      def = ivk_load_instance_id(b, nir_load_var(b, state->instance_addr));
      break;
   case nir_intrinsic_load_ray_flags:
      def = nir_load_var(b, state->flags);
      break;
   case nir_intrinsic_load_ray_hit_kind:
      def = nir_load_var(b, state->hit_kind);
      break;
   case nir_intrinsic_load_ray_world_to_object:
      def = ivk_load_instance_wto_column(b, nir_load_var(b, state->instance_addr), nir_intrinsic_column(intr));
      break;
   case nir_intrinsic_load_ray_object_to_world:
      def = ivk_load_instance_otw_column(b, nir_load_var(b, state->instance_addr), nir_intrinsic_column(intr));
      break;
   case nir_intrinsic_load_ray_object_origin: {
      nir_def *instance_node_addr = nir_load_var(b, state->instance_addr);
      nir_def *wto_matrix[3];
      ivk_load_wto_matrix(b, instance_node_addr, NULL, wto_matrix);
      def = ivk_mul_vec3_mat(b, nir_load_var(b, state->origin), wto_matrix, true);
      break;
   }
   case nir_intrinsic_load_ray_object_direction: {
      nir_def *instance_node_addr = nir_load_var(b, state->instance_addr);
      nir_def *wto_matrix[3];
      ivk_load_wto_matrix(b, instance_node_addr, NULL, wto_matrix);
      def = ivk_mul_vec3_mat(b, nir_load_var(b, state->dir), wto_matrix, false);
      break;
   }
   case nir_intrinsic_load_cull_mask:
      def = nir_iand_imm(b, nir_load_var(b, state->cull_mask), 0xFF);
      break;
   /* Ray tracing stack lowering */
   case nir_intrinsic_load_scratch: {
      if (compiler->ss_mode && nir_src_is_const(intr->src[0]) && nir_src_as_uint(intr->src[0]) >= UINT32_MAX - 31) {
         unsigned field = UINT32_MAX - nir_src_as_uint(intr->src[0]);
         def = nir_load_var(b, compiler->ss_fresh[field]);
         break;
      }
      nir_src_rewrite(&intr->src[0], nir_iadd(b, nir_load_var(b, state->stack_ptr), intr->src[0].ssa));
      return true;
   }
   case nir_intrinsic_store_scratch: {
      if (compiler->ss_mode && nir_src_is_const(intr->src[1]) && nir_src_as_uint(intr->src[1]) >= UINT32_MAX - 31) {
         unsigned field = UINT32_MAX - nir_src_as_uint(intr->src[1]);
         nir_store_var(b, compiler->ss_fresh[field], intr->src[0].ssa, 1);
         break;
      }
      nir_src_rewrite(&intr->src[1], nir_iadd(b, nir_load_var(b, state->stack_ptr), intr->src[1].ssa));
      return true;
   }
   case nir_intrinsic_load_ray_triangle_vertex_positions: {
      def = ivk_load_vertex_position(
         b, nir_load_var(b, state->primitive_addr), nir_intrinsic_column(intr));
      break;
   }
   /* Internal system values */
   case nir_intrinsic_load_shader_call_data_offset_lvp:
      def = nir_load_var(b, state->shader_call_data_offset);
      break;
   default:
      return false;
   }

   if (def)
      nir_def_rewrite_uses(&intr->def, def);
   nir_instr_remove(instr);

   return true;
}


/* Binding 0, possibly behind ivk_rt_localize_stage_inputs' barrier. */
static bool
ivk_rt_is_binding_zero(nir_scalar s)
{
   if (nir_scalar_is_const(s))
      return nir_scalar_as_uint(s) == 0;
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_iadd)
      return ivk_rt_is_binding_zero(nir_scalar_chase_alu_src(s, 0)) &&
             ivk_rt_is_binding_zero(nir_scalar_chase_alu_src(s, 1));
   nir_intrinsic_instr *in = nir_scalar_as_intrinsic(s);
   return in && in->intrinsic == nir_intrinsic_optimization_barrier_sgpr_amd &&
          ivk_rt_is_binding_zero(nir_scalar_resolved(in->src[0].ssa, s.comp));
}

/* Root (UBO 0) loads are bounds-checked by the emitter, so any constant
 * offset may be read speculatively. */
static bool
ivk_rt_is_root_load(nir_def *def, uint32_t lo, uint32_t hi)
{
   nir_intrinsic_instr *in = nir_def_as_intrinsic_or_null(def);
   if (!in || in->intrinsic != nir_intrinsic_load_ubo ||
       !ivk_rt_is_binding_zero(nir_scalar_resolved(in->src[0].ssa, 0)) ||
       !nir_src_is_const(in->src[1]))
      return false;
   uint64_t offset = nir_src_as_uint(in->src[1]);
   return offset >= lo && offset < hi;
}

/* A descriptor read: a set's memory at a constant offset from the set's root
 * pointer. A pipeline's statically used sets are bound for every dispatch, so
 * reading their descriptor memory is valid even where the shader would not. */
static bool
ivk_rt_is_descriptor_load(nir_intrinsic_instr *in)
{
   if (in->intrinsic != nir_intrinsic_load_global_constant)
      return false;
   nir_scalar addr = nir_scalar_resolved(in->src[0].ssa, 0);
   while (nir_scalar_is_alu(addr) && nir_scalar_alu_op(addr) == nir_op_iadd) {
      nir_scalar a = nir_scalar_chase_alu_src(addr, 0), c = nir_scalar_chase_alu_src(addr, 1);
      if (nir_scalar_is_const(a)) {
         nir_scalar t = a; a = c; c = t;
      }
      if (!nir_scalar_is_const(c))
         return false;
      addr = a;
   }
   return addr.comp == 0 &&
          ivk_rt_is_root_load(addr.def, offsetof(struct ir_descriptor_root, sets),
                              offsetof(struct ir_descriptor_root, sets) +
                              sizeof(((struct ir_descriptor_root *)0)->sets));
}

static _Thread_local nir_loop *ivk_rt_licm_loop;

static bool
ivk_rt_licm_filter(nir_instr *instr, nir_loop *loop, bool dominates_exit)
{
   if (loop != ivk_rt_licm_loop)
      return false;
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
      return ivk_rt_is_root_load(&in->def, 0, sizeof(struct ir_descriptor_root)) ||
             ivk_rt_is_descriptor_load(in);
   }
   default:
      return false;
   }
}

/* Any-hit and intersection shaders run inside the traversal loop, once per
 * candidate. Their descriptor-set pointers and fixed descriptors are
 * per-dispatch constants, each otherwise a chain of dependent loads per call:
 * hoist them, with the address arithmetic, out of the pipeline traversal
 * loop. Other loops and loads are left alone. */
static void
ivk_rt_hoist_root_loads(nir_shader *nir, nir_loop *loop)
{
   if (!loop)
      return;
   bool found = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_cf_node *next = nir_cf_node_next(&block->cf_node);
         found |= next && next->type == nir_cf_node_loop && nir_cf_node_as_loop(next) == loop;
      }
   }
   bool progress = false;
   if (found) {
      ivk_rt_licm_loop = loop;
      progress = nir_opt_licm(nir, ivk_rt_licm_filter);
      ivk_rt_licm_loop = NULL;
   }
   if (ir_debug(IR_DEBUG_RT))
      fprintf(stderr, "IVK_RT_LICM traversal loop %s, hoisted %s\n", found ? "found" : "missing",
              progress ? "yes" : "no");
}

static void
ivk_rt_optimize(nir_shader *nir)
{
   bool progress;
   do {
      progress = nir_lower_vars_to_ssa(nir);

      progress |= nir_opt_copy_prop(nir);
      progress |= nir_opt_dce(nir);
      progress |= nir_opt_dead_cf(nir);
      progress |= nir_opt_cse(nir);
      progress |= nir_opt_constant_folding(nir);
      progress |= nir_opt_algebraic(nir);
      progress |= nir_lower_flrp(nir, 16 | 32 | 64, true);
   } while (progress);
}

static bool
ivk_rt_is_shader_call(nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
   return op == nir_intrinsic_trace_ray || op == nir_intrinsic_execute_callable;
}

/* Move only locals which may survive a suspension into the scratch mode.
 * Reachability, rather than dominance alone, also covers calls in loops and
 * accesses on different branches.  Deref escapes always require a frame.
 */
static void
ivk_rt_select_frame_vars(nir_shader *nir, unsigned *frame_vars,
                         unsigned *local_vars)
{
   nir_lower_global_vars_to_local(nir);
   nir_remove_dead_variables(nir, nir_var_function_temp | nir_var_shader_temp, NULL);
   /* Any globals still used by multiple functions cannot be stage locals. */
   nir_foreach_variable_with_modes(var, nir, nir_var_shader_temp)
      (*frame_vars)++;

   nir_foreach_function_impl(impl, nir) {
      nir_metadata_require(impl, nir_metadata_block_index | nir_metadata_dominance);
      nir_index_instrs(impl);
      void *mem_ctx = ralloc_context(NULL);
      unsigned n = impl->num_blocks + 1;
      bool *to_call = rzalloc_array(mem_ctx, bool, n);
      bool *from_call = rzalloc_array(mem_ctx, bool, n);
      nir_block **work = ralloc_array(mem_ctx, nir_block *, n);
      unsigned *first_call = ralloc_array(mem_ctx, unsigned, n);
      unsigned *last_call = rzalloc_array(mem_ctx, unsigned, n);
      unsigned head = 0, tail = 0;
      nir_foreach_block(block, impl) {
         first_call[block->index] = UINT_MAX;
         nir_foreach_instr(instr, block) {
            if (!ivk_rt_is_shader_call(instr))
               continue;
            first_call[block->index] = MIN2(first_call[block->index], instr->index);
            last_call[block->index] = instr->index;
            if (!to_call[block->index]) {
               to_call[block->index] = true;
               work[tail++] = block;
            }
         }
      }
      /* Reverse reachability: blocks from which a call can be reached. */
      while (head < tail) {
         nir_block *block = work[head++];
         nir_foreach_pred(pred, block) {
            if (!to_call[pred->index]) {
               to_call[pred->index] = true;
               work[tail++] = pred;
            }
         }
      }
      head = tail = 0;
      nir_foreach_block(block, impl) {
         if (first_call[block->index] != UINT_MAX) {
            from_call[block->index] = true;
            work[tail++] = block;
         }
      }
      /* Forward reachability: blocks reachable from a call. */
      while (head < tail) {
         nir_block *block = work[head++];
         for (unsigned i = 0; i < 2; i++) {
            nir_block *succ = block->successors[i];
            if (succ && !from_call[succ->index]) {
               from_call[succ->index] = true;
               work[tail++] = succ;
            }
         }
      }

      struct hash_table *vars = _mesa_pointer_hash_table_create(mem_ctx);
      nir_foreach_variable_in_list(var, &impl->locals) {
         /* Bits: access before a call, access after a call, escaping deref. */
         unsigned *flags = rzalloc(mem_ctx, unsigned);
         _mesa_hash_table_insert(vars, var, flags);
      }
      bool *before = rzalloc_array(mem_ctx, bool, n);
      bool *after = rzalloc_array(mem_ctx, bool, n);
      nir_foreach_block(block, impl) {
         for (unsigned i = 0; i < 2; i++) {
            nir_block *succ = block->successors[i];
            before[block->index] |= succ && to_call[succ->index];
         }
         nir_foreach_pred(pred, block)
            after[block->index] |= from_call[pred->index];
      }
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            nir_variable *var = nir_deref_instr_get_variable(deref);
            if (!var || var->data.mode != nir_var_function_temp)
               continue;
            unsigned *flags = _mesa_hash_table_search(vars, var)->data;
            nir_foreach_use_including_if(src, &deref->def) {
               if (nir_src_is_if(src)) {
                  *flags |= 4;
                  continue;
               }
               nir_instr *use = nir_src_use_instr(src);
               bool plain = false;
               if (use->type == nir_instr_type_deref) {
                  nir_deref_instr *child = nir_instr_as_deref(use);
                  plain = src == &child->parent &&
                          child->deref_type != nir_deref_type_cast;
               } else if (use->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(use);
                  nir_intrinsic_op op = intr->intrinsic;
                  plain = ((op == nir_intrinsic_load_deref ||
                            op == nir_intrinsic_store_deref) && src == &intr->src[0]) ||
                          (op == nir_intrinsic_copy_deref &&
                           (src == &intr->src[0] || src == &intr->src[1]));
               }
               if (!plain)
                  *flags |= 4;
               nir_block *ub = use->block;
               /* A successor/predecessor path also catches loop backedges;
                * otherwise calls in this block must respect instruction order.
                */
               *flags |= (before[ub->index] || (first_call[ub->index] != UINT_MAX &&
                                              use->index < last_call[ub->index])) ? 1 : 0;
               *flags |= (after[ub->index] || use->index > first_call[ub->index]) ? 2 : 0;
            }
         }
      }
      nir_foreach_variable_in_list_safe(var, &impl->locals) {
         unsigned flags = *(unsigned *)_mesa_hash_table_search(vars, var)->data;
         if ((flags & 4) || (flags & 3) == 3) {
            exec_node_remove(&var->node);
            var->data.mode = nir_var_shader_temp;
            nir_shader_add_variable(nir, var);
            (*frame_vars)++;
         } else {
            (*local_vars)++;
         }
      }
      ralloc_free(mem_ctx);
   }
   nir_fixup_deref_modes(nir);
}

/* Analyze optimized NIR before descriptor/payload lowering loses provenance.
 * Buffer/global writes and all synchronization in ANY linked stage disable
 * reuse, including imported libraries. Eligible callbacks cannot access images,
 * physical-storage pointers, payload or hit attributes. Non-buffer image outputs
 * are allowed only under this no-synchronization gate: overlapping alias writes
 * and buffer reads require a memory dependency for a defined Vulkan execution;
 * shader-call order alone is not that dependency. No tiling assumption is made.
 * Unknown callback operations fail shut. Cache lifetime is one trace traversal.
 */
static void
ivk_rt_analyze_ahit(struct ivk_rt_stage *stage)
{
   nir_shader *nir = nir_shader_clone(NULL, stage->nir);
   nir_lower_system_values(nir);
   nir_lower_var_copies(nir);
   nir_lower_global_vars_to_local(nir);
   ivk_rt_optimize(nir);
   bool eligible = nir->info.stage == MESA_SHADER_ANY_HIT;
   bool safe = true;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_deref) {
               nir_deref_instr *d = nir_instr_as_deref(instr);
               bool cast_ok = d->deref_type != nir_deref_type_cast;
               if (!cast_ok) {
                  nir_instr *parent = nir_def_instr(d->parent.ssa);
                  if (parent->type == nir_instr_type_intrinsic) {
                     nir_intrinsic_instr *root = nir_instr_as_intrinsic(parent);
                     cast_ok = (root->intrinsic == nir_intrinsic_load_vulkan_descriptor &&
                        nir_deref_mode_is_one_of(d, nir_var_mem_ubo | nir_var_mem_ssbo)) ||
                        (root->intrinsic == nir_intrinsic_load_shader_record_ptr &&
                         nir_deref_mode_is(d, nir_var_mem_constant));
                  }
               }
               eligible &= cast_ok && nir_deref_mode_is_one_of(d,
                  nir_var_function_temp | nir_var_mem_ubo | nir_var_mem_ssbo |
                  nir_var_mem_push_const | nir_var_mem_constant);
               continue;
            }
            if (instr->type == nir_instr_type_call) {
               eligible = safe = false;
               continue;
            }
            if (instr->type == nir_instr_type_jump) {
               eligible &= nir_instr_as_jump(instr)->type != nir_jump_abort;
               continue;
            }
            if (instr->type == nir_instr_type_tex) {
               eligible = false;
               continue;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            unsigned flags = nir_intrinsic_infos[in->intrinsic].flags;
            if (nir_intrinsic_has_access(in) &&
                (nir_intrinsic_access(in) & (ACCESS_VOLATILE | ACCESS_COHERENT))) {
               eligible = safe = false;
            }
            bool allowed = false, effect_ok = flags & NIR_INTRINSIC_CAN_ELIMINATE;
            switch (in->intrinsic) {
            case nir_intrinsic_load_deref: {
               nir_deref_instr *d = nir_src_as_deref(in->src[0]);
               allowed = nir_deref_mode_is_one_of(d, nir_var_function_temp |
                  nir_var_mem_ubo | nir_var_mem_ssbo | nir_var_mem_push_const |
                  nir_var_mem_constant);
               break;
            }
            case nir_intrinsic_store_deref: {
               nir_deref_instr *d = nir_src_as_deref(in->src[0]);
               allowed = nir_deref_mode_is(d, nir_var_function_temp);
               effect_ok = nir_deref_mode_is_one_of(d, nir_var_function_temp |
                  nir_var_shader_temp | nir_var_shader_call_data | nir_var_ray_hit_attrib);
               break;
            }
            case nir_intrinsic_load_instance_id:
            case nir_intrinsic_load_ray_instance_custom_index:
            case nir_intrinsic_load_ray_geometry_index:
            case nir_intrinsic_load_ray_hit_kind:
            case nir_intrinsic_load_shader_record_ptr:
            case nir_intrinsic_load_ray_world_to_object:
            case nir_intrinsic_load_ray_object_to_world:
            case nir_intrinsic_load_push_constant:
            case nir_intrinsic_load_ubo:
            case nir_intrinsic_load_ssbo:
            case nir_intrinsic_vulkan_resource_index:
            case nir_intrinsic_vulkan_resource_reindex:
            case nir_intrinsic_load_vulkan_descriptor:
               allowed = true;
               break;
            case nir_intrinsic_ignore_ray_intersection:
            case nir_intrinsic_terminate_ray:
               allowed = effect_ok = true;
               break;
            case nir_intrinsic_trace_ray:
            case nir_intrinsic_execute_callable:
            case nir_intrinsic_report_ray_intersection:
               effect_ok = true;
               break;
            case nir_intrinsic_image_deref_store:
               effect_ok = nir_intrinsic_image_dim(in) != GLSL_SAMPLER_DIM_BUF;
               break;
            default:
               break;
            }
            eligible &= allowed && !(flags & NIR_INTRINSIC_SUBGROUP);
            safe &= effect_ok;
         }
      }
   }
   stage->ahit_memo_eligible = eligible;
   stage->ahit_buffer_safe = safe;
   ralloc_free(nir);
}

/* The generic sink deliberately avoids general address ALU and plain
 * load_global_constant. An immutable any-hit dependency slice can move both.
 * Restrict this inexpensive version to loop-free callbacks: no operation is
 * duplicated and every new execution is a subset of the original executions. */
static void
ivk_rt_sink_ahit_chain(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      for (nir_cf_node *node = block->cf_node.parent; node; node = node->parent)
         if (node->type == nir_cf_node_loop)
            return;
   }
   nir_metadata_require(impl, nir_metadata_block_index | nir_metadata_dominance |
                              nir_metadata_dominance_lca);
   nir_foreach_block_reverse(block, impl) {
      nir_foreach_instr_reverse_safe(instr, block) {
         bool move = instr->type == nir_instr_type_alu ||
                     instr->type == nir_instr_type_load_const;
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            switch (in->intrinsic) {
            case nir_intrinsic_load_global:
            case nir_intrinsic_load_global_constant:
            case nir_intrinsic_load_ubo:
            case nir_intrinsic_load_instance_id:
            case nir_intrinsic_load_ray_instance_custom_index:
            case nir_intrinsic_load_ray_geometry_index:
            case nir_intrinsic_load_ray_hit_kind:
            case nir_intrinsic_load_shader_record_ptr:
            case nir_intrinsic_load_ray_world_to_object:
            case nir_intrinsic_load_ray_object_to_world:
               move = true;
               break;
            default:
               break;
            }
         }
         if (!move)
            continue;
         nir_def *def = nir_instr_def(instr);
         nir_block *use_block = NULL;
         nir_foreach_use_including_if(use, def)
            use_block = nir_dominance_lca(use_block, nir_src_get_block(use));
         if (!use_block || use_block == block)
            continue;
         assert(nir_block_dominates(block, use_block));
         nir_instr_move(nir_after_phis(use_block), instr);
      }
   }
   nir_progress(true, impl, nir_metadata_control_flow);
}

static VkResult
ivk_rt_compile_stage(struct ivk_device *device, struct ivk_rt_pipeline *pipeline,
                     const VkPipelineShaderStageCreateInfo *info, struct ivk_rt_stage *stage)
{
   const nir_shader_compiler_options *options = device->vk.shader_ops->get_nir_options(device->vk.physical, vk_to_mesa_shader_stage(info->stage), &vk_robustness_disabled);
   struct spirv_to_nir_options spirv = device->vk.shader_ops->get_spirv_options(device->vk.physical, vk_to_mesa_shader_stage(info->stage), &vk_robustness_disabled);
   VkResult result = vk_pipeline_shader_stage_to_nir(&device->vk, pipeline->vk.flags, info, &spirv, options, NULL, &stage->nir);
   if (result != VK_SUCCESS)
      return result;
   nir_shader *nir = stage->nir;
   struct vk_shader_compile_info ci = {
      .nir = nir, .stage = nir->info.stage, .set_layout_count = pipeline->layout->set_count,
      .set_layouts = pipeline->layout->set_layouts,
      .push_constant_range_count = pipeline->layout->push_range_count,
      .push_constant_ranges = pipeline->layout->push_ranges,
   };
   ivk_rt_analyze_ahit(stage);
   ivk_nir_lower_descriptors(nir, &ci);
   ivk_nir_lower_ray_queries(nir);
   nir_lower_system_values(nir);
   nir_lower_var_copies(nir);
   nir_lower_global_vars_to_local(nir);
   ivk_rt_optimize(nir);
   stage->ss_front = nir_shader_clone(nir, nir);
   return VK_SUCCESS;
}

/* Payload addressing is relative to the caller's frame, not this stage's
 * continuation allocation. Only accept a payload base plus constant offsets;
 * other indirect scratch addressing prevents compaction of the whole stage. */
static bool
ivk_rt_payload_address(struct ivk_rt_stage *stage, nir_def *def)
{
   def = nir_scalar_resolved(def, 0).def;
   if (nir_def_instr(def)->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *load = nir_instr_as_intrinsic(nir_def_instr(def));
      if (load->intrinsic == nir_intrinsic_load_shader_call_data_offset_lvp)
         return true;
      /* The payload base is itself spilled by shader-call lowering. Prove
       * that this slot only holds that base (or a respill of the same slot). */
      if (load->intrinsic != nir_intrinsic_load_scratch ||
          def->num_components != 1 || !nir_src_is_const(load->src[0]))
         return false;
      unsigned offset = nir_src_as_uint(load->src[0]);
      bool root = false;
      for (unsigned s = 0; s <= stage->resume_count; s++) {
         nir_shader *nir = s ? stage->resumes[s - 1] : stage->nir;
         nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
               if (store->intrinsic != nir_intrinsic_store_scratch)
                  continue;
               if (!nir_src_is_const(store->src[1]))
                  continue; /* caller payload storage, not this frame */
               unsigned start = nir_src_as_uint(store->src[1]);
               if (start >= UINT32_MAX - 31)
                  continue;
               unsigned bytes = store->src[0].ssa->bit_size / 8;
               for (unsigned c = 0; c < store->src[0].ssa->num_components; c++) {
                  if (!(nir_intrinsic_write_mask(store) & (1u << c)) ||
                      start + c * bytes > offset ||
                      start + (c + 1) * bytes <= offset)
                     continue;
                  nir_scalar value = nir_scalar_resolved(store->src[0].ssa, c);
                  if (start + c * bytes != offset || bytes != def->bit_size / 8 ||
                      nir_def_instr(value.def)->type != nir_instr_type_intrinsic)
                     return false;
                  nir_intrinsic_instr *source = nir_instr_as_intrinsic(nir_def_instr(value.def));
                  if (source->intrinsic == nir_intrinsic_load_shader_call_data_offset_lvp)
                     root = true;
                  else if (source->intrinsic != nir_intrinsic_load_scratch ||
                           !nir_src_is_const(source->src[0]) ||
                           nir_src_as_uint(source->src[0]) != offset)
                     return false;
               }
            }
         }
      }
      return root;
   }
   if (nir_def_instr(def)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(def));
   if (alu->op != nir_op_iadd)
      return false;
   for (unsigned i = 0; i < 2; i++)
      if (nir_src_is_const(alu->src[i].src) &&
          ivk_rt_payload_address(stage, alu->src[1 - i].src.ssa))
         return true;
   return false;
}

static bool
ivk_rt_frame_access(nir_intrinsic_instr *intr, unsigned *offset,
                    unsigned *bytes, unsigned *mask)
{
   bool load = intr->intrinsic == nir_intrinsic_load_scratch;
   if (!load && intr->intrinsic != nir_intrinsic_store_scratch)
      return false;
   nir_src addr = intr->src[load ? 0 : 1];
   if (!nir_src_is_const(addr))
      return false;
   *offset = nir_src_as_uint(addr);
   /* Private sample-split fresh-field markers are not frame storage. */
   if (*offset >= UINT32_MAX - 31)
      return false;
   nir_def *value = load ? &intr->def : intr->src[0].ssa;
   *bytes = value->bit_size / 8;
   *mask = load ? nir_def_components_read(value) : nir_intrinsic_write_mask(intr);
   return true;
}

/* nir_lower_shader_calls has already lowered load/store_stack to constant
 * load/store_scratch offsets here, and erased their call_idx/value_id tags.
 * Use the union of resume live slots: it is safe even when different sites
 * overlay different values. Keep the original explicit-variable/attribute
 * prefix fixed because callees can address it through the payload ABI. */
/* A resume's phi can feed a store back to the very slot it loaded. That
 * store is not a semantic consumer: counting it makes unused components
 * immortal. Follow phi edges, but ignore respills of this same movable slot.
 * Other stores (including the ABI prefix) remain real consumers. */
static unsigned
ivk_rt_slot_read_mask(nir_def *def, unsigned offset, unsigned prefix,
                      struct hash_table *visited)
{
   if (_mesa_hash_table_search(visited, def))
      return 0;
   _mesa_hash_table_insert(visited, def, def);
   unsigned mask = 0;
   nir_foreach_use(src, def) {
      nir_instr *use = nir_src_use_instr(src);
      if (use->type == nir_instr_type_phi) {
         mask |= ivk_rt_slot_read_mask(&nir_instr_as_phi(use)->def,
                                      offset, prefix, visited);
         continue;
      }
      if (use->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *store = nir_instr_as_intrinsic(use);
         if (offset >= prefix && store->intrinsic == nir_intrinsic_store_scratch &&
             src == &store->src[0] && nir_src_is_const(store->src[1]) &&
             nir_src_as_uint(store->src[1]) == offset)
            continue;
      }
      mask |= nir_src_components_read(src);
   }
   return mask;
}

static bool
ivk_rt_drop_undef_frame_stores(nir_shader *nir)
{
   bool progress = false;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
         if (store->intrinsic != nir_intrinsic_store_scratch)
            continue;
         unsigned mask = nir_intrinsic_write_mask(store);
         unsigned before = mask;
         for (unsigned c = 0; c < store->src[0].ssa->num_components; c++) {
            nir_scalar scalar = nir_scalar_resolved(store->src[0].ssa, c);
            if (nir_def_instr(scalar.def)->type == nir_instr_type_undef)
               mask &= ~(1u << c);
         }
         if (!mask)
            nir_instr_remove(instr);
         else
            nir_intrinsic_set_write_mask(store, mask);
         progress |= before != mask;
      }
   }
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

static const char *
ivk_rt_pack_frames(struct ivk_rt_stage *stage, unsigned prefix)
{
   /* Undef elimination is independent of address remapping and must not be
    * suppressed when a dynamic frame access prevents compaction. */
   for (unsigned s = 0; s <= stage->resume_count; s++) {
      nir_shader *nir = s ? stage->resumes[s - 1] : stage->nir;
      if (ivk_rt_drop_undef_frame_stores(nir))
         nir_opt_dce(nir);
   }
   if (!stage->resume_count)
      return "no_resumes";
   unsigned old_size = stage->nir->scratch_size;
   if (!old_size || prefix > old_size)
      return "invalid_prefix";
   const char *reason = "allocation";
   void *mem_ctx = ralloc_context(NULL);
   uint8_t *live = rzalloc_array(mem_ctx, uint8_t, old_size);
   uint8_t *alignment = rzalloc_array(mem_ctx, uint8_t, old_size);
   unsigned *map = ralloc_array(mem_ctx, unsigned, old_size);
   if (!live || !alignment || !map)
      goto out;

   reason = "nonconstant_frame_address";
   /* Validate before modifying anything. All shaders, including resumes that
    * themselves call, must agree on the same offset mapping. */
   for (unsigned s = 0; s <= stage->resume_count; s++) {
      nir_shader *nir = s ? stage->resumes[s - 1] : stage->nir;
      nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            bool load = intr->intrinsic == nir_intrinsic_load_scratch;
            if (!load && intr->intrinsic != nir_intrinsic_store_scratch)
               continue;
            nir_src addr = intr->src[load ? 0 : 1];
            if (!nir_src_is_const(addr)) {
               if (!ivk_rt_payload_address(stage, addr.ssa)) {
                  if (ir_debug(IR_DEBUG_RT)) {
                     fprintf(stderr, "IVK_RT_PACK_SKIP stage=%s shader=%u prefix=%u address_ssa=%u\n",
                             _mesa_shader_stage_to_string(nir->info.stage), s, prefix, addr.ssa->index);
                     nir_print_instr(instr, stderr);
                     fputc('\n', stderr);
                  }
                  goto out;
               }
               continue;
            }
            unsigned offset, bytes, mask;
            if (!ivk_rt_frame_access(intr, &offset, &bytes, &mask))
               continue;
            nir_def *value = load ? &intr->def : intr->src[0].ssa;
            if (!bytes || offset > old_size ||
                bytes * value->num_components > old_size - offset) {
               reason = "access_out_of_frame";
               goto out;
            }
            /* Only spilled SSA slots may move. Reads in the original stage
             * also keep a slot live (e.g. explicit frame locals). */
            if (load) {
               struct hash_table *visited = _mesa_pointer_hash_table_create(mem_ctx);
               mask = ivk_rt_slot_read_mask(value, offset, prefix, visited);
               _mesa_hash_table_destroy(visited, NULL);
               for (unsigned c = 0; c < value->num_components; c++) {
                  if (!(mask & (1u << c)))
                     continue;
                  unsigned start = offset + c * bytes;
                  alignment[start] = MAX2(alignment[start], bytes);
                  memset(live + start, 1, bytes);
               }
            }
         }
      }
   }
   for (unsigned i = 0; i < prefix; i++) {
      live[i] = 1;
      map[i] = i;
   }
   unsigned end = prefix;
   for (unsigned i = prefix; i < old_size; i++) {
      if (!live[i])
         continue;
      if (alignment[i])
         end = align(end, alignment[i]);
      map[i] = end++;
   }
   unsigned new_size = align(end, 16);
   reason = "overlapping_access";
   /* An overlapping access with a different width must remain contiguous.
    * If the mapping cannot preserve it, keep this stage untouched. */
   for (unsigned s = 0; s <= stage->resume_count; s++) {
      nir_shader *nir = s ? stage->resumes[s - 1] : stage->nir;
      nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            unsigned offset, bytes, mask;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!ivk_rt_frame_access(intr, &offset, &bytes, &mask))
               continue;
            nir_def *value = intr->intrinsic == nir_intrinsic_load_scratch ?
                             &intr->def : intr->src[0].ssa;
            for (unsigned c = 0; c < value->num_components; c++) {
               unsigned start = offset + c * bytes;
               if (!(mask & (1u << c)))
                  continue;
               unsigned count = 0;
               for (unsigned j = 0; j < bytes; j++)
                  count += live[start + j];
               if (!count)
                  continue;
               if (count != bytes || map[start] % bytes)
                  goto out;
               for (unsigned j = 1; j < bytes; j++)
                  if (map[start + j] != map[start] + j)
                     goto out;
            }
         }
      }
   }
   if (new_size > old_size) {
      reason = "frame_grew";
      goto out;
   }
   reason = "none";

   for (unsigned s = 0; s <= stage->resume_count; s++) {
      nir_shader *nir = s ? stage->resumes[s - 1] : stage->nir;
      nir_builder b = nir_builder_create(nir_shader_get_entrypoint(nir));
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_rt_trace_ray ||
                intr->intrinsic == nir_intrinsic_rt_execute_callable ||
                intr->intrinsic == nir_intrinsic_rt_resume) {
               nir_intrinsic_set_stack_size(intr, new_size);
               continue;
            }
            /* Undef stores are useless even in the ABI-fixed payload prefix.
             * Do not remove defined payload inputs just because this stage's
             * resumes never read them: a callee may do so. */
            if (intr->intrinsic == nir_intrinsic_store_scratch) {
               unsigned write_mask = nir_intrinsic_write_mask(intr);
               for (unsigned c = 0; c < intr->src[0].ssa->num_components; c++) {
                  nir_scalar scalar = nir_scalar_resolved(intr->src[0].ssa, c);
                  if (nir_def_instr(scalar.def)->type == nir_instr_type_undef)
                     write_mask &= ~(1u << c);
               }
               if (!write_mask) {
                  nir_instr_remove(instr);
                  continue;
               }
               nir_intrinsic_set_write_mask(intr, write_mask);
            }
            unsigned offset, bytes, mask;
            if (!ivk_rt_frame_access(intr, &offset, &bytes, &mask))
               continue;
            bool load = intr->intrinsic == nir_intrinsic_load_scratch;
            nir_def *value = load ? &intr->def : intr->src[0].ssa;
            if (load) {
               for (unsigned c = 0; c < value->num_components; c++)
                  if (!live[offset + c * bytes])
                     mask &= ~(1u << c);
            }
            b.cursor = nir_before_instr(instr);
            /* Keep vector accesses when all their bytes survived contiguously.
             * Only accesses spanning a removed hole need scalarization. */
            bool contiguous = live[offset];
            for (unsigned j = 0; j < bytes * value->num_components; j++)
               contiguous &= live[offset + j] && map[offset + j] == map[offset] + j;
            if (contiguous) {
               nir_src_rewrite(&intr->src[load ? 0 : 1], nir_imm_int(&b, map[offset]));
               nir_intrinsic_set_align_mul(intr, bytes);
               nir_intrinsic_set_align_offset(intr, 0);
               continue;
            }
            nir_def *components[NIR_MAX_VEC_COMPONENTS];
            for (unsigned c = 0; c < value->num_components; c++) {
               unsigned start = offset + c * bytes;
               if (load) {
                  components[c] = (mask & (1u << c)) ?
                     nir_load_scratch(&b, 1, value->bit_size,
                                      nir_imm_int(&b, map[start]), .align_mul = bytes) :
                     nir_undef(&b, 1, value->bit_size);
               } else if ((mask & (1u << c)) && live[start]) {
                  nir_scalar scalar = nir_scalar_resolved(value, c);
                  if (nir_def_instr(scalar.def)->type != nir_instr_type_undef)
                     nir_store_scratch(&b, nir_channel(&b, value, c),
                                       nir_imm_int(&b, map[start]),
                                       .write_mask = 1, .align_mul = bytes);
               }
            }
            if (load)
               nir_def_rewrite_uses(value, nir_vec(&b, components, value->num_components));
            nir_instr_remove(instr);
         }
      }
      nir->scratch_size = new_size;
      nir_progress(true, b.impl, nir_metadata_control_flow);
      nir_opt_dce(nir);
      nir_validate_shader(nir, "after ivk_rt_pack_frames");
   }
out:
   ralloc_free(mem_ctx);
   return reason;
}

static void
ivk_rt_set_inline_frames(nir_shader *nir, unsigned frame)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_rt_trace_ray &&
             nir_intrinsic_call_idx(nir_instr_as_intrinsic(instr)) == IVK_RT_INLINE_TRACE)
            nir_intrinsic_set_stack_size(nir_instr_as_intrinsic(instr), frame);
      }
   }
}

/* Replace traces that can never invoke a closest-hit shader by in-place
 * markers before the continuation split (see ivk_inline_trace). */
static void
ivk_rt_mark_inline_traces(nir_shader *nir)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *call = nir_instr_as_intrinsic(instr);
         if (call->intrinsic != nir_intrinsic_trace_ray || !nir_src_is_const(call->src[1]) ||
             !(nir_src_as_uint(call->src[1]) & SpvRayFlagsSkipClosestHitShaderKHRMask))
            continue;
         nir_builder b = nir_builder_at(nir_before_instr(instr));
         nir_rt_trace_ray(&b, call->src[0].ssa, call->src[1].ssa, call->src[2].ssa, call->src[3].ssa,
                          call->src[4].ssa, call->src[5].ssa, call->src[6].ssa, call->src[7].ssa,
                          call->src[8].ssa, call->src[9].ssa, call->src[10].ssa,
                          .call_idx = IVK_RT_INLINE_TRACE, .stack_size = 0);
         nir_instr_remove(instr);
      }
   }
}

static VkResult
ivk_rt_lower_stage(struct ivk_rt_stage *stage, bool inline_traces)
{
   nir_shader *nir = stage->nir;
   bool synchronous = nir->info.stage == MESA_SHADER_ANY_HIT || nir->info.stage == MESA_SHADER_INTERSECTION;
   if (synchronous || nir->info.stage == MESA_SHADER_CLOSEST_HIT)
      nir->scratch_size = IVK_RAY_HIT_ATTRIBS_SIZE;
   bool has_calls = false;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         has_calls |= op == nir_intrinsic_trace_ray || op == nir_intrinsic_execute_callable;
      }
   }
   unsigned frame_vars = 0, local_vars = 0;
   if (has_calls) {
      nir_lower_vars_to_ssa(nir);
      ivk_rt_select_frame_vars(nir, &frame_vars, &local_vars);
   } else {
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_variable_in_list(var, &impl->locals)
            local_vars++;
      }
   }
   /* Only temps live across a shader call need continuation frame storage.
    * The others remain ordinary locals of the inlined stage. */
   nir_variable_mode temps = has_calls ? nir_var_shader_temp : 0;
   nir_lower_vars_to_explicit_types(nir, temps | nir_var_shader_call_data | nir_var_ray_hit_attrib, glsl_get_natural_size_align_bytes);
   ivk_lower_ray_tracing_derefs(nir);
   nir_lower_explicit_io(nir, temps | nir_var_shader_temp, nir_address_format_32bit_offset);
   nir_shader_intrinsics_pass(nir, ivk_move_ray_tracing_intrinsic, nir_metadata_control_flow, NULL);
   ivk_rt_optimize(nir);
   unsigned frame_prefix = nir->scratch_size;
   bool marked = inline_traces && nir->info.stage != MESA_SHADER_ANY_HIT && nir->info.stage != MESA_SHADER_INTERSECTION;
   if (marked)
      ivk_rt_mark_inline_traces(nir);
   if (nir->info.stage != MESA_SHADER_ANY_HIT && nir->info.stage != MESA_SHADER_INTERSECTION) {
      const nir_lower_shader_calls_options calls = {.address_format = nir_address_format_32bit_offset, .stack_alignment = 16};
      nir_lower_shader_calls(nir, &calls, &stage->resumes, &stage->resume_count, nir);
   }
   unsigned frame_before = nir->scratch_size;
   const char *pack_skip = ivk_rt_pack_frames(stage, frame_prefix);
   stage->stack_size = nir->scratch_size;
   if (marked) {
      /* In-place callees start above the caller's whole frame. */
      ivk_rt_set_inline_frames(nir, nir->scratch_size);
      for (unsigned i = 0; i < stage->resume_count; i++)
         ivk_rt_set_inline_frames(stage->resumes[i], nir->scratch_size);
   }
   if (ir_debug(IR_DEBUG_RT))
      fprintf(stderr, "IVK_RT_STAGE stage=%s stack_size=%u frame_before=%u frame_after=%u frame_prefix=%u pack_skip=%s frame_vars=%u local_vars=%u\n",
              _mesa_shader_stage_to_string(nir->info.stage), stage->stack_size,
              frame_before, stage->stack_size, frame_prefix, pack_skip, frame_vars, local_vars);
   struct blob blob;
   blob_init(&blob);
   nir_serialize(&blob, nir, true);
   if (blob.out_of_memory) {
      blob_finish(&blob);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   _mesa_blake3_compute(blob.data, blob.size, stage->lowered_hash);
   blob_finish(&blob);
   return VK_SUCCESS;
}

static void
ivk_rt_inline_stage(nir_builder *b, struct ivk_ray_tracing_pipeline_compiler *compiler,
                    nir_shader *stage, uint32_t resume_base)
{
   nir_shader *copy = nir_shader_clone(NULL, stage);
   compiler->pipeline->current_resume_base = resume_base;
   nir_function_impl *entry = nir_shader_get_entrypoint(copy);
   nir_builder lower = nir_builder_create(entry);
   nir_foreach_block(block, entry) {
      nir_foreach_instr_safe(instr, block)
         ivk_lower_ray_tracing_instr(&lower, instr, compiler);
   }
   nir_metadata_invalidate(copy);
   nir_lower_continue_constructs(copy);
   nir_lower_returns(copy);
   nir_inline_functions(copy);
   nir_remove_non_entrypoints(copy);
   /* Synchronous stage functions are owned by this temporary continuation. */
   _mesa_hash_table_clear(compiler->functions, NULL);
   nir_function_impl *impl = nir_function_impl_clone(b->shader, nir_shader_get_entrypoint(copy));
   struct hash_table *remap = _mesa_pointer_hash_table_create(NULL);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *deref = nir_instr_as_deref(instr);
         if (deref->deref_type != nir_deref_type_var || deref->var->data.mode == nir_var_function_temp)
            continue;
         bool shared = false;
         nir_foreach_variable_in_list(var, &b->shader->variables)
            shared |= var == deref->var;
         if (shared)
            continue;
         struct hash_entry *entry = _mesa_hash_table_search(remap, deref->var);
         if (!entry) {
            nir_variable *var = nir_variable_clone(deref->var, b->shader);
            nir_shader_add_variable(b->shader, var);
            entry = _mesa_hash_table_insert(remap, deref->var, var);
         }
         deref->var = entry->data;
      }
   }
   nir_function *function = nir_function_create(b->shader, "rt stage");
   nir_function_set_impl(function, impl);
   nir_build_call(b, function, 0, NULL);
   ralloc_free(remap);
   ralloc_free(copy);
}

static bool
ivk_rt_is_lds_tier(const nir_variable *var)
{
   return var && var->data.mode == nir_var_mem_shared && var->name &&
          !strcmp(var->name, IVK_RT_LDS_STACK_NAME);
}

/* waves_per_simd: occupancy the kernel's register budget allows, 0 when
 * uncapped (see below). */
static void
ivk_rt_specialize_lds(nir_shader *nir, const struct ir_hip_device_info *info, unsigned waves_per_simd)
{
   unsigned lanes = nir->info.workgroup_size[0] * nir->info.workgroup_size[1] *
                    nir->info.workgroup_size[2];
   /* Include ordinary NIR shared memory plus the HIP wrapper's static
    * uint3 counts (rounded up for its alignment). Dynamic LDS is align(16).
    * Uncapped kernels conservatively budget the maximum thread occupancy,
    * not an assumed VGPR count. KFD simd_count is the whole device's count. */
   uint64_t existing = align(nir->info.shared_size, 16);
   nir_variable *tier = NULL;
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_shared) {
      if (ivk_rt_is_lds_tier(var)) {
         if (!tier)
            tier = var;
      } else {
         unsigned size, alignment;
         glsl_get_natural_size_align_bytes(var->type, &size, &alignment);
         existing = align(existing, MAX2(alignment, 16)) + align(size, 16);
      }
   }
   existing = align(existing, 16) + 16; /* wrapper counts */
   unsigned n = 0, resident = 0;
   if (tier && lanes && info->shared_size_per_cu && info->shared_size &&
       info->max_threads_per_cu && info->subgroup_size && info->compute_units && info->simd_count &&
       !(info->simd_count % info->compute_units)) {
      unsigned waves = info->max_threads_per_cu / info->subgroup_size;
      unsigned simds = info->simd_count / info->compute_units;
      /* An uncapped megakernel takes the registers it needs; RT megakernels
       * need more than half the register file, so one wave per SIMD is
       * resident and an LDS stack sized for that costs no occupancy. */
      if (waves_per_simd)
         waves = MIN2(waves, waves_per_simd * simds);
      else if (!ir_debug(IR_DEBUG_NO_RT_LDS))
         waves = MIN2(waves, simds);
      unsigned waves_per_wg = DIV_ROUND_UP(lanes, info->subgroup_size);
      /* Round up to avoid understating residency for a fractional WG target. */
      resident = DIV_ROUND_UP(waves, waves_per_wg);
      for (unsigned candidate = 64; resident && candidate >= 8; candidate >>= 1) {
         uint64_t bytes = (uint64_t)candidate * 4 * lanes + existing;
         if (bytes <= info->shared_size && bytes * resident <= info->shared_size_per_cu) {
            n = candidate;
            break;
         }
      }
      /* A ring shallower than 16 entries spills deep traversals to scratch
       * (measured at four waves per SIMD: 15 entries beat 8 by 3%); any
       * size works (ivk_rt_lds_slot), so use what the occupancy leaves. */
      for (unsigned candidate = 15; n && n < 16 && candidate > n; candidate--) {
         uint64_t bytes = (uint64_t)candidate * 4 * lanes + existing;
         if (bytes <= info->shared_size && bytes * resident <= info->shared_size_per_cu) {
            n = candidate;
            break;
         }
      }
   }
   /* Pipeline traversal finishes before CH/miss dispatch. Eligible RQ stages
    * have a single scalar query and no trace/callable suspension; AH/IS are
    * excluded because they run synchronously inside traversal. Different
    * lanes own disjoint slots even when executing different stages. Hence
    * all eligible tiers can alias one region without live-state overlap. */
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic != nir_intrinsic_deref_implicit_array_length)
                  continue;
               nir_deref_instr *deref = nir_src_as_deref(in->src[0]);
               if (!ivk_rt_is_lds_tier(nir_deref_instr_get_variable(deref)))
                  continue;
               nir_builder b = nir_builder_at(nir_before_instr(instr));
               nir_def_replace(&in->def, nir_imm_int(&b, n));
            } else if (instr->type == nir_instr_type_deref) {
               nir_deref_instr *deref = nir_instr_as_deref(instr);
               if (deref->deref_type == nir_deref_type_var && ivk_rt_is_lds_tier(deref->var))
                  deref->var = tier;
            }
         }
      }
      nir_progress(true, impl, nir_metadata_control_flow);
   }
   nir_foreach_variable_with_modes_safe(var, nir, nir_var_mem_shared) {
      if (ivk_rt_is_lds_tier(var) && var != tier)
         exec_node_remove(&var->node);
   }
   if (tier && n) {
      tier->type = glsl_array_type(glsl_uint_type(), n * lanes, 0);
      nir_fixup_deref_types(nir);
      /* Define this lane's tier at kernel entry, just like the af435e61
       * scratch definition. No cross-lane initialization/barrier is needed. */
      nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(nir)));
      nir_def *lane = nir_load_local_invocation_index(&b);
      for (unsigned i = 0; i < n; i++) {
         nir_def *index = nir_iadd_imm(&b, lane, i * lanes);
         nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, tier), index),
                         nir_imm_int(&b, IVK_BVH_INVALID_NODE), 1);
      }
   }
   ivk_rt_optimize(nir);
   nir_remove_dead_variables(nir, nir_var_mem_shared, NULL);
   if (ir_debug(IR_DEBUG_RT))
      fprintf(stderr, "IVK_RT_STACK waves_per_simd=%u lds_entries=%u lanes=%u resident_wg=%u lds_per_cu=%u existing_lds=%llu\n",
              waves_per_simd, n, lanes, resident,
              info->shared_size_per_cu, (unsigned long long)existing);
}

/* Private stage-entry marker: no execution or memory synchronization. Unlike
 * the AMD value barriers it has neither CAN_ELIMINATE nor CAN_REORDER. The HIP
 * emitter recognizes this exact signature and launders its descriptor roots.
 */
static void
ivk_rt_stage_entry(nir_builder *b)
{
   nir_barrier(b, .execution_scope = SCOPE_NONE, .memory_scope = SCOPE_NONE,
               .memory_semantics = 0, .memory_modes = nir_var_mem_ubo);
}

/* Do this after inlining, including synchronous AH/IS bodies, but before CSE.
 * A barrier on a loaded UBO value alone is too late: CSE could share the load
 * with the preheader. Give every stage a distinct opaque zero binding offset
 * instead, so both NIR and LLVM must derive its addresses locally. This covers
 * launch dimensions, SSP arguments and application descriptors/push constants
 * without changing their arithmetic or duplicating unused input loads.
 */
static void
ivk_rt_localize_stage_inputs(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_metadata_require(impl, nir_metadata_dominance);
   nir_foreach_block(entry, impl) {
      nir_intrinsic_instr *marker = NULL;
      nir_foreach_instr(instr, entry) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         if (in->intrinsic == nir_intrinsic_barrier &&
             nir_intrinsic_execution_scope(in) == SCOPE_NONE &&
             nir_intrinsic_memory_scope(in) == SCOPE_NONE &&
             nir_intrinsic_memory_semantics(in) == 0 &&
             nir_intrinsic_memory_modes(in) == nir_var_mem_ubo) {
            marker = in;
            break;
         }
      }
      if (!marker)
         continue;
      nir_builder b = nir_builder_at(nir_after_instr(&marker->instr));
      nir_def *binding_zero = nir_optimization_barrier_sgpr_amd(&b, 32, nir_imm_int(&b, 0));
      nir_def *raw_id = nir_load_global_invocation_id(&b, 32);
      nir_def *id = nir_optimization_barrier_vgpr_amd(&b, 32, raw_id);
      nir_foreach_block(block, impl) {
         if (!nir_block_dominates(entry, block))
            continue;
         bool below = block != entry;
         nir_foreach_instr_safe(instr, block) {
            if (instr == nir_def_instr(id)) {
               below = true;
               continue;
            }
            if (!below || instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            b.cursor = nir_before_instr(instr);
            if (in->intrinsic == nir_intrinsic_load_global_invocation_id) {
               nir_def_replace(&in->def, id);
            } else if (in->intrinsic == nir_intrinsic_load_ubo ||
                       in->intrinsic == nir_intrinsic_load_ubo_vec4) {
               nir_src_rewrite(&in->src[0], nir_iadd(&b, in->src[0].ssa, binding_zero));
            }
         }
      }
   }
   nir_progress(true, impl, nir_metadata_control_flow);
}

/* Waves per SIMD of the register-capped megakernel, 0 = uncapped. */
static unsigned
ivk_rt_lean_waves(struct ivk_device *device)
{
   if (ir_debug(IR_DEBUG_NO_RT_CAP))
      return 0;
   return ir_target_waves_per_eu(ir_hip_target(device->hip), IR_KERNEL_RT_LEAN);
}

static VkResult
ivk_rt_compile_variant_rows(struct ivk_device *device, struct ivk_rt_pipeline *pipeline,
                            const VkAllocationCallbacks *alloc, enum ivk_rt_variant_mode mode, bool wave2,
                            unsigned rows, struct ivk_shader **output);

static VkResult
ivk_rt_compile_variant(struct ivk_device *device, struct ivk_rt_pipeline *pipeline,
                       const VkAllocationCallbacks *alloc, enum ivk_rt_variant_mode mode, bool wave2,
                       struct ivk_shader **output)
{
   return ivk_rt_compile_variant_rows(device, pipeline, alloc, mode, wave2, 1, output);
}

/* rows > 1: workgroups of rows waves, one launch row of IVK_RT_WORKGROUP_LANES per wave (legacy mode only). */
static VkResult
ivk_rt_compile_variant_rows(struct ivk_device *device, struct ivk_rt_pipeline *pipeline,
                            const VkAllocationCallbacks *alloc, enum ivk_rt_variant_mode mode, bool wave2,
                            unsigned rows, struct ivk_shader **output)
{
   const nir_shader_compiler_options *options = device->vk.shader_ops->get_nir_options(device->vk.physical, MESA_SHADER_COMPUTE, &vk_robustness_disabled);
   unsigned lean = wave2 ? 0 : ivk_rt_lean_waves(device);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, options, wave2 ?
      IVK_RT_MEGAKERNEL_WAVE2_NAME : lean ? IVK_RT_MEGAKERNEL_LEAN_NAME : IVK_RT_MEGAKERNEL_NAME);
   b.shader->info.workgroup_size[0] = IVK_RT_WORKGROUP_LANES;
   b.shader->info.workgroup_size[1] = rows;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.first_ubo_is_default_ubo = true;
   struct ivk_ray_tracing_pipeline_compiler compiler = {.pipeline = pipeline, .flags = pipeline->vk.flags, .ss_mode = mode};
   compiler.lean = lean != 0;
   ivk_ray_tracing_state_init(b.shader, &compiler);
   if (mode == IVK_RT_VARIANT_SPLIT || mode == IVK_RT_VARIANT_REPAIR)
      for (unsigned field = 0; field < 32; field++)
         if (pipeline->ss_carry_fields & (1u << field))
            compiler.ss_fresh[field] = nir_variable_create(b.shader, nir_var_shader_temp, glsl_uint_type(), "ss fresh payload write");
   compiler.functions = _mesa_pointer_hash_table_create(NULL);
   compiler.next_pc = nir_variable_create(b.shader, nir_var_shader_temp, glsl_uint_type(), "next stage");
   compiler.suspend_percent = getenv("INSTINCT_EXP_RT_SUSPEND") ? atoi(getenv("INSTINCT_EXP_RT_SUSPEND")) : 0; /* EXPERIMENT */
   if (compiler.suspend_percent) {
      compiler.trav_live = nir_variable_create(b.shader, nir_var_shader_temp, glsl_bool_type(), "traversal live");
      compiler.trav_suspended = nir_variable_create(b.shader, nir_var_shader_temp, glsl_bool_type(), "traversal suspended");
   }
   compiler.call_depth = nir_variable_create(b.shader, nir_var_shader_temp, glsl_uint_type(), "call depth");
   bool has_callable = false;
   for (uint32_t i = 0; i < pipeline->stage_count; i++)
      has_callable |= pipeline->stages[i].nir->info.stage == MESA_SHADER_CALLABLE;
   /* Callable nesting is separate from trace recursion. Do not reserve that
    * budget for pipelines which cannot execute a callable stage. */
   uint32_t stack_depth = pipeline->recursion_depth + (has_callable ? 32 : 1);
   const struct glsl_type *array = glsl_array_type(glsl_uint_type(), stack_depth, 0);
   compiler.return_pc = nir_variable_create(b.shader, nir_var_shader_temp, array, "return stage");
   compiler.return_sp = nir_variable_create(b.shader, nir_var_shader_temp, array, "return stack");
   compiler.return_payload = nir_variable_create(b.shader, nir_var_shader_temp, array, "return payload");
   const bool legacy = mode == IVK_RT_VARIANT_LEGACY;
   if (legacy) {
      compiler.launch_id = nir_variable_create(b.shader, nir_var_shader_temp, glsl_uvec_type(3), "launch id");
      if (ir_debug(IR_DEBUG_RT_STATS))
         for (unsigned i = 0; i < IVK_RT_STAT_COUNT; i++)
            compiler.stats[i] = nir_variable_create(b.shader, nir_var_shader_temp, glsl_uint_type(), "rt stat");
   }
   nir_def *id = nir_load_global_invocation_id(&b, 32);
   if (rows > 1) {
      /* Wave k of workgroup j takes launch row k * groups + j: the waves sharing a CU trace rows far apart, so
       * neighbouring (similarly expensive) rows do not all land on one CU. */
      nir_def *local = nir_load_local_invocation_id(&b), *group = nir_load_workgroup_id(&b);
      nir_def *row = nir_iadd(&b, nir_imul(&b, nir_channel(&b, local, 1), nir_channel(&b, nir_load_num_workgroups(&b), 1)),
                              nir_channel(&b, group, 1));
      id = nir_vec3(&b, nir_channel(&b, id, 0), row, nir_channel(&b, id, 2));
   }
   nir_def *size = ivk_load_trace_ray_command_field(&b, offsetof(VkTraceRaysIndirectCommand2KHR, width), 3, 32);
   nir_def *outside;
   if (mode == IVK_RT_VARIANT_FIX_LIST || mode == IVK_RT_VARIANT_REPAIR) {
      nir_def *count = nir_load_global(&b, 1, 32,
         ivk_ss_arg(&b, offsetof(struct ivk_rt_ss_args, fix_count), 64), .align_mul = 4);
      if (mode == IVK_RT_VARIANT_REPAIR) count = nir_imul(&b, count, ivk_ss_arg(&b, offsetof(struct ivk_rt_ss_args, S), 32));
      outside = nir_uge(&b, nir_channel(&b, id, 0), count);
   } else if (mode == IVK_RT_VARIANT_SPLIT) {
      nir_def *S = ivk_ss_arg(&b, offsetof(struct ivk_rt_ss_args, S), 32);
      nir_def *P = nir_imul(&b, nir_u2u64(&b, nir_channel(&b, size, 0)),
         nir_imul(&b, nir_u2u64(&b, nir_channel(&b, size, 1)), nir_u2u64(&b, nir_channel(&b, size, 2))));
      nir_def *capacity = ivk_ss_arg(&b, offsetof(struct ivk_rt_ss_args, capacity), 32);
      nir_push_if(&b, nir_ior(&b, nir_ult(&b, nir_u2u64(&b, capacity), P), nir_ieq_imm(&b, S, 0)));
      nir_jump(&b, nir_jump_return);
      nir_pop_if(&b, NULL);
      nir_def *xlimit = nir_imul(&b, nir_u2u64(&b, nir_channel(&b, size, 0)), nir_u2u64(&b, S));
      outside = nir_ior(&b, nir_uge(&b, nir_u2u64(&b, nir_channel(&b, id, 0)), xlimit),
         nir_ior(&b, nir_uge(&b, nir_channel(&b, id, 1), nir_channel(&b, size, 1)),
                      nir_uge(&b, nir_channel(&b, id, 2), nir_channel(&b, size, 2))));
   } else {
      if (legacy) {
         /* 8x8 tiles: compact pixel groups share rays' coherence and cost. */
         nir_def *tiled = nir_ine_imm(&b, ivk_ss_arg(&b, offsetof(struct ivk_rt_ss_args, tiled), 32), 0);
         nir_def *lane = nir_channel(&b, id, 0);
         nir_def *tile = nir_ushr_imm(&b, lane, 6), *sub = nir_iand_imm(&b, lane, 63);
         nir_def *tiles_x = nir_ushr_imm(&b, nir_iadd_imm(&b, nir_channel(&b, size, 0), 7), 3);
         nir_def *tx = nir_iadd(&b, nir_imul_imm(&b, nir_umod(&b, tile, tiles_x), 8), nir_iand_imm(&b, sub, 7));
         nir_def *ty = nir_iadd(&b, nir_imul_imm(&b, nir_udiv(&b, tile, tiles_x), 8), nir_ushr_imm(&b, sub, 3));
         id = nir_bcsel(&b, tiled, nir_vec3(&b, tx, ty, nir_imm_int(&b, 0)), id);
      }
      outside = nir_bany(&b, nir_uge(&b, id, size));
   }
   /* Persistent legacy launches size the grid to resident lanes and take
    * launch indices from work_counter (see ivk_record_rt_legacy). */
   nir_def *persistent = NULL;
   nir_variable *need = NULL;
   if (legacy) {
      persistent = nir_ine_imm(&b, ivk_ss_arg(&b, offsetof(struct ivk_rt_ss_args, work_counter), 64), 0);
      outside = nir_iand(&b, outside, nir_inot(&b, persistent));
   }
   nir_push_if(&b, outside);
   nir_jump(&b, nir_jump_return);
   nir_pop_if(&b, NULL);
   if (legacy) {
      need = nir_local_variable_create(nir_shader_get_entrypoint(b.shader), glsl_bool_type(), "rt fetch launch");
      nir_store_var(&b, need, persistent, 1);
      nir_store_var(&b, compiler.launch_id, id, 0x7);
      for (unsigned i = 0; compiler.stats[0] && i < IVK_RT_STAT_COUNT; i++)
         nir_store_var(&b, compiler.stats[i], i == IVK_RT_STAT_LAUNCHES ? nir_b2i32(&b, nir_inot(&b, persistent)) : nir_imm_int(&b, 0), 1);
   }
   nir_store_var(&b, compiler.state.stack_ptr, nir_load_ray_tracing_stack_base_lvp(&b), 1);
   nir_store_var(&b, compiler.call_depth, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, compiler.state.shader_call_data_offset, nir_imm_int(&b, 0), 1);
   if (compiler.trav_live)
      nir_store_var(&b, compiler.trav_live, nir_imm_false(&b), 1);
   struct ivk_sbt_entry raygen = ivk_load_sbt_entry(&b, NULL, offsetof(VkTraceRaysIndirectCommand2KHR, raygenShaderRecordAddress), 0);
   nir_store_var(&b, compiler.state.shader_record_ptr, raygen.shader_record_ptr, 1);
   nir_store_var(&b, compiler.next_pc, nir_imm_int(&b, 0), 1);
   uint32_t pc = 1, raygen_frame = 0, nested_frame = 0;
   if (mode == IVK_RT_VARIANT_SPLIT || mode == IVK_RT_VARIANT_REPAIR)
      for (unsigned i = 0; i < pipeline->stage_count; i++)
         pc = MAX2(pc, pipeline->stages[i].pc + 1);
   for (uint32_t i = 0; i < pipeline->stage_count; i++) {
      struct ivk_rt_stage *stage = pipeline->stages + i;
      if (stage->canonical != i) {
         stage->pc = pipeline->stages[stage->canonical].pc;
         stage->resume_base = pipeline->stages[stage->canonical].resume_base;
         continue;
      }
      if (mode != IVK_RT_VARIANT_SPLIT && mode != IVK_RT_VARIANT_REPAIR)
         stage->pc = pc++;
      stage->resume_base = pc;
      pc += stage->resume_count;
      /* Raygen can only own depth zero. All other stages, including the
       * synchronous intersection/any-hit shaders, may use a nested frame. */
      if (stage->nir->info.stage == MESA_SHADER_RAYGEN)
         raygen_frame = MAX2(raygen_frame, stage->stack_size);
      else
         nested_frame = MAX2(nested_frame, stage->stack_size);
   }
   compiler.traversal_pc = pc;
   for (uint32_t i = 0; i < pipeline->group_count; i++) {
      struct ivk_ray_tracing_group *group = pipeline->groups + i;
      group->handle.recursive = group->recursive_index == VK_SHADER_UNUSED_KHR ? 0 :
         pipeline->stages[group->recursive_index].pc;
   }
   for (uint32_t i = 0; i < pipeline->group_count; i++) {
      struct ivk_ray_tracing_group *group = pipeline->groups + i;
      if (group->recursive_index == VK_SHADER_UNUSED_KHR || pipeline->stages[group->recursive_index].nir->info.stage != MESA_SHADER_RAYGEN)
         continue;
      nir_push_if(&b, nir_ieq_imm(&b, raygen.value, group->handle.index));
      nir_store_var(&b, compiler.next_pc, nir_imm_int(&b, pipeline->stages[group->recursive_index].pc), 1);
      nir_pop_if(&b, NULL);
   }
   nir_def *raygen_pc = nir_imm_int(&b, 0);
   for (uint32_t i = 0; i < pipeline->group_count; i++) {
      struct ivk_ray_tracing_group *group = pipeline->groups + i;
      if (group->recursive_index == VK_SHADER_UNUSED_KHR || pipeline->stages[group->recursive_index].nir->info.stage != MESA_SHADER_RAYGEN)
         continue;
      raygen_pc = nir_bcsel(&b, nir_ieq_imm(&b, raygen.value, group->handle.index),
                            nir_imm_int(&b, pipeline->stages[group->recursive_index].pc), raygen_pc);
   }
   nir_variable *park_wait = nir_local_variable_create(nir_shader_get_entrypoint(b.shader),
                                                       glsl_uint_type(), "traversal park wait");
   nir_store_var(&b, park_wait, nir_imm_int(&b, 0), 1);
   nir_push_loop(&b);
   if (legacy) {
      /* Lanes without a launch index take the next ones, one atomic per wave. */
      nir_def *n = nir_load_var(&b, need);
      nir_push_if(&b, nir_vote_any(&b, 1, n));
      nir_def *mask = nir_ballot(&b, 2, 32, n);
      nir_def *lo = nir_channel(&b, mask, 0), *hi = nir_channel(&b, mask, 1);
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *upper = nir_uge_imm(&b, lane, 32);
      nir_def *below = nir_iadd_imm(&b, nir_ishl(&b, nir_imm_int(&b, 1), nir_iand_imm(&b, lane, 31)), -1);
      nir_def *prefix = nir_iadd(&b, nir_bit_count(&b, nir_iand(&b, lo, nir_bcsel(&b, upper, nir_imm_int(&b, ~0), below))),
                                     nir_bit_count(&b, nir_iand(&b, hi, nir_bcsel(&b, upper, below, nir_imm_int(&b, 0)))));
      nir_def *count = nir_iadd(&b, nir_bit_count(&b, lo), nir_bit_count(&b, hi));
      nir_push_if(&b, nir_elect(&b, 1));
      nir_def *taken = nir_global_atomic(&b, 32, ivk_ss_arg(&b, offsetof(struct ivk_rt_ss_args, work_counter), 64),
                                         count, .atomic_op = nir_atomic_op_iadd);
      nir_pop_if(&b, NULL);
      nir_def *base = nir_read_first_invocation(&b, nir_if_phi(&b, taken, nir_undef(&b, 1, 32)));
      nir_push_if(&b, n);
      nir_def *index = nir_iadd(&b, base, prefix);
      nir_def *w = nir_channel(&b, size, 0), *h = nir_channel(&b, size, 1);
      nir_def *plane = nir_imul(&b, w, h);
      nir_break_if(&b, nir_uge(&b, index, nir_imul(&b, plane, nir_channel(&b, size, 2))));
      nir_store_var(&b, compiler.launch_id,
                    nir_vec3(&b, nir_umod(&b, index, w), nir_udiv(&b, nir_umod(&b, index, plane), w), nir_udiv(&b, index, plane)), 0x7);
      nir_store_var(&b, compiler.state.stack_ptr, nir_load_ray_tracing_stack_base_lvp(&b), 1);
      nir_store_var(&b, compiler.call_depth, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, compiler.state.shader_call_data_offset, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, compiler.state.shader_record_ptr, raygen.shader_record_ptr, 1);
      nir_store_var(&b, compiler.next_pc, raygen_pc, 1);
      nir_store_var(&b, park_wait, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, need, nir_imm_false(&b), 1);
      if (compiler.trav_live)
         nir_store_var(&b, compiler.trav_live, nir_imm_false(&b), 1);
      if (compiler.stats[0])
         ivk_rt_stat_add(&b, nir_build_deref_var(&b, compiler.stats[IVK_RT_STAT_LAUNCHES]), nir_imm_int(&b, 1));
      nir_pop_if(&b, NULL);
      nir_pop_if(&b, NULL);
      if (compiler.stats[0]) {
         ivk_rt_stat_add(&b, nir_build_deref_var(&b, compiler.stats[IVK_RT_STAT_LOOP_LANES]), nir_imm_int(&b, 1));
         ivk_rt_stat_add(&b, nir_build_deref_var(&b, compiler.stats[IVK_RT_STAT_LOOP_WAVE_ITERS]), nir_b2i32(&b, nir_elect(&b, 1)));
      }
   }
   nir_def *current_pc = nir_load_var(&b, compiler.next_pc);
   /* Park traversal lanes until all live lanes are ready, or the bounded
    * wait expires. Other lanes keep running their own stages meanwhile.
    * The vote uses the active lanes, excluding lanes which already broke.
    */
   nir_def *wants_trav = nir_ieq_imm(&b, current_pc, compiler.traversal_pc);
   nir_def *all_ready = nir_vote_all(&b, 1, wants_trav);
   nir_def *wait_ct = nir_load_var(&b, park_wait);
   nir_def *run_trav = nir_iand(&b, wants_trav,
                                nir_ior(&b, all_ready, nir_uge_imm(&b, wait_ct, IVK_RT_PARK_MAX)));
   nir_def *park = nir_iand(&b, wants_trav, nir_inot(&b, run_trav));
   nir_push_if(&b, park);
   nir_store_var(&b, park_wait, nir_iadd_imm(&b, wait_ct, 1), 1);
   nir_pop_if(&b, NULL);
   /* A parked lane retains next_pc and executes none of the dispatch body. */
   nir_push_if(&b, nir_inot(&b, park));
   nir_store_var(&b, park_wait, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, compiler.next_pc, nir_imm_int(&b, 0), 1);
   nir_push_if(&b, run_trav);
   ivk_rt_stage_entry(&b);
   ivk_rt_traverse(&b, &compiler, false, -1);
   nir_pop_if(&b, NULL);
   unsigned dispatch_ifs = 0;
   for (uint32_t i = 0; i < pipeline->stage_count; i++) {
      struct ivk_rt_stage *stage = pipeline->stages + i;
      if (stage->canonical != i || stage->nir->info.stage == MESA_SHADER_ANY_HIT || stage->nir->info.stage == MESA_SHADER_INTERSECTION)
         continue;
      for (uint32_t j = 0; j <= stage->resume_count; j++) {
         uint32_t entry_pc = j ? stage->resume_base + j - 1 : stage->pc;
         nir_push_if(&b, nir_ieq_imm(&b, current_pc, entry_pc));
         ivk_rt_stage_entry(&b);
         /* Only a fresh raygen entry owns the raygen record. A resume must
          * retain the dispatched record state, just as before this change. */
         if (!j && stage->nir->info.stage == MESA_SHADER_RAYGEN) {
            nir_def *record = ivk_load_trace_ray_command_field(&b,
               offsetof(VkTraceRaysIndirectCommand2KHR, raygenShaderRecordAddress), 1, 64);
            nir_store_var(&b, compiler.state.shader_record_ptr,
                          nir_iadd_imm(&b, record, IVK_RAY_TRACING_GROUP_HANDLE_SIZE), 1);
         }
         /* A register-capped kernel outlines each stage (see
          * ir_nir_plan_regions): its spills stay in its own function, and
          * the dispatcher loop keeps its state in registers. */
         /* (memory_modes constant: the region reads its inputs lazily) */
         if (lean)
            nir_barrier(&b, .execution_scope = SCOPE_NONE, .memory_scope = SCOPE_NONE, .memory_semantics = 0,
                        .memory_modes = nir_var_mem_constant);
         ivk_rt_inline_stage(&b, &compiler, j ? stage->resumes[j - 1] : stage->nir, stage->resume_base);
         if (lean)
            ivk_rt_outline_marker(&b, true);
         /* Entries are mutually exclusive for the immutable dispatch PC.
          * Remove selected lanes from the remaining compare chain. */
         nir_push_else(&b, NULL);
         dispatch_ifs++;
      }
   }
   for (unsigned i = 0; i < dispatch_ifs; i++)
      nir_pop_if(&b, NULL);
   nir_push_if(&b, nir_ieq_imm(&b, nir_load_var(&b, compiler.next_pc), 0));
   nir_def *depth = nir_load_var(&b, compiler.call_depth);
   nir_push_if(&b, nir_ieq_imm(&b, depth, 0));
   if (legacy) {
      /* A finished persistent lane asks for another launch index. */
      nir_push_if(&b, persistent);
      nir_store_var(&b, need, nir_imm_true(&b), 1);
      nir_push_else(&b, NULL);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
   } else {
      nir_jump(&b, nir_jump_break);
   }
   nir_push_else(&b, NULL);
   depth = nir_iadd_imm(&b, depth, -1);
   nir_store_var(&b, compiler.call_depth, depth, 1);
   nir_store_var(&b, compiler.next_pc, nir_load_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, compiler.return_pc), depth)), 1);
   nir_store_var(&b, compiler.state.stack_ptr, nir_load_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, compiler.return_sp), depth)), 1);
   nir_store_var(&b, compiler.state.shader_call_data_offset, nir_load_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, compiler.return_payload), depth)), 1);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, NULL);
   if (compiler.stats[0]) {
      nir_def *stats = ivk_ss_arg(&b, offsetof(struct ivk_rt_ss_args, stats), 64);
      nir_push_if(&b, nir_ine_imm(&b, stats, 0));
      for (unsigned i = 0; i < IVK_RT_STAT_COUNT; i++)
         nir_global_atomic(&b, 64, nir_iadd_imm(&b, stats, 8 * i),
                           nir_u2u64(&b, nir_load_var(&b, compiler.stats[i])), .atomic_op = nir_atomic_op_iadd);
      nir_pop_if(&b, NULL);
   }
   nir_lower_continue_constructs(b.shader);
   nir_lower_returns(b.shader);
   nir_inline_functions(b.shader);
   nir_remove_non_entrypoints(b.shader);
   nir_lower_returns(b.shader);
   nir_lower_global_vars_to_local(b.shader);
   ivk_rt_localize_stage_inputs(b.shader);
   ivk_rt_optimize(b.shader);
   if (!ir_debug(IR_DEBUG_NO_RT_LATENCY)) {
      ivk_rt_hoist_root_loads(b.shader, compiler.traversal_loop);
      ivk_rt_optimize(b.shader);
   }
   struct ivk_physical_device *physical = container_of(device->vk.physical, struct ivk_physical_device, vk);
   ivk_rt_specialize_lds(b.shader, &physical->info, wave2 ? 2 : lean);
   nir_lower_vars_to_scratch(b.shader, 0, glsl_get_word_size_align_bytes, glsl_get_word_size_align_bytes);
   nir_inline_sysval(b.shader, nir_intrinsic_load_ray_tracing_stack_base_lvp, b.shader->scratch_size);
   uint32_t stack_bytes = align(raygen_frame, 16) +
                          (stack_depth - 1) * align(nested_frame, 16);
   b.shader->scratch_size += stack_bytes;
   if (ir_debug(IR_DEBUG_RT))
      fprintf(stderr, "IVK_RT_STACK depth=%u raygen_frame=%u nested_frame=%u stack_bytes=%u scratch_size=%u\n",
              stack_depth, raygen_frame, nested_frame, stack_bytes, b.shader->scratch_size);
   if (ir_debug(IR_DEBUG_NIR)) nir_print_shader(b.shader, stderr);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   struct vk_shader_compile_info ci = {.nir = b.shader, .stage = MESA_SHADER_COMPUTE};
   struct vk_shader *shader = NULL;
   VkResult result = device->vk.shader_ops->compile(&device->vk, 1, &ci, NULL, &device->vk.enabled_features, alloc, &shader);
   *output = shader ? container_of(shader, struct ivk_shader, vk) : NULL;
   _mesa_hash_table_destroy(compiler.functions, NULL);
   return result;
}

static VkResult
ivk_rt_compile_reduce(struct ivk_device *device, struct ivk_rt_pipeline *pipeline,
                      const VkAllocationCallbacks *alloc, nir_shader *nir, bool list)
{
   nir_builder b = nir_builder_create(nir_shader_get_entrypoint(nir));
   struct ivk_ray_tracing_pipeline_compiler compiler = {.pipeline = pipeline, .ss_mode = list ? IVK_RT_VARIANT_REDUCE_LIST : IVK_RT_VARIANT_REDUCE};
   ivk_ray_tracing_state_init(nir, &compiler);
   b.cursor = nir_before_impl(b.impl);
   nir_def *id = nir_load_global_invocation_id(&b, 32);
   nir_def *size = ivk_load_trace_ray_command_field(&b, offsetof(VkTraceRaysIndirectCommand2KHR, width), 3, 32);
   nir_def *P = nir_imul(&b, nir_u2u64(&b, nir_channel(&b, size, 0)), nir_imul(&b, nir_u2u64(&b, nir_channel(&b, size, 1)), nir_u2u64(&b, nir_channel(&b, size, 2))));
   nir_def *capacity = ivk_ss_arg(&b, offsetof(struct ivk_rt_ss_args, capacity), 32);
   nir_def *limit = list ? nir_u2u64(&b, nir_load_global(&b, 1, 32, ivk_ss_arg(&b, offsetof(struct ivk_rt_ss_args, input_count), 64), .align_mul = 4)) : P;
   nir_push_if(&b, nir_ior(&b, nir_uge(&b, nir_u2u64(&b, nir_channel(&b, id, 0)), limit), nir_ult(&b, nir_u2u64(&b, capacity), P)));
   nir_jump(&b, nir_jump_return);
   nir_pop_if(&b, NULL);
   struct ivk_sbt_entry raygen = ivk_load_sbt_entry(&b, NULL, offsetof(VkTraceRaysIndirectCommand2KHR, raygenShaderRecordAddress), 0);
   nir_store_var(&b, compiler.state.shader_record_ptr, raygen.shader_record_ptr, 1);
   nir_foreach_block(block, b.impl) nir_foreach_instr_safe(instr, block)
      ivk_lower_ray_tracing_instr(&b, instr, &compiler);
   nir->info.stage = MESA_SHADER_COMPUTE;
   nir->info.workgroup_size[0] = IVK_RT_WORKGROUP_LANES;
   nir->info.workgroup_size[1] = nir->info.workgroup_size[2] = 1;
   nir_lower_returns(nir);
   nir_lower_global_vars_to_local(nir);
   ivk_rt_optimize(nir);
   struct ivk_physical_device *physical = container_of(device->vk.physical, struct ivk_physical_device, vk);
   ivk_rt_specialize_lds(nir, &physical->info, 0);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   struct vk_shader_compile_info ci = {.nir = nir, .stage = MESA_SHADER_COMPUTE};
   struct vk_shader *shader = NULL;
   VkResult result = device->vk.shader_ops->compile(&device->vk, 1, &ci, NULL, &device->vk.enabled_features, alloc, &shader);
   struct ivk_shader **output = list ? &pipeline->ss_reduce_list_shader : &pipeline->ss_reduce_shader;
   *output = shader ? container_of(shader, struct ivk_shader, vk) : NULL;
   return result;
}

VkResult
ivk_rt_compile_ss_fix(struct ivk_device *device, struct ivk_rt_pipeline *pipeline,
                      const VkAllocationCallbacks *alloc)
{
   if (!pipeline->ss_enabled || pipeline->ss_fix_shader)
      return VK_SUCCESS;
   return ivk_rt_compile_variant(device, pipeline, alloc, IVK_RT_VARIANT_FIX_LIST, false, &pipeline->ss_fix_shader);
}

static VkResult
ivk_rt_compile(struct ivk_device *device, struct ivk_rt_pipeline *pipeline,
               const VkAllocationCallbacks *alloc)
{
   VkResult result = ivk_rt_compile_variant(device, pipeline, alloc, IVK_RT_VARIANT_LEGACY, false, &pipeline->shader);
   if (result != VK_SUCCESS)
      return result;
   pipeline->lean_waves = ivk_rt_lean_waves(device);
   /* A capped kernel lets several waves share a SIMD, and a launch of at most one wave per SIMD then gets a
    * scheduling-dependent wave placement (the slowest wave sometimes shares its SIMD). The spread variant's
    * multi-wave workgroups put their waves on distinct SIMDs. Optional: launches fall back without it. */
   if (pipeline->lean_waves >= 2 && !ir_debug(IR_DEBUG_NO_RT_SPREAD) &&
       ivk_rt_compile_variant_rows(device, pipeline, alloc, IVK_RT_VARIANT_LEGACY, false, IVK_RT_SPREAD_ROWS,
                                   &pipeline->spread_shader) != VK_SUCCESS)
      pipeline->spread_shader = NULL;
   unsigned rg = UINT_MAX;
   for (unsigned i = 0; i < pipeline->stage_count; i++) {
      if (pipeline->stages[i].nir->info.stage != MESA_SHADER_RAYGEN)
         continue;
      if (rg != UINT_MAX)
         return VK_SUCCESS;
      rg = i;
   }
   if (rg == UINT_MAX || !pipeline->stages[rg].ss_front)
      return VK_SUCCESS;
   nir_shader *split = nir_shader_clone(NULL, pipeline->stages[rg].ss_front);
   unsigned words = 0;
   nir_shader *reduce = NULL, *repair = NULL;
   if (!ivk_rt_sample_split(pipeline, split, &words, &reduce, &repair)) {
      ralloc_free(split);
      return VK_SUCCESS;
   }
   struct ivk_rt_stage *legacy = pipeline->stages;
   struct ivk_rt_stage *stages = vk_zalloc(&pipeline->allocator, MAX2(pipeline->stage_count, 1) * sizeof(*stages), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!stages) {
      ralloc_free(split); ralloc_free(reduce); ralloc_free(repair);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   memcpy(stages, legacy, pipeline->stage_count * sizeof(*stages));
   for (unsigned i = 0; i < pipeline->stage_count; i++) {
      if (i == rg || stages[i].canonical != i) continue;
      stages[i].nir = nir_shader_clone(NULL, legacy[i].ss_front);
      stages[i].resumes = NULL;
      stages[i].resume_count = 0;
      ivk_rt_ss_instrument(stages[i].nir, pipeline->ss_carry_fields);
      result = ivk_rt_lower_stage(&stages[i], pipeline->inline_traces);
      if (result != VK_SUCCESS) break;
   }
   stages[rg].nir = split;
   stages[rg].resumes = NULL;
   stages[rg].resume_count = 0;
   if (result == VK_SUCCESS) result = ivk_rt_lower_stage(&stages[rg], pipeline->inline_traces);
   pipeline->stages = stages;
   if (result == VK_SUCCESS)
      result = ivk_rt_compile_variant(device, pipeline, alloc, IVK_RT_VARIANT_SPLIT, false, &pipeline->ss_shader);
   if (result == VK_SUCCESS)
      result = ivk_rt_compile_variant(device, pipeline, alloc, IVK_RT_VARIANT_SPLIT, true, &pipeline->ss_wave2_shader);
   ralloc_free(split);
   stages[rg] = legacy[rg];
   stages[rg].nir = repair;
   stages[rg].resumes = NULL;
   stages[rg].resume_count = 0;
   if (result == VK_SUCCESS) result = ivk_rt_lower_stage(&stages[rg], pipeline->inline_traces);
   if (result == VK_SUCCESS) result = ivk_rt_compile_variant(device, pipeline, alloc, IVK_RT_VARIANT_REPAIR, false, &pipeline->ss_repair_shader);
   pipeline->stages = legacy;
   ralloc_free(repair);
   for (unsigned i = 0; i < pipeline->stage_count; i++)
      if (i != rg && stages[i].canonical == i) ralloc_free(stages[i].nir);
   vk_free(&pipeline->allocator, stages);
   /* Split and legacy continuation numbering can differ. Restore the legacy
    * SBT mapping, then fixup is compiled from the untouched legacy stages. */
   unsigned pc = 1;
   for (unsigned i = 0; i < pipeline->stage_count; i++) {
      struct ivk_rt_stage *s = legacy + i;
      if (s->canonical != i) continue;
      s->pc = pc++; s->resume_base = pc; pc += s->resume_count;
   }
   for (unsigned i = 0; i < pipeline->group_count; i++) {
      struct ivk_ray_tracing_group *group = pipeline->groups + i;
      group->handle.recursive = group->recursive_index == VK_SHADER_UNUSED_KHR ? 0 :
         legacy[group->recursive_index].pc;
   }
   if (result == VK_SUCCESS) {
      pipeline->ss_enabled = true;
      pipeline->ss_words = words;
      nir_shader *reduce_list = nir_shader_clone(NULL, reduce);
      /* Private base marks the linear record index in the list variant. */
      nir_foreach_block(block, nir_shader_get_entrypoint(reduce_list)) nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic && nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_reloc_const_intel && nir_intrinsic_param_idx(nir_instr_as_intrinsic(instr)) == 3)
            nir_intrinsic_set_base(nir_instr_as_intrinsic(instr), 1);
      }
      result = ivk_rt_compile_reduce(device, pipeline, alloc, reduce, false);
      if (result == VK_SUCCESS) result = ivk_rt_compile_reduce(device, pipeline, alloc, reduce_list, true);
      else ralloc_free(reduce_list);
      /* Stage 2: re-render only the tainted list with untouched legacy NIR. */
      if (result == VK_SUCCESS)
         result = ivk_rt_compile_ss_fix(device, pipeline, alloc);
   } else {
      ralloc_free(reduce);
   }
   return result;
}

/* Compilation assigns PCs and SBT handles. Keep the worker's metadata
 * private because shader-group queries may read the published pipeline. */
static void
ivk_rt_compile_wave2(void *data, void *global_data, int thread_index)
{
   struct ivk_rt_pipeline *pipeline = data;
   struct ivk_device *device = pipeline->device;
   struct ivk_rt_pipeline variant = {
      .vk = pipeline->vk, .layout = pipeline->layout,
      .stage_count = pipeline->stage_count, .group_count = pipeline->group_count,
      .recursion_depth = pipeline->recursion_depth, .simd_count = pipeline->simd_count,
   };
   variant.stages = vk_zalloc(&pipeline->allocator, MAX2(variant.stage_count, 1) * sizeof(*variant.stages), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   variant.groups = vk_zalloc(&pipeline->allocator, MAX2(variant.group_count, 1) * sizeof(*variant.groups), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (variant.stages && variant.groups) {
      memcpy(variant.stages, pipeline->stages, variant.stage_count * sizeof(*variant.stages));
      memcpy(variant.groups, pipeline->groups, variant.group_count * sizeof(*variant.groups));
      struct ivk_shader *candidate = NULL;
      if (ivk_rt_compile_variant(device, &variant, &pipeline->allocator, IVK_RT_VARIANT_LEGACY, true, &candidate) == VK_SUCCESS)
         atomic_store_explicit(&pipeline->wave2_shader, candidate, memory_order_release);
      else if (candidate)
         vk_shader_destroy(&device->vk, &candidate->vk, &pipeline->allocator);
   }
   vk_free(&pipeline->allocator, variant.stages);
   vk_free(&pipeline->allocator, variant.groups);
}

ir_address
ivk_rt_ss_repair_count(const struct ivk_rt_ss_cache *entry)
{
   return (uintptr_t)entry->control + (uint64_t)entry->capacity * 8;
}

void
ivk_rt_ss_release(struct ivk_rt_pipeline *pipeline)
{
   struct ivk_device *device = container_of(pipeline->vk.base.device, struct ivk_device, vk);
   simple_mtx_lock(&pipeline->ss_mutex);
   struct ivk_rt_ss_cache **link = &pipeline->ss_caches;
   while (*link) {
      struct ivk_rt_ss_cache *entry = *link;
      *link = entry->next;
      struct ir_hip *hip = device->queues[entry->family].hip;
      ir_hip_free(hip, entry->partial);
      ir_hip_free(hip, entry->control);
      free(entry);
   }
   simple_mtx_unlock(&pipeline->ss_mutex);
   simple_mtx_destroy(&pipeline->ss_mutex);
}

struct ivk_rt_ss_cache *
ivk_rt_ss_cache_get(struct ivk_cmd_buffer *cmd, struct ivk_rt_pipeline *pipeline,
                    uint32_t capacity, uint32_t S)
{
   struct ivk_device *device = container_of(cmd->vk.base.device, struct ivk_device, vk);
   uint32_t family = cmd->vk.pool->queue_family_index;
   struct ir_hip *hip = device->queues[family].hip;
   simple_mtx_lock(&pipeline->ss_mutex);
   uint64_t record_bytes = (uint64_t)S * capacity * 4;
   if (pipeline->ss_words > SIZE_MAX / record_bytes) {
      simple_mtx_unlock(&pipeline->ss_mutex);
      return NULL;
   }
   struct ivk_rt_ss_cache *entry = pipeline->ss_caches;
   while (entry && (entry->family != family ||
                    entry->capacity < capacity || entry->S < S ||
                    !entry->partial || !entry->control))
      entry = entry->next;
   if (!entry) {
      entry = calloc(1, sizeof(*entry));
      if (entry) {
         entry->capacity = capacity;
         entry->S = S;
         entry->family = family;
         entry->partial = ir_hip_alloc(hip, (uint64_t)pipeline->ss_words * S * capacity * 4);
         /* Two pixel lists and independent {count,1,1} dispatch triples.
          * Every read follows an in-stream reset or a producing kernel; no
          * GPU wait or allocation initialization belongs in the recorder. */
         uint64_t control_size = (uint64_t)capacity * 8 + 24;
         entry->control = ir_hip_alloc(hip, control_size);
         /* ir_hip_free waits for completion too. Retain even incomplete
          * allocations until pipeline destruction instead of freeing while
          * recording when the second allocation fails. */
         entry->next = pipeline->ss_caches;
         pipeline->ss_caches = entry;
         if (!entry->partial || !entry->control)
            entry = NULL;
      }
   }
   simple_mtx_unlock(&pipeline->ss_mutex);
   return entry;
}

static void
ivk_rt_destroy(struct vk_device *device, struct vk_pipeline *base, const VkAllocationCallbacks *alloc)
{
   struct ivk_rt_pipeline *pipeline = container_of(base, struct ivk_rt_pipeline, vk);
   if (pipeline->variant_queue)
      util_queue_drop_job(pipeline->variant_queue, &pipeline->variant_fence);
   util_queue_fence_destroy(&pipeline->variant_fence);
   ivk_rt_ss_release(pipeline);
   if (pipeline->shader)
      vk_shader_destroy(device, &pipeline->shader->vk, alloc);
   if (pipeline->ss_shader)
      vk_shader_destroy(device, &pipeline->ss_shader->vk, alloc);
   if (pipeline->ss_fix_shader)
      vk_shader_destroy(device, &pipeline->ss_fix_shader->vk, alloc);
   if (pipeline->ss_reduce_shader)
      vk_shader_destroy(device, &pipeline->ss_reduce_shader->vk, alloc);
   if (pipeline->ss_repair_shader)
      vk_shader_destroy(device, &pipeline->ss_repair_shader->vk, alloc);
   if (pipeline->ss_reduce_list_shader)
      vk_shader_destroy(device, &pipeline->ss_reduce_list_shader->vk, alloc);
   if (pipeline->ss_wave2_shader)
      vk_shader_destroy(device, &pipeline->ss_wave2_shader->vk, alloc);
   if (pipeline->spread_shader)
      vk_shader_destroy(device, &pipeline->spread_shader->vk, alloc);
   struct ivk_shader *wave2 = atomic_load_explicit(&pipeline->wave2_shader, memory_order_acquire);
   if (wave2)
      vk_shader_destroy(device, &wave2->vk, &pipeline->allocator);
   for (uint32_t i = 0; pipeline->stages && i < pipeline->stage_count; i++)
      if (pipeline->stages[i].canonical == i)
         ralloc_free(pipeline->stages[i].nir);
   vk_free(&pipeline->allocator, pipeline->stages);
   vk_free(&pipeline->allocator, pipeline->groups);
   if (pipeline->layout)
      vk_pipeline_layout_unref(device, pipeline->layout);
   vk_pipeline_free(device, alloc, base);
}

static void
ivk_rt_bind(struct vk_command_buffer *base, struct vk_pipeline *pipeline)
{
   struct ivk_cmd_buffer *cmd = container_of(base, struct ivk_cmd_buffer, vk);
   cmd->rt_pipeline = container_of(pipeline, struct ivk_rt_pipeline, vk);
}

static const struct vk_pipeline_ops ivk_rt_ops = {.destroy = ivk_rt_destroy, .cmd_bind = ivk_rt_bind};

static VkResult
ivk_rt_stage_clone(struct ivk_rt_stage *dst, const struct ivk_rt_stage *src)
{
   dst->nir = nir_shader_clone(NULL, src->nir);
   dst->ss_front = src->ss_front ? nir_shader_clone(dst->nir, src->ss_front) : NULL;
   dst->stack_size = src->stack_size;
   dst->ahit_memo_eligible = src->ahit_memo_eligible;
   dst->ahit_buffer_safe = src->ahit_buffer_safe;
   dst->resume_count = src->resume_count;
   if (!dst->nir)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   dst->resumes = ralloc_array(dst->nir, nir_shader *, src->resume_count);
   if (src->resume_count && !dst->resumes)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   for (uint32_t k = 0; k < src->resume_count; k++) {
      dst->resumes[k] = nir_shader_clone(dst->nir, src->resumes[k]);
      if (!dst->resumes[k])
         return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_CreateRayTracingPipelinesKHR(VkDevice handle, VkDeferredOperationKHR deferred, VkPipelineCache cache,
   uint32_t count, const VkRayTracingPipelineCreateInfoKHR *infos, const VkAllocationCallbacks *alloc,
   VkPipeline *pipelines)
{
   VK_FROM_HANDLE(ivk_device, device, handle);
   memset(pipelines, 0, count * sizeof(*pipelines));
   VkResult result = VK_SUCCESS;
   for (uint32_t n = 0; n < count; n++) {
      const VkRayTracingPipelineCreateInfoKHR *info = infos + n;
      struct ivk_rt_pipeline *pipeline = vk_pipeline_zalloc(&device->vk, &ivk_rt_ops,
         VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, vk_rt_pipeline_create_flags(info), alloc, sizeof(*pipeline));
      if (!pipeline) { result = VK_ERROR_OUT_OF_HOST_MEMORY; break; }
      atomic_init(&pipeline->wave2_shader, NULL);
      simple_mtx_init(&pipeline->ss_mutex, mtx_plain);
      util_queue_fence_init(&pipeline->variant_fence);
      pipeline->device = device;
      pipeline->allocator = alloc ? *alloc : device->vk.alloc;
      struct ivk_physical_device *physical = container_of(device->vk.physical, struct ivk_physical_device, vk);
      pipeline->simd_count = physical->info.simd_count;

      pipeline->stage_count = info->stageCount;
      pipeline->group_count = info->groupCount;
      pipeline->recursion_depth = info->maxPipelineRayRecursionDepth;
      if (info->pLibraryInfo) {
         for (uint32_t i = 0; i < info->pLibraryInfo->libraryCount; i++) {
            struct ivk_rt_pipeline *library = container_of(vk_pipeline_from_handle(info->pLibraryInfo->pLibraries[i]), struct ivk_rt_pipeline, vk);
            pipeline->stage_count += library->stage_count;
            pipeline->group_count += library->group_count;
         }
      }
      pipeline->layout = vk_pipeline_layout_from_handle(info->layout);
      vk_pipeline_layout_ref(pipeline->layout);
      pipeline->stages = vk_zalloc(&pipeline->allocator, MAX2(pipeline->stage_count, 1) * sizeof(*pipeline->stages), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      pipeline->groups = vk_zalloc(&pipeline->allocator, MAX2(pipeline->group_count, 1) * sizeof(*pipeline->groups), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      VkResult error = pipeline->stages && pipeline->groups ? VK_SUCCESS : VK_ERROR_OUT_OF_HOST_MEMORY;
      for (uint32_t i = 0; error == VK_SUCCESS && i < info->stageCount; i++) {
         struct ivk_rt_stage *stage = pipeline->stages + i;
         stage->canonical = i;
         vk_pipeline_hash_shader_stage(pipeline->vk.flags, info->pStages + i, NULL, stage->hash);
         for (uint32_t j = 0; j < i; j++) {
            if (!memcmp(stage->hash, pipeline->stages[j].hash, sizeof(stage->hash))) {
               stage->canonical = j;
               break;
            }
         }
         if (stage->canonical == i)
            error = ivk_rt_compile_stage(device, pipeline, info->pStages + i, stage);
      }
      /* In-place traces need every miss shader they could call to be known
       * now and free of shader calls itself. */
      pipeline->inline_traces = error == VK_SUCCESS && !info->pLibraryInfo &&
         !(pipeline->vk.flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) && !ir_debug(IR_DEBUG_NO_RT_INLINE);
      for (uint32_t i = 0; pipeline->inline_traces && i < info->stageCount; i++) {
         nir_shader *nir = pipeline->stages[i].canonical == i ? pipeline->stages[i].nir : NULL;
         if (!nir || nir->info.stage != MESA_SHADER_MISS)
            continue;
         nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   (nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_trace_ray ||
                    nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_execute_callable))
                  pipeline->inline_traces = false;
            }
         }
      }
      for (uint32_t i = 0; error == VK_SUCCESS && i < info->stageCount; i++) {
         struct ivk_rt_stage *stage = pipeline->stages + i;
         if (stage->canonical != i) {
            unsigned char hash[BLAKE3_OUT_LEN];
            memcpy(hash, stage->hash, sizeof(hash));
            *stage = pipeline->stages[stage->canonical];
            memcpy(stage->hash, hash, sizeof(hash));
         } else {
            error = ivk_rt_lower_stage(stage, pipeline->inline_traces);
         }
         /* Distinct SPIR-V modules can optimize to identical non-suspending
          * stages. Their SBT records still retain independent record data. */
         if (error == VK_SUCCESS && stage->canonical == i && !stage->resume_count) {
            for (uint32_t j = 0; j < i; j++) {
               if (pipeline->stages[j].resume_count ||
                   memcmp(stage->lowered_hash, pipeline->stages[j].lowered_hash, sizeof(stage->lowered_hash)))
                  continue;
               ralloc_free(stage->nir);
               unsigned char hash[BLAKE3_OUT_LEN];
               memcpy(hash, stage->hash, sizeof(hash));
               *stage = pipeline->stages[j];
               memcpy(stage->hash, hash, sizeof(hash));
               break;
            }
         }
      }
      for (uint32_t i = 0; error == VK_SUCCESS && i < info->groupCount; i++) {
         const VkRayTracingShaderGroupCreateInfoKHR *group = info->pGroups + i;
         pipeline->groups[i] = (struct ivk_ray_tracing_group){
            .handle.index = i + 1,
            .recursive_index = group->type == VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR ? group->generalShader : group->closestHitShader,
            .ahit_index = group->anyHitShader, .isec_index = group->intersectionShader,
         };
      }
      uint32_t stage_base = info->stageCount, group_base = info->groupCount;
      if (info->pLibraryInfo) {
         for (uint32_t i = 0; error == VK_SUCCESS && i < info->pLibraryInfo->libraryCount; i++) {
            struct ivk_rt_pipeline *library = container_of(vk_pipeline_from_handle(info->pLibraryInfo->pLibraries[i]), struct ivk_rt_pipeline, vk);
            for (uint32_t j = 0; error == VK_SUCCESS && j < library->stage_count; j++) {
               const struct ivk_rt_stage *src = library->stages + j;
               struct ivk_rt_stage *dst = pipeline->stages + stage_base + j;
               dst->canonical = stage_base + j;
               memcpy(dst->hash, src->hash, sizeof(dst->hash));
               memcpy(dst->lowered_hash, src->lowered_hash, sizeof(dst->lowered_hash));
               for (uint32_t k = 0; k < stage_base + j; k++) {
                  if (!memcmp(dst->hash, pipeline->stages[k].hash, sizeof(dst->hash))) {
                     *dst = pipeline->stages[k];
                     break;
                  }
               }
               if (dst->canonical != stage_base + j)
                  continue;
               error = ivk_rt_stage_clone(dst, src);
            }
            for (uint32_t j = 0; j < library->group_count; j++) {
               struct ivk_ray_tracing_group *dst = pipeline->groups + group_base + j;
               *dst = library->groups[j];
               dst->handle.index = group_base + j + 1;
               if (dst->recursive_index != VK_SHADER_UNUSED_KHR) dst->recursive_index += stage_base;
               if (dst->ahit_index != VK_SHADER_UNUSED_KHR) dst->ahit_index += stage_base;
               if (dst->isec_index != VK_SHADER_UNUSED_KHR) dst->isec_index += stage_base;
            }
            stage_base += library->stage_count;
            group_base += library->group_count;
         }
      }
      if (error == VK_SUCCESS) {
         for (uint32_t i = 0; i < pipeline->group_count; i++) {
            struct ivk_ray_tracing_group *group = pipeline->groups + i;
            group->handle.ahit = group->ahit_index == VK_SHADER_UNUSED_KHR ? 0 :
               pipeline->stages[group->ahit_index].canonical + 1;
            group->handle.recursive = group->recursive_index == VK_SHADER_UNUSED_KHR ? 0 :
               pipeline->stages[group->recursive_index].canonical + 1;
         }
      }
      if (error == VK_SUCCESS) {
         bool eligible = false, safe = true;
         for (uint32_t i = 0; i < pipeline->stage_count; i++) {
            eligible |= pipeline->stages[i].ahit_memo_eligible;
            safe &= pipeline->stages[i].ahit_buffer_safe;
         }
         pipeline->ahit_memo = eligible && safe && !ir_debug(IR_DEBUG_NO_AHIT_MEMO);
         /* Do not fetch an immutable callback's dependent memory chain when
          * its decision does not need it. Sinking preserves control dependence
          * (no speculative reads) and uses the same purity/stability proof. */
         for (uint32_t i = 0; pipeline->ahit_memo && i < pipeline->stage_count; i++) {
            struct ivk_rt_stage *stage = pipeline->stages + i;
            if (stage->canonical != i || !stage->ahit_memo_eligible)
               continue;
            ivk_rt_sink_ahit_chain(stage->nir);
         }
         if (ir_debug(IR_DEBUG_RT)) {
            fprintf(stderr, "IVK_AHIT_MEMO enabled=%d buffers_safe=%d\n", pipeline->ahit_memo, safe);
            for (uint32_t i = 0; i < pipeline->stage_count; i++)
               fprintf(stderr, "IVK_AHIT_MEMO stage=%u eligible=%d buffers_safe=%d\n", i,
                       pipeline->stages[i].ahit_memo_eligible, pipeline->stages[i].ahit_buffer_safe);
         }
      }
      if (error == VK_SUCCESS && !(pipeline->vk.flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR))
         error = ivk_rt_compile(device, pipeline, alloc);
      if (error == VK_SUCCESS) {
         struct util_queue *queue = ir_exec_device_background_queue(device->exec);
         /* A register-capped megakernel already runs at two or more waves. */
         if (pipeline->shader && pipeline->simd_count && pipeline->lean_waves < 2 &&
             util_queue_is_initialized(queue)) {
            pipeline->variant_queue = queue;
            util_queue_add_job(queue, pipeline, &pipeline->variant_fence,
                               ivk_rt_compile_wave2, NULL, sizeof(*pipeline));
         }
         pipelines[n] = vk_pipeline_to_handle(&pipeline->vk);
      } else {
         ivk_rt_destroy(&device->vk, &pipeline->vk, alloc);
         result = error;
         if (vk_rt_pipeline_create_flags(info) & VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR)
            break;
      }
   }
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_GetRayTracingShaderGroupHandlesKHR(VkDevice device, VkPipeline handle, uint32_t first, uint32_t count,
                                       size_t size, void *data)
{
   struct ivk_rt_pipeline *pipeline = container_of(vk_pipeline_from_handle(handle), struct ivk_rt_pipeline, vk);
   if (size < (uint64_t)count * IVK_RAY_TRACING_GROUP_HANDLE_SIZE)
      return VK_INCOMPLETE;
   memset(data, 0, count * IVK_RAY_TRACING_GROUP_HANDLE_SIZE);
   for (uint32_t i = 0; i < count; i++)
      memcpy((uint8_t *)data + i * IVK_RAY_TRACING_GROUP_HANDLE_SIZE, &pipeline->groups[first + i].handle, sizeof(struct ivk_ray_tracing_group_handle));
   return VK_SUCCESS;
}

VKAPI_ATTR VkDeviceSize VKAPI_CALL
ivk_GetRayTracingShaderGroupStackSizeKHR(VkDevice device, VkPipeline handle, uint32_t group, VkShaderGroupShaderKHR kind)
{
   struct ivk_rt_pipeline *pipeline = container_of(vk_pipeline_from_handle(handle), struct ivk_rt_pipeline, vk);
   struct ivk_ray_tracing_group *g = pipeline->groups + group;
   uint32_t index = kind == VK_SHADER_GROUP_SHADER_ANY_HIT_KHR ? g->ahit_index : kind == VK_SHADER_GROUP_SHADER_INTERSECTION_KHR ? g->isec_index : g->recursive_index;
   return index == VK_SHADER_UNUSED_KHR ? 0 : pipeline->stages[index].stack_size;
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdSetRayTracingPipelineStackSizeKHR(VkCommandBuffer buffer, uint32_t size)
{
   /* The compiled private stack already covers the pipeline's declared depth. */
}


VKAPI_ATTR void VKAPI_CALL
ivk_CmdTraceRaysKHR(VkCommandBuffer buffer, const VkStridedDeviceAddressRegionKHR *raygen,
   const VkStridedDeviceAddressRegionKHR *miss, const VkStridedDeviceAddressRegionKHR *hit,
   const VkStridedDeviceAddressRegionKHR *callable, uint32_t width, uint32_t height, uint32_t depth)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, buffer);
   VkTraceRaysIndirectCommand2KHR trace = {
      .raygenShaderRecordAddress = raygen->deviceAddress, .raygenShaderRecordSize = raygen->size,
      .missShaderBindingTableAddress = miss->deviceAddress, .missShaderBindingTableSize = miss->size, .missShaderBindingTableStride = miss->stride,
      .hitShaderBindingTableAddress = hit->deviceAddress, .hitShaderBindingTableSize = hit->size, .hitShaderBindingTableStride = hit->stride,
      .callableShaderBindingTableAddress = callable->deviceAddress, .callableShaderBindingTableSize = callable->size, .callableShaderBindingTableStride = callable->stride,
      .width = width, .height = height, .depth = depth,
   };
   ivk_record_rt_dispatch(cmd, cmd->rt_pipeline, &trace, 0);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdTraceRaysIndirectKHR(VkCommandBuffer buffer, const VkStridedDeviceAddressRegionKHR *raygen,
   const VkStridedDeviceAddressRegionKHR *miss, const VkStridedDeviceAddressRegionKHR *hit,
   const VkStridedDeviceAddressRegionKHR *callable, VkDeviceAddress indirect)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, buffer);
   VkTraceRaysIndirectCommand2KHR trace = {
      .raygenShaderRecordAddress = raygen->deviceAddress, .raygenShaderRecordSize = raygen->size,
      .missShaderBindingTableAddress = miss->deviceAddress, .missShaderBindingTableSize = miss->size, .missShaderBindingTableStride = miss->stride,
      .hitShaderBindingTableAddress = hit->deviceAddress, .hitShaderBindingTableSize = hit->size, .hitShaderBindingTableStride = hit->stride,
      .callableShaderBindingTableAddress = callable->deviceAddress, .callableShaderBindingTableSize = callable->size, .callableShaderBindingTableStride = callable->stride,
   };
   ivk_record_rt_dispatch(cmd, cmd->rt_pipeline, &trace, indirect);
}
