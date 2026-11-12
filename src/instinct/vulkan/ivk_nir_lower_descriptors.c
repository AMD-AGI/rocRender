/* SPDX-License-Identifier: MIT */
#include "ivk_descriptor_set.h"
#include "ir_debug.h"
#include "nir.h"
#include "nir_builder.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_ycbcr_conversion.h"

static nir_def *
ivk_load_root(nir_builder *b, unsigned components, unsigned bits, nir_def *offset)
{
   /* Root fields are naturally aligned (set pointers 8, buffers 16). */
   return nir_load_ubo(b, components, bits, nir_imm_int(b, 0), offset,
                       .align_mul = MAX2(4, bits / 8), .range = sizeof(struct ir_descriptor_root));
}

static nir_def *
ivk_descriptor_address(nir_builder *b, nir_deref_instr *deref,
                        const struct vk_shader_compile_info *info, bool sampler)
{
   nir_variable *var = nir_deref_instr_get_variable(deref);
   assert(var->data.descriptor_set < info->set_layout_count);
   const struct ivk_descriptor_set_layout *layout =
      container_of(info->set_layouts[var->data.descriptor_set], struct ivk_descriptor_set_layout, vk);
   assert(var->data.binding < layout->binding_count);
   const struct ivk_descriptor_binding *desc = &layout->bindings[var->data.binding];
   nir_def *element = nir_imm_int(b, 0);
   for (nir_deref_instr *d = deref; d->deref_type != nir_deref_type_var; d = nir_deref_instr_parent(d)) {
      assert(d->deref_type == nir_deref_type_array);
      element = nir_iadd(b, element,
                         nir_imul_imm(b, d->arr.index.ssa, MAX2(glsl_get_aoa_size(d->type), 1)));
   }
   nir_def *base = ivk_load_root(b, 1, 64,
                               nir_imm_int(b, offsetof(struct ir_descriptor_root, sets) + var->data.descriptor_set * 8));
   unsigned offset = desc->offset;
   if (sampler && desc->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
      offset += sizeof(struct ir_texture);
   return nir_iadd(b, base, nir_u2u64(b, nir_iadd_imm(b, nir_imul_imm(b, element, desc->stride), offset)));
}

static bool
ivk_lower_texture(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   bool progress = false;
   int plane_src = nir_tex_instr_src_index(tex, nir_tex_src_plane);
   unsigned plane = plane_src >= 0 ? nir_src_as_uint(tex->src[plane_src].src) : 0;
   if (plane_src >= 0)
      nir_tex_instr_remove_src(tex, plane_src);
   b->cursor = nir_before_instr(instr);
   for (unsigned i = tex->num_srcs; i-- > 0;) {
      nir_tex_src *src = &tex->src[i];
      bool sampler = src->src_type == nir_tex_src_sampler_deref;
      if (!sampler && src->src_type != nir_tex_src_texture_deref)
         continue;
      if (sampler && !nir_tex_instr_need_sampler(tex)) {
         nir_tex_instr_remove_src(tex, i);
      } else {
         nir_def *address = ivk_descriptor_address(b, nir_src_as_deref(src->src), data, sampler);
         if (plane)
            address = nir_iadd_imm(b, address,
                                   plane * ivk_descriptor_stride(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER));
         nir_src_rewrite(&src->src, address);
         src->src_type = sampler ? nir_tex_src_sampler_handle : nir_tex_src_texture_handle;
      }
      progress = true;
   }
   return progress;
}

static bool
ivk_lower_descriptor(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   const struct vk_shader_compile_info *info = data;
   if (in->intrinsic == nir_intrinsic_load_push_constant) {
      b->cursor = nir_before_instr(&in->instr);
      nir_def *offset = nir_iadd_imm(b, in->src[0].ssa,
                                    offsetof(struct ir_descriptor_root, push) + nir_intrinsic_base(in));
      nir_def *value = ivk_load_root(b, in->def.num_components, in->def.bit_size, offset);
      nir_def_rewrite_uses(&in->def, value);
      nir_instr_remove(&in->instr);
      return true;
   }
   if (in->intrinsic == nir_intrinsic_image_deref_load ||
       in->intrinsic == nir_intrinsic_image_deref_store ||
       in->intrinsic == nir_intrinsic_image_deref_atomic ||
       in->intrinsic == nir_intrinsic_image_deref_atomic_swap ||
       in->intrinsic == nir_intrinsic_image_deref_size ||
       in->intrinsic == nir_intrinsic_image_deref_samples) {
      nir_deref_instr *deref = nir_src_as_deref(in->src[0]);
      nir_variable *var = nir_deref_instr_get_variable(deref);
      nir_intrinsic_set_format(in, var->data.image.format);
      b->cursor = nir_before_instr(&in->instr);
      nir_def *address = ivk_descriptor_address(b, deref, info, false);
      switch (in->intrinsic) {
      case nir_intrinsic_image_deref_load: in->intrinsic = nir_intrinsic_bindless_image_load; break;
      case nir_intrinsic_image_deref_store: in->intrinsic = nir_intrinsic_bindless_image_store; break;
      case nir_intrinsic_image_deref_atomic: in->intrinsic = nir_intrinsic_bindless_image_atomic; break;
      case nir_intrinsic_image_deref_atomic_swap: in->intrinsic = nir_intrinsic_bindless_image_atomic_swap; break;
      case nir_intrinsic_image_deref_size: in->intrinsic = nir_intrinsic_bindless_image_size; break;
      case nir_intrinsic_image_deref_samples: in->intrinsic = nir_intrinsic_bindless_image_samples; break;
      default: UNREACHABLE("image intrinsic");
      }
      nir_src_rewrite(&in->src[0], address);
      return true;
   }
   if (in->intrinsic != nir_intrinsic_load_vulkan_descriptor)
      return false;
   nir_intrinsic_instr *index = nir_src_as_intrinsic(in->src[0]);
   b->cursor = nir_before_instr(&in->instr);
   nir_def *element = nir_imm_int(b, 0);
   while (index && index->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
      element = nir_iadd(b, element, index->src[1].ssa);
      index = nir_src_as_intrinsic(index->src[0]);
   }
   if (!index || index->intrinsic != nir_intrinsic_vulkan_resource_index)
      return false;
   uint32_t set = nir_intrinsic_desc_set(index);
   uint32_t binding = nir_intrinsic_binding(index);
   assert(set < info->set_layout_count && info->set_layouts[set]);
   const struct ivk_descriptor_set_layout *layout =
      container_of(info->set_layouts[set], struct ivk_descriptor_set_layout, vk);
   assert(binding < layout->binding_count);
   const struct ivk_descriptor_binding *desc = &layout->bindings[binding];
   element = nir_iadd(b, element, index->src[0].ssa);
   nir_def *value;
   if (desc->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
       desc->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {
      uint32_t dynamic = desc->dynamic_index;
      for (unsigned i = 0; i < set; i++)
         if (info->set_layouts[i])
            dynamic += info->set_layouts[i]->dynamic_descriptor_count;
      nir_def *offset = nir_iadd_imm(b, nir_imul_imm(b, element, sizeof(struct ir_shader_buffer)),
                                    offsetof(struct ir_descriptor_root, dynamic_buffers) +
                                    dynamic * sizeof(struct ir_shader_buffer));
      value = ivk_load_root(b, 4, 32, offset);
   } else {
      nir_def *base = ivk_load_root(b, 1, 64,
                                    nir_imm_int(b, offsetof(struct ir_descriptor_root, sets) + set * 8));
      base = nir_iadd_imm(b, base, desc->offset);
      if (desc->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         value = nir_vec4(b, nir_unpack_64_2x32_split_x(b, base),
                           nir_unpack_64_2x32_split_y(b, base),
                           nir_imm_int(b, desc->count), nir_imm_int(b, 0));
      } else {
         nir_def *address = nir_iadd(b, base, nir_u2u64(b, nir_imul_imm(b, element, desc->stride)));
         /* Mutable layout bindings use the shader's concrete descriptor type. */
         if (nir_intrinsic_desc_type(in) == nir_descriptor_type_acceleration_structure)
            value = nir_load_global_constant(b, 1, 64, address, .align_mul = 8);
         else
            value = nir_load_global_constant(b, 4, 32, address, .align_mul = 16);
      }
   }
   nir_def_rewrite_uses(&in->def, value);
   nir_instr_remove(&in->instr);
   return true;
}

/* The address a bounded base was unpacked from: a vector descriptor this
 * invocation has already read with load_global_constant (descriptor set
 * memory), so at least 8 bytes there are readable. NULL if not that shape. */
static nir_def *
ivk_bounded_descriptor_address(nir_def *base)
{
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(base, 0));
   if (!nir_scalar_is_alu(s))
      return NULL;
   nir_op op = nir_scalar_alu_op(s);
   if (op != nir_op_pack_64_2x32_split && op != nir_op_pack_64_2x32)
      return NULL;
   /* pack_64_2x32 consumes a vec2; the scalar chase helper only accepts
    * component-wise or scalar operands. Both pack forms take the low word
    * from component zero of their first source. */
   nir_alu_instr *pack = nir_scalar_as_alu(s);
   nir_scalar lo = nir_scalar_resolved(pack->src[0].src.ssa,
                                      pack->src[0].swizzle[0]);
   if (!nir_scalar_is_intrinsic(lo))
      return NULL;
   nir_intrinsic_instr *load = nir_def_as_intrinsic(lo.def);
   if (load->intrinsic != nir_intrinsic_load_global_constant || load->def.num_components < 2 ||
       load->def.bit_size != 32)
      return NULL;
   return load->src[0].ssa;
}

/* Bounded-global UBO loads always use a dedicated intrinsic in Mesa. Convert
 * to scalar checked loads before core emission; out-of-bounds components read
 * zero and no invalid pointer is dereferenced.
 *
 * With a known-readable fallback address (the descriptor itself), each
 * component loads unconditionally from (valid ? element : fallback) and then
 * selects zero: no control flow, so a shader's uniform loads issue together
 * instead of one dependent branch and memory round trip per component.
 */
static bool
ivk_lower_bounded_load(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   if (in->intrinsic != nir_intrinsic_load_global_constant_bounded)
      return false;
   b->cursor = nir_before_instr(&in->instr);
   nir_def *components[NIR_MAX_VEC_COMPONENTS];
   /* Ray-tracing stages keep the branchy form: the path tracer amplifies the
    * different FP contraction of the branch-free code into visible noise. */
   nir_def *fallback = ir_rdebug(IR_RDEBUG_BRANCHY_UBO) || in->def.bit_size > 64 ||
      (mesa_shader_stage_is_rt(b->shader->info.stage) && ir_debug(IR_DEBUG_RT_BRANCHY_LOADS)) ? NULL :
      ivk_bounded_descriptor_address(in->src[0].ssa);
   if (fallback) {
      for (unsigned i = 0; i < in->def.num_components; i++) {
         unsigned bytes = in->def.bit_size / 8;
         nir_def *offset = nir_iadd_imm(b, in->src[1].ssa, i * bytes);
         nir_def *valid = nir_iand(b, nir_uge(b, in->src[2].ssa, offset),
                                   nir_uge(b, nir_isub(b, in->src[2].ssa, offset), nir_imm_int(b, bytes)));
         valid = nir_iand(b, valid, nir_uge(b, offset, in->src[1].ssa));
         nir_def *address = nir_bcsel(b, valid, nir_iadd(b, in->src[0].ssa, nir_u2u64(b, offset)), fallback);
         /* The element's proven alignment, at most the descriptor's 16. */
         unsigned align_mul = nir_intrinsic_align_mul(in);
         unsigned align = (nir_intrinsic_align_offset(in) + i * bytes) % align_mul;
         align = MIN2(align ? align & -align : align_mul, 16u);
         nir_def *value = nir_load_global_constant(b, 1, in->def.bit_size, address,
                                                   .align_mul = ir_rdebug(IR_RDEBUG_BYTE_ALIGNED_UNIFORM) ? 1 : align,
                                                   .access = nir_intrinsic_access(in));
         components[i] = nir_bcsel(b, valid, value, nir_imm_intN_t(b, 0, in->def.bit_size));
      }
      nir_def_rewrite_uses(&in->def, nir_vec(b, components, in->def.num_components));
      nir_instr_remove(&in->instr);
      return true;
   }
   for (unsigned i = 0; i < in->def.num_components; i++) {
      unsigned bytes = in->def.bit_size / 8;
      nir_def *offset = nir_iadd_imm(b, in->src[1].ssa, i * bytes);
      nir_def *valid = nir_iand(b, nir_uge(b, in->src[2].ssa, offset),
                                nir_uge(b, nir_isub(b, in->src[2].ssa, offset), nir_imm_int(b, bytes)));
      valid = nir_iand(b, valid, nir_uge(b, offset, in->src[1].ssa));
      nir_push_if(b, valid);
      nir_def *address = nir_iadd(b, in->src[0].ssa, nir_u2u64(b, offset));
      nir_def *value = nir_load_global_constant(b, 1, in->def.bit_size, address,
                                                .align_mul = 1,
                                                .access = nir_intrinsic_access(in));
      nir_push_else(b, NULL);
      nir_def *zero = nir_imm_intN_t(b, 0, in->def.bit_size);
      nir_pop_if(b, NULL);
      components[i] = nir_if_phi(b, value, zero);
   }
   nir_def_rewrite_uses(&in->def, nir_vec(b, components, in->def.num_components));
   nir_instr_remove(&in->instr);
   return true;
}

/* A readable fallback for a bounds-checked global address base + offset:
 * the descriptor the base was loaded from. */
static nir_def *
ivk_global_descriptor_fallback(nir_def *addr)
{
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(addr, 0));
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_iadd)
      return NULL;
   for (unsigned i = 0; i < 2; i++) {
      nir_scalar src = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, i));
      nir_def *fallback = ivk_bounded_descriptor_address(src.def);
      if (fallback && src.def->num_components == 1)
         return fallback;
   }
   return NULL;
}

/* Mesa lowers a bounds-checked SSBO load to `if (in bounds) load; phi(load,
 * 0)`: one branch and one dependent memory round trip per component, so a
 * closest-hit shader's vertex/material fetches cannot issue together. Load
 * unconditionally from (in bounds ? address : descriptor) and select zero
 * instead, as the bounded UBO path does. RT stages only. */
static bool
ivk_flatten_bounded_global_loads(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block_safe(block, impl) {
         nir_cf_node *next = nir_cf_node_next(&block->cf_node);
         if (!next || next->type != nir_cf_node_if)
            continue;
         nir_if *nif = nir_cf_node_as_if(next);
         nir_block *then_block = nir_if_first_then_block(nif), *else_block = nir_if_first_else_block(nif);
         if (then_block != nir_if_last_then_block(nif) || else_block != nir_if_last_else_block(nif) ||
             !exec_list_is_empty(&else_block->instr_list) ||
             exec_list_length(&then_block->instr_list) != 1)
            continue;
         nir_instr *instr = nir_block_first_instr(then_block);
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
         if (load->intrinsic != nir_intrinsic_load_global && load->intrinsic != nir_intrinsic_load_global_constant)
            continue;
         nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
         nir_phi_instr *phi = NULL;
         bool simple = true;
         nir_foreach_use(src, &load->def) {
            nir_instr *use = nir_src_use_instr(src);
            if (use->type != nir_instr_type_phi || use->block != after || phi)
               simple = false;
            else
               phi = nir_instr_as_phi(use);
         }
         if (!simple || !phi || !list_is_singular(&load->def.uses))
            continue;
         nir_phi_src *else_src = nir_phi_get_src_from_block(phi, else_block);
         if (!else_src || !nir_src_is_const(else_src->src))
            continue;
         nir_def *fallback = ivk_global_descriptor_fallback(load->src[0].ssa);
         if (!fallback)
            continue;
         nir_builder b = nir_builder_at(nir_before_cf_node(&nif->cf_node));
         nir_def *cond = nif->condition.ssa;
         nir_def *address = nir_bcsel(&b, cond, load->src[0].ssa, fallback);
         nir_instr_remove(&load->instr);
         nir_builder_instr_insert(&b, &load->instr);
         nir_src_rewrite(&load->src[0], address);
         nir_def *value = nir_bcsel(&b, cond, &load->def, else_src->src.ssa);
         b.cursor = nir_after_phis(after);
         nir_def_replace(&phi->def, value);
         progress = true;
      }
   }
   if (progress) {
      nir_progress(true, nir_shader_get_entrypoint(nir), nir_metadata_none);
      nir_opt_dead_cf(nir);
   }
   return progress;
}

static const struct vk_ycbcr_conversion_state *
ivk_ycbcr_lookup(const void *data, uint32_t set, uint32_t binding, uint32_t element)
{
   const struct vk_shader_compile_info *info = data;
   if (set >= info->set_layout_count || !info->set_layouts[set])
      return NULL;
   const struct ivk_descriptor_set_layout *layout =
      container_of(info->set_layouts[set], struct ivk_descriptor_set_layout, vk);
   if (binding >= layout->binding_count)
      return NULL;
   const struct ivk_descriptor_binding *desc = &layout->bindings[binding];
   if (!desc->ycbcr_offset || element >= desc->count)
      return NULL;
   const struct vk_ycbcr_conversion_state *conversion = (const void *)
      ((const uint8_t *)layout + desc->ycbcr_offset + element * sizeof(*conversion));
   return conversion->format != VK_FORMAT_UNDEFINED ? conversion : NULL;
}

bool
ivk_nir_lower_descriptors(nir_shader *nir, const struct vk_shader_compile_info *info)
{
   nir_vk_lower_ycbcr_tex(nir, ivk_ycbcr_lookup, info);
   nir_lower_explicit_io(nir, nir_var_mem_push_const, nir_address_format_32bit_offset);
   nir_lower_explicit_io(nir, nir_var_mem_global | nir_var_mem_constant, nir_address_format_64bit_global);
   nir_lower_explicit_io(nir, nir_var_mem_ubo | nir_var_mem_ssbo,
                         nir_address_format_64bit_bounded_global);
   bool progress = nir_shader_intrinsics_pass(nir, ivk_lower_descriptor,
                                              nir_metadata_control_flow, (void *)info);
   progress |= nir_shader_instructions_pass(nir, ivk_lower_texture,
                                            nir_metadata_control_flow, (void *)info);
   nir_opt_dce(nir);
   /* Root is already the core ABI's default UBO; do not shift it when the
    * shared emitter lowers GL-style ordinary uniforms.
    */
   nir->info.first_ubo_is_default_ubo = true;
   nir_shader_intrinsics_pass(nir, ivk_lower_bounded_load, nir_metadata_none, NULL);
   if (mesa_shader_stage_is_rt(nir->info.stage) && !ir_debug(IR_DEBUG_RT_BRANCHY_LOADS))
      ivk_flatten_bounded_global_loads(nir);
   return progress;
}
