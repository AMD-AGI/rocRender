/* SPDX-License-Identifier: MIT */
#include "ivk_descriptor_set.h"
#include "nir.h"
#include "nir_builder.h"

static nir_def *
ivk_load_root(nir_builder *b, unsigned components, unsigned bits, nir_def *offset)
{
   return nir_load_ubo(b, components, bits, nir_imm_int(b, 0), offset,
                       .align_mul = 4, .range = sizeof(struct ir_descriptor_root));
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
         value = nir_load_global_constant(b, 4, 32, address, .align_mul = 16);
      }
   }
   nir_def_rewrite_uses(&in->def, value);
   nir_instr_remove(&in->instr);
   return true;
}

/* Bounded-global UBO loads always use a dedicated intrinsic in Mesa. Convert
 * to scalar checked loads before core emission; out-of-bounds components read
 * zero and no invalid pointer is dereferenced.
 */
static bool
ivk_lower_bounded_load(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   if (in->intrinsic != nir_intrinsic_load_global_constant_bounded)
      return false;
   b->cursor = nir_before_instr(&in->instr);
   nir_def *components[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < in->def.num_components; i++) {
      unsigned bytes = in->def.bit_size / 8;
      nir_def *offset = nir_iadd_imm(b, in->src[1].ssa, i * bytes);
      nir_def *valid = nir_iand(b, nir_uge(b, in->src[2].ssa, offset),
                                nir_uge(b, nir_isub(b, in->src[2].ssa, offset), nir_imm_int(b, bytes)));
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

bool
ivk_nir_lower_descriptors(nir_shader *nir, const struct vk_shader_compile_info *info)
{
   nir_lower_explicit_io(nir, nir_var_mem_push_const, nir_address_format_32bit_offset);
   nir_lower_explicit_io(nir, nir_var_mem_global, nir_address_format_64bit_global);
   nir_lower_explicit_io(nir, nir_var_mem_ubo | nir_var_mem_ssbo,
                         nir_address_format_64bit_bounded_global);
   bool progress = nir_shader_intrinsics_pass(nir, ivk_lower_descriptor,
                                              nir_metadata_control_flow, (void *)info);
   nir_opt_dce(nir);
   /* Root is already the core ABI's default UBO; do not shift it when the
    * shared emitter lowers GL-style ordinary uniforms.
    */
   nir->info.first_ubo_is_default_ubo = true;
   nir_shader_intrinsics_pass(nir, ivk_lower_bounded_load, nir_metadata_none, NULL);
   return progress;
}
