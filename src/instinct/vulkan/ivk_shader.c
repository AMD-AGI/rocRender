/* SPDX-License-Identifier: MIT */
#include "ivk_shader.h"
#include "ivk_nir.h"
#include "ir_target.h"
#include "ir_debug.h"
#include "ivk_cmd_buffer.h"
#include "ivk_descriptor_set.h"
#include "ivk_rt_pipeline.h"
#include "nir.h"
#include "nir_serialize.h"
#include "nir_builder.h"
#include "nir_xfb_info.h"
#include "vk_graphics_state.h"
#include "util/blob.h"
#include "util/u_math.h"

static const nir_shader_compiler_options ivk_nir_options = {
   .float_mul_add32 = nir_float_muladd_support_has_ffma,
   .float_mul_add64 = nir_float_muladd_support_has_ffma,
   .lower_uniforms_to_ubo = true,
   .support_indirect_outputs = BITFIELD_BIT(MESA_SHADER_TESS_CTRL),
   .io_options = nir_io_use_frag_result_dual_src_blend,
   /* Each enumerated physical device is a singleton device group. */
   .lower_device_index_to_zero = true,
   .lower_fdph = true,
   .lower_iabs = true,
   .lower_isign = true,
   .lower_bitfield_extract = true,
   .lower_bitfield_insert = true,
   .lower_flrp16 = true,
   .lower_flrp32 = true,
   .lower_flrp64 = true,
   .lower_fquantize2f16 = true,
   .lower_fmod = true,
   .lower_ffract = true,
   .lower_scmp = true,
   .has_sdot_4x8 = true,
   .has_udot_4x8 = true,
   .has_sdot_4x8_sat = true,
   .has_udot_4x8_sat = true,
   .lower_iadd_sat = true,
   .lower_uadd_sat = true,
};

static const nir_shader_compiler_options *
ivk_get_nir_options(struct vk_physical_device *device, mesa_shader_stage stage,
                     const struct vk_pipeline_robustness_state *rs)
{
   return &ivk_nir_options;
}

static struct spirv_to_nir_options
ivk_get_spirv_options(struct vk_physical_device *device, mesa_shader_stage stage,
                      const struct vk_pipeline_robustness_state *rs)
{
   return (struct spirv_to_nir_options){
      .environment = NIR_SPIRV_VULKAN,
      .ssbo_addr_format = nir_address_format_64bit_bounded_global,
      .ubo_addr_format = nir_address_format_64bit_bounded_global,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .shared_addr_format = nir_address_format_32bit_offset,
      .min_ssbo_alignment = 16,
      .min_ubo_alignment = 16,
   };
}

static void
ivk_shader_destroy(struct vk_device *device, struct vk_shader *vk_shader,
                    const VkAllocationCallbacks *alloc)
{
   struct ivk_shader *shader = container_of(vk_shader, struct ivk_shader, vk);
   ir_shader_release(shader->core);
   vk_shader_free(device, alloc, vk_shader);
}

static bool
ivk_shader_serialize(struct vk_device *device, const struct vk_shader *vk_shader,
                      struct blob *blob)
{
   const struct ivk_shader *shader = container_of(vk_shader, struct ivk_shader, vk);
   blob_write_uint32(blob, shader->vk.stage);
   blob_write_bytes(blob, shader->block, sizeof(shader->block));
   blob_write_uint32(blob, shader->uses_global);
   /* Lowered NIR regenerates exactly the same source/hipRTC disk-cache key.
    * nir_serialize also retains xfb_info; ivk_compile_core reconstructs the
    * core stream-output declarations from it on cache hits.
    * The runtime validates the enclosing UUID/checksum before deserializing.
    */
   nir_serialize(blob, shader->core->nir, false);
   return !blob->out_of_memory;
}

static const struct vk_shader_ops ivk_shader_ops = {
   .destroy = ivk_shader_destroy,
   .serialize = ivk_shader_serialize,
};

static VkResult
ivk_compile_core(struct ivk_device *device, nir_shader *nir, bool uses_global,
                  const VkAllocationCallbacks *alloc, struct vk_shader **out)
{
   struct ivk_shader *shader = vk_shader_zalloc(&device->vk, &ivk_shader_ops,
                                               nir->info.stage, alloc, sizeof(*shader));
   if (!shader) {
      ralloc_free(nir);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   shader->uses_global = uses_global;
   uint64_t threads = 1;
   for (unsigned i = 0; nir->info.stage == MESA_SHADER_COMPUTE && i < 3; i++) {
      shader->block[i] = nir->info.workgroup_size[i];
      if (!shader->block[i] || shader->block[i] > device->vk.physical->properties.maxComputeWorkGroupSize[i]) {
         ralloc_free(nir);
         vk_shader_free(&device->vk, alloc, &shader->vk);
         return VK_ERROR_FEATURE_NOT_PRESENT;
      }
      threads *= shader->block[i];
   }
   if (threads > device->vk.physical->properties.maxComputeWorkGroupInvocations) {
      ralloc_free(nir);
      vk_shader_free(&device->vk, alloc, &shader->vk);
      return VK_ERROR_FEATURE_NOT_PRESENT;
   }
   /* Gather before core lowering; NIR serialization retains xfb_info. */
   if (!nir->xfb_info && (nir->info.stage == MESA_SHADER_VERTEX ||
       nir->info.stage == MESA_SHADER_TESS_EVAL || nir->info.stage == MESA_SHADER_GEOMETRY))
      nir_shader_gather_xfb_info(nir);
   const struct ir_shader_options core_options = {
      .null_descriptors = device->vk.enabled_features.nullDescriptor,
      .rt_megakernel = nir->info.name &&
         (!strcmp(nir->info.name, IVK_RT_MEGAKERNEL_NAME) ||
          !strcmp(nir->info.name, IVK_RT_MEGAKERNEL_WAVE2_NAME) ||
          !strcmp(nir->info.name, IVK_RT_MEGAKERNEL_LEAN_NAME)),
      .rt_occupancy = nir->info.name && !strcmp(nir->info.name, IVK_RT_MEGAKERNEL_WAVE2_NAME),
      .rt_lean = nir->info.name && !strcmp(nir->info.name, IVK_RT_MEGAKERNEL_LEAN_NAME),
   };
   shader->core = ir_shader_create(device->exec, nir, &core_options);
   if (!shader->core) {
      vk_shader_free(&device->vk, alloc, &shader->vk);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   const nir_xfb_info *xfb = nir->xfb_info;
   if (xfb) {
      if (xfb->output_count > IR_STREAM_OUTPUT_MAX_DECLS) {
         ivk_shader_destroy(&device->vk, &shader->vk, alloc);
         return VK_ERROR_FEATURE_NOT_PRESENT;
      }
      struct ir_stream_output_info *so = &shader->core->stream_output;
      so->num_outputs = xfb->output_count;
      for (unsigned b = 0; b < 4; b++)
         so->stride[b] = xfb->buffers[b].stride / 4;
      for (unsigned i = 0; i < xfb->output_count; i++) {
         const nir_xfb_output_info *o = &xfb->outputs[i];
         if (o->data_is_16bit || o->location >= IR_MAX_SLOTS) {
            ivk_shader_destroy(&device->vk, &shader->vk, alloc);
            return VK_ERROR_FEATURE_NOT_PRESENT;
         }
         /* The core uses semantic locations, not Gallium register indices. */
         shader->core->output_slot[o->location] = o->location;
         so->output[i] = (struct ir_stream_output_decl){
            .slot = o->location, .component = o->component_offset,
            .components = util_bitcount(o->component_mask), .buffer = o->buffer,
            .offset = o->offset / 4, .stream = xfb->buffer_to_stream[o->buffer],
         };
      }
   }
   char *error = NULL;
   if (!ir_shader_compile(shader->core, &error)) {
      VkResult result = vk_errorf(device, VK_ERROR_UNKNOWN, "HIP shader emission: %s",
                                  error ? error : "out of memory");
      free(error);
      ivk_shader_destroy(&device->vk, &shader->vk, alloc);
      return result;
   }
   shader->core->inputs = nir->info.inputs_read;
   for (unsigned i = 0; i < IR_MAX_SLOTS; i++)
      shader->core->input_slot[i] = i;
   if (nir->info.stage == MESA_SHADER_COMPUTE &&
       !ir_shader_prepare_compute(device->exec, shader->core)) {
      ivk_shader_destroy(&device->vk, &shader->vk, alloc);
      if (ir_hip_device_reset(device->hip)) {
         ivk_device_report_lost(device, "ivk_compile_core", "compute shader preparation failed");
         return VK_ERROR_DEVICE_LOST;
      }
      return VK_ERROR_UNKNOWN;
   }
   *out = &shader->vk;
   return VK_SUCCESS;
}

static void
ivk_lower_clip_cull_io(nir_shader *nir)
{
   /* Common Vulkan preprocessing has already merged the scalar arrays into
    * compact CLIP_DIST slots. Resolve their indirect addressing before the
    * vec4 conversion; unrelated shader IO must retain its existing codegen. */
   struct set *vars = _mesa_pointer_set_create(NULL);
   nir_foreach_variable_with_modes(var, nir, nir_var_shader_in | nir_var_shader_out) {
      if (var->data.compact &&
          (var->data.location == VARYING_SLOT_CLIP_DIST0 ||
           var->data.location == VARYING_SLOT_CLIP_DIST1))
         _mesa_set_add(vars, var);
   }
   /* The pass skips compact TCS outputs when indirect outputs are supported.
    * These distances still need scalar index lowering before vec4 packing;
    * override that policy only for this variable set, then restore it. */
   const nir_shader_compiler_options *options = nir->options;
   nir_shader_compiler_options clip_options = *options;
   clip_options.support_indirect_outputs &= ~BITFIELD_BIT(nir->info.stage);
   nir->options = &clip_options;
   nir_lower_indirect_var_derefs_to_if_else_trees(nir, vars);
   nir->options = options;
   _mesa_set_destroy(vars, NULL);
   nir_lower_clip_cull_distance_to_vec4s(nir);
}

static bool
ivk_lower_implicit_texture(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (tex->op != nir_texop_tex)
      return false;
   int index = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (index < 0)
      return false;
   b->cursor = nir_before_instr(&tex->instr);
   nir_def *coord = tex->src[index].src.ssa;
   if (tex->is_array)
      coord = nir_trim_vector(b, coord, coord->num_components - 1);
   nir_tex_instr_add_src(tex, nir_tex_src_ddx, nir_ddx_coarse(b, coord));
   nir_tex_instr_add_src(tex, nir_tex_src_ddy, nir_ddy_coarse(b, coord));
   tex->op = nir_texop_txd;
   return true;
}

/* Wave lanes are 16x4 pixels. Number each physical 2x2 quad consecutively. */
static nir_def *
ivk_fragment_lane(nir_builder *b, nir_def *lane, bool physical)
{
   return nir_ior(b, nir_iand_imm(b, lane, 33),
      nir_ior(b, physical ? nir_ishl_imm(b, nir_iand_imm(b, lane, 2), 3) :
                           nir_ushr_imm(b, nir_iand_imm(b, lane, 16), 3),
                 physical ? nir_ushr_imm(b, nir_iand_imm(b, lane, 28), 1) :
                           nir_ishl_imm(b, nir_iand_imm(b, lane, 14), 1)));
}

static nir_def *
ivk_fragment_ballot(nir_builder *b, nir_def *ballot)
{
   nir_def *mask = nir_pack_64_2x32_split(b, nir_channel(b, ballot, 0),
                                          nir_channel(b, ballot, 1));
   static const unsigned shifts[] = {8, 4, 2};
   static const uint64_t masks[] = {0x0000ff000000ff00ull,
                                   0x00f000f000f000f0ull,
                                   0x0c0c0c0c0c0c0c0cull};
   for (unsigned i = 0; i < 3; i++) {
      nir_def *swap = nir_iand_imm(b, nir_ixor(b, mask, nir_ushr_imm(b, mask, shifts[i])), masks[i]);
      mask = nir_ixor(b, mask, nir_ixor(b, swap, nir_ishl_imm(b, swap, shifts[i])));
   }
   return nir_vec4(b, nir_unpack_64_2x32_split_x(b, mask),
                      nir_unpack_64_2x32_split_y(b, mask), nir_imm_int(b, 0), nir_imm_int(b, 0));
}

static nir_def *
ivk_fragment_first(nir_builder *b)
{
   nir_def *mask = ivk_fragment_ballot(b, nir_ballot(b, 4, 32, nir_imm_true(b)));
   nir_def *low = nir_channel(b, mask, 0);
   return nir_bcsel(b, nir_ine_imm(b, low, 0), nir_find_lsb(b, low),
                      nir_iadd_imm(b, nir_find_lsb(b, nir_channel(b, mask, 1)), 32));
}

static bool
ivk_lower_fragment_subgroups(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   nir_def *value;
   b->cursor = nir_after_instr(&in->instr);
   switch (in->intrinsic) {
   case nir_intrinsic_load_subgroup_invocation:
      value = ivk_fragment_lane(b, &in->def, false);
      break;
   case nir_intrinsic_ballot:
      value = ivk_fragment_ballot(b, &in->def);
      break;
   case nir_intrinsic_shuffle:
   case nir_intrinsic_read_invocation:
      b->cursor = nir_before_instr(&in->instr);
      nir_src_rewrite(&in->src[1], ivk_fragment_lane(b, in->src[1].ssa, true));
      return true;
   case nir_intrinsic_first_invocation:
      value = ivk_fragment_first(b);
      break;
   case nir_intrinsic_elect:
      value = nir_ieq(b, ivk_fragment_lane(b, nir_load_subgroup_invocation(b), false),
                        ivk_fragment_first(b));
      break;
   case nir_intrinsic_read_first_invocation:
      value = nir_shuffle(b, in->src[0].ssa,
                             ivk_fragment_lane(b, ivk_fragment_first(b), true));
      break;
   default: return false;
   }
   nir_def_rewrite_uses_after(&in->def, value);
   return true;
}

static bool
ivk_lower_draw_id(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   unsigned offset;
   switch (in->intrinsic) {
   case nir_intrinsic_load_draw_id: offset = sizeof(struct ir_descriptor_root); break;
   case nir_intrinsic_load_first_vertex: offset = sizeof(struct ir_descriptor_root) + 4; break;
   /* Poly producers have no vertex draw IDs. Keep ViewIndex in the Vulkan
    * root UBO so VS, TCS, TES, GS and FS all observe the same replayed view. */
   case nir_intrinsic_load_view_index: offset = sizeof(struct ir_descriptor_root) + 8; break;
   default: return false;
   }
   b->cursor = nir_before_instr(&in->instr);
   nir_def *value = nir_load_ubo(b, 1, 32, nir_imm_int(b, 0),
                                nir_imm_int(b, offset),
                                .align_mul = 4, .range_base = offset, .range = 4);
   nir_def_rewrite_uses(&in->def, value);
   nir_instr_remove(&in->instr);
   return true;
}

static bool
ivk_lower_fragment_sysval(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   unsigned location;
   switch (in->intrinsic) {
   case nir_intrinsic_load_frag_coord: location = VARYING_SLOT_POS; break;
   case nir_intrinsic_load_primitive_id: location = VARYING_SLOT_PRIMITIVE_ID; break;
   case nir_intrinsic_load_layer_id: location = VARYING_SLOT_LAYER; break;
   default: return false;
   }
   b->cursor = nir_before_instr(&in->instr);
   nir_def *value = nir_load_input(b, in->def.num_components, in->def.bit_size,
                                  nir_imm_int(b, 0),
                                  .io_semantics = {.location = location});
   nir_def_rewrite_uses(&in->def, value);
   nir_instr_remove(&in->instr);
   return true;
}

static bool
ivk_memory_model_access(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   if (!nir_intrinsic_has_access(in) || !(nir_intrinsic_access(in) & ACCESS_COHERENT))
      return false;
   /* HIP fences implement the ordering; volatile prevents LLVM from caching
    * coherent payload/guard loads across a polling loop or an acquire fence.
    */
   nir_intrinsic_set_access(in, nir_intrinsic_access(in) | ACCESS_VOLATILE);
   return true;
}

/* Before descriptor lowering SSBO/UBO access is still typed, so any global
 * deref or access means a buffer device address. Ray queries read the
 * acceleration structure through global memory as well. */
static bool
ivk_uses_global(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_deref &&
                nir_deref_mode_may_be(nir_instr_as_deref(instr), nir_var_mem_global))
               return true;
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_load_global: case nir_intrinsic_load_global_constant:
            case nir_intrinsic_store_global: case nir_intrinsic_global_atomic:
            case nir_intrinsic_global_atomic_swap:
            case nir_intrinsic_rq_initialize: case nir_intrinsic_rq_proceed:
            case nir_intrinsic_rq_load: case nir_intrinsic_rq_terminate:
            case nir_intrinsic_rq_generate_intersection: case nir_intrinsic_rq_confirm_intersection:
               return true;
            default:
               break;
            }
         }
      }
   }
   return false;
}

static VkResult
ivk_compile_shaders(struct vk_device *vk_device, uint32_t count,
                     struct vk_shader_compile_info *infos,
                     const struct vk_graphics_pipeline_state *state,
                     const struct vk_features *features,
                     const VkAllocationCallbacks *alloc, struct vk_shader **out)
{
   struct ivk_device *device = container_of(vk_device, struct ivk_device, vk);
   memset(out, 0, count * sizeof(*out));
   VkResult result = VK_SUCCESS;
   for (unsigned i = 0; i < count; i++) {
      nir_shader *nir = infos[i].nir;
      if (result != VK_SUCCESS) {
         ralloc_free(nir);
         continue;
      }
      bool uses_global = ivk_uses_global(nir);
      if (infos[i].flags & VK_SHADER_CREATE_UNALIGNED_DISPATCH_BIT_MESA) {
         nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(nir)));
         nir_def *limit = nir_load_ubo(&b, 3, 32, nir_imm_int(&b, 0),
            nir_imm_int(&b, sizeof(struct ir_descriptor_root)), .align_mul = 4, .range = 12);
         nir_def *id = nir_load_global_invocation_id(&b, 32);
         nir_push_if(&b, nir_bany(&b, nir_uge(&b, id, limit)));
         nir_jump(&b, nir_jump_return);
         nir_pop_if(&b, NULL);
         nir_lower_returns(nir);
      }
      nir_shader_intrinsics_pass(nir, ivk_memory_model_access, nir_metadata_all, NULL);
      if (nir->info.stage == MESA_SHADER_FRAGMENT) {
         /* Running every sample is permitted for any positive minimum. Static
          * pipeline sample shading belongs to shader state, not dynamic MS. */
         if (state && state->ms && state->ms->sample_shading_enable &&
             state->ms->min_sample_shading > 0)
            nir->info.fs.uses_sample_shading = true;
         const nir_input_attachment_options options = {.use_view_id_for_layer = state && state->mv && state->mv->view_mask};
         nir_lower_input_attachments(nir, &options);
         nir_foreach_function_impl(impl, nir) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_tex)
                     continue;
                  nir_tex_instr *tex = nir_instr_as_tex(instr);
                  if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS)
                     tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
                  else if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS)
                     tex->sampler_dim = GLSL_SAMPLER_DIM_MS;
               }
            }
         }
      }
      /* Match GL's linked form: tessellation levels are vec4/vec2 variables,
       * so dynamically indexed compact-array components lower correctly. */
      if (nir->info.stage == MESA_SHADER_TESS_CTRL || nir->info.stage == MESA_SHADER_TESS_EVAL)
         nir_lower_tess_level_array_vars_to_vec(nir);
      if (nir->info.stage == MESA_SHADER_VERTEX || nir->info.stage == MESA_SHADER_TESS_EVAL ||
          nir->info.stage == MESA_SHADER_GEOMETRY)
         nir_shader_gather_xfb_info(nir);
      ivk_nir_lower_descriptors(nir, &infos[i]);
      /* Explicit pointer phis may introduce bounded-address vector locals.
       * Materialize SSA, then collapse small address-only selections. */
      nir_lower_vars_to_ssa(nir);
      const nir_opt_peephole_select_options select = {.limit = 8};
      nir_opt_peephole_select(nir, &select);
      ivk_nir_lower_ray_queries(nir);
      /* Materialize system-value derefs before subgroup lowering, so builtin
       * mask variables take the same path as SPIR-V subgroup instructions. */
      nir_lower_system_values(nir);
      nir_shader_intrinsics_pass(nir, ivk_lower_draw_id, nir_metadata_control_flow, NULL);
      if (nir->info.stage == MESA_SHADER_FRAGMENT) {
         nir_shader_intrinsics_pass(nir, ivk_lower_fragment_sysval,
                                    nir_metadata_control_flow, NULL);
         nir_shader_tex_pass(nir, ivk_lower_implicit_texture,
                             nir_metadata_control_flow, NULL);
      }
      nir_lower_flrp(nir, 16 | 32 | 64, true);
      /* The core's native half conversion is RTE. Reuse Mesa's bit-exact RTZ
       * lowering instead of silently rounding an explicitly truncated cast. */
      nir_lower_fp16_casts(nir, nir_lower_fp16_rtz);
      ivk_lower_clip_cull_io(nir);
      if (nir->info.stage == MESA_SHADER_VERTEX ||
          nir->info.stage == MESA_SHADER_GEOMETRY ||
          nir->info.stage == MESA_SHADER_TESS_EVAL ||
          nir->info.stage == MESA_SHADER_TESS_CTRL) {
         /* TCS outputs are patch-shared memory, not invocation-local temps.
          * Keep their derefs (including compact tessellation levels) for the
          * shared NIR IO/poly lowering, but split aggregate copies below. */
         if (nir->info.stage != MESA_SHADER_TESS_CTRL)
            nir_lower_io_vars_to_temporaries(nir, nir_shader_get_entrypoint(nir), nir_var_shader_out);
         /* IO temporaries introduce whole-array/struct copies. The shared
          * emitter expects copy_deref to have scalar/vector leaves. */
         nir_split_var_copies(nir);
         nir_lower_var_copies(nir);
         nir_lower_vars_to_ssa(nir);
      }
      const nir_lower_subgroups_options subgroups = {
         .subgroup_size = ir_hip_target(device->hip)->wave_size, .ballot_bit_size = 32, .ballot_components = 4,
         .lower_to_scalar = true, .lower_subgroup_masks = true,
         .lower_quad = true, .lower_quad_vote = true,
         .lower_rotate_to_shuffle = true, .lower_rotate_clustered_to_shuffle = true,
         .lower_reduce = true, .lower_relative_shuffle = true, .lower_shuffle_to_32bit = true,
         .lower_vote_feq = true, .lower_vote_ieq = true, .lower_vote_bool_eq = true,
         .lower_first_invocation_to_ballot = true, .lower_inverse_ballot = true,
      };
      /* Rotation lowering introduces shuffle instructions. Visit again to
       * scalarize vectors and split64-bit values with the established path. */
      nir_lower_subgroups(nir, &subgroups);
      nir_lower_subgroups(nir, &subgroups);
      bool fragment_subgroups = nir->info.stage == MESA_SHADER_FRAGMENT &&
         nir_shader_intrinsics_pass(nir, ivk_lower_fragment_subgroups,
                                    nir_metadata_none, NULL);
      nir_opt_dce(nir);
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      if (fragment_subgroups)
         nir->info.fs.needs_full_quad_helper_invocations = true;
      result = ivk_compile_core(device, nir, uses_global, alloc, &out[i]);
   }
   if (result != VK_SUCCESS) {
      for (unsigned i = 0; i < count; i++) {
         if (out[i])
            ivk_shader_destroy(vk_device, out[i], alloc);
         out[i] = NULL;
      }
   }
   return result;
}

static VkResult
ivk_shader_deserialize(struct vk_device *vk_device, struct blob_reader *blob,
                        uint32_t binary_version, const VkAllocationCallbacks *alloc,
                        struct vk_shader **out)
{
   uint32_t stage = blob_read_uint32(blob);
   uint32_t block[3];
   blob_copy_bytes(blob, block, sizeof(block));
   bool uses_global = blob_read_uint32(blob);
   if (blob->overrun || stage >= MESA_SHADER_STAGES)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   nir_shader *nir = nir_deserialize(NULL, &ivk_nir_options, blob);
   if (!nir || blob->overrun || nir->info.stage != stage ||
       (stage == MESA_SHADER_COMPUTE &&
        (nir->info.workgroup_size[0] != block[0] ||
         nir->info.workgroup_size[1] != block[1] ||
         nir->info.workgroup_size[2] != block[2]))) {
      ralloc_free(nir);
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   }
   return ivk_compile_core(container_of(vk_device, struct ivk_device, vk), nir, uses_global, alloc, out);
}

static void
ivk_hash_state(struct vk_physical_device *device, const struct vk_graphics_pipeline_state *state,
                const struct vk_features *features, VkShaderStageFlags stages, blake3_hash out)
{
   memset(out, 0, BLAKE3_OUT_LEN);
   out[1] = features->nullDescriptor;
   out[2] = ir_rdebug(IR_RDEBUG_BRANCHY_UBO); /* changes descriptor lowering */
   out[3] = ir_rdebug(IR_RDEBUG_BYTE_ALIGNED_UNIFORM);
   if (stages & VK_SHADER_STAGE_FRAGMENT_BIT)
      out[0] = state && state->ms && state->ms->sample_shading_enable &&
               state->ms->min_sample_shading > 0;
}

static void
ivk_cmd_bind_shaders(struct vk_command_buffer *vk_cmd, uint32_t count,
                      const mesa_shader_stage *stages, struct vk_shader **const shaders)
{
   struct ivk_cmd_buffer *cmd = container_of(vk_cmd, struct ivk_cmd_buffer, vk);
   for (unsigned i = 0; i < count; i++)
      cmd->shaders[stages[i]] = shaders[i];
}

static void
ivk_cmd_set_graphics_state(struct vk_command_buffer *cmd,
                           const struct vk_dynamic_graphics_state *state)
{
   VkBlendOp advanced[MESA_VK_MAX_COLOR_ATTACHMENTS];
   for (unsigned a = 0; a < ARRAY_SIZE(advanced); a++)
      advanced[a] = cmd->dynamic_graphics_state.cb.attachments[a].color_blend_op;
   vk_cmd_set_dynamic_graphics_state(cmd, state);
   /* EDS3 advanced operations override the pipeline's basic blend equations.
    * The common copier treats their shared op fields as basic equation state. */
   if (!BITSET_TEST(state->set, MESA_VK_DYNAMIC_CB_BLEND_ADVANCED) &&
       BITSET_TEST(state->set, MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS))
      for (unsigned a = 0; a < state->cb.attachment_count; a++)
         if (advanced[a] >= VK_BLEND_OP_ZERO_EXT) {
            cmd->dynamic_graphics_state.cb.attachments[a].color_blend_op = advanced[a];
            cmd->dynamic_graphics_state.cb.attachments[a].alpha_blend_op = advanced[a];
         }
   /* Static pipelines do not request result clamping. The common state copier
    * omits clamp_results; reset it after any prior dynamic EDS3 setting. */
   if (BITSET_TEST(state->set, MESA_VK_DYNAMIC_CB_BLEND_ADVANCED))
      for (unsigned a = 0; a < state->cb.attachment_count; a++)
         cmd->dynamic_graphics_state.cb.attachments[a].clamp_results = false;
}

const struct vk_device_shader_ops ivk_device_shader_ops = {
   .get_nir_options = ivk_get_nir_options,
   .get_spirv_options = ivk_get_spirv_options,
   .hash_state = ivk_hash_state,
   .compile = ivk_compile_shaders,
   .deserialize = ivk_shader_deserialize,
   .cmd_bind_shaders = ivk_cmd_bind_shaders,
   .cmd_set_dynamic_graphics_state = ivk_cmd_set_graphics_state,
};
