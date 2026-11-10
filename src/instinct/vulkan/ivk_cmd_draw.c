/* SPDX-License-Identifier: MIT */
#include "ivk_cmd_buffer.h"
#include "ivk_entrypoints.h"
#include "ivk_image.h"
#include "ivk_memory.h"
#include "ivk_shader.h"
#include "ir_debug.h"
#include "ir_state.h"
#include "nir.h"
#include "poly/prim.h"
#include "util/u_math.h"
#include "util/format/u_format.h"
#include "vk_format.h"
#include "vk_standard_sample_locations.h"

static unsigned
ivk_blend_factor(VkBlendFactor factor)
{
   static const unsigned factors[] = {
      IR_BLENDFACTOR_ZERO, IR_BLENDFACTOR_ONE,
      IR_BLENDFACTOR_SRC_COLOR, IR_BLENDFACTOR_INV_SRC_COLOR,
      IR_BLENDFACTOR_DST_COLOR, IR_BLENDFACTOR_INV_DST_COLOR,
      IR_BLENDFACTOR_SRC_ALPHA, IR_BLENDFACTOR_INV_SRC_ALPHA,
      IR_BLENDFACTOR_DST_ALPHA, IR_BLENDFACTOR_INV_DST_ALPHA,
      IR_BLENDFACTOR_CONST_COLOR, IR_BLENDFACTOR_INV_CONST_COLOR,
      IR_BLENDFACTOR_CONST_ALPHA, IR_BLENDFACTOR_INV_CONST_ALPHA,
      IR_BLENDFACTOR_SRC_ALPHA_SATURATE,
      IR_BLENDFACTOR_SRC1_COLOR, IR_BLENDFACTOR_INV_SRC1_COLOR,
      IR_BLENDFACTOR_SRC1_ALPHA, IR_BLENDFACTOR_INV_SRC1_ALPHA,
   };
   assert(factor < ARRAY_SIZE(factors));
   return factors[factor];
}

static unsigned
ivk_logic_op(VkLogicOp op)
{
   static const unsigned ops[] = {
      IR_LOGICOP_CLEAR, IR_LOGICOP_AND, IR_LOGICOP_AND_REVERSE,
      IR_LOGICOP_COPY, IR_LOGICOP_AND_INVERTED, IR_LOGICOP_NOOP,
      IR_LOGICOP_XOR, IR_LOGICOP_OR, IR_LOGICOP_NOR, IR_LOGICOP_EQUIV,
      IR_LOGICOP_INVERT, IR_LOGICOP_OR_REVERSE, IR_LOGICOP_COPY_INVERTED,
      IR_LOGICOP_OR_INVERTED, IR_LOGICOP_NAND, IR_LOGICOP_SET,
   };
   assert(op < ARRAY_SIZE(ops));
   return ops[op];
}

static unsigned
ivk_advanced_blend(VkBlendOp op)
{
   switch (op) {
   case VK_BLEND_OP_MULTIPLY_EXT: return IR_ADVANCED_BLEND_MULTIPLY;
   case VK_BLEND_OP_SCREEN_EXT: return IR_ADVANCED_BLEND_SCREEN;
   case VK_BLEND_OP_OVERLAY_EXT: return IR_ADVANCED_BLEND_OVERLAY;
   case VK_BLEND_OP_DARKEN_EXT: return IR_ADVANCED_BLEND_DARKEN;
   case VK_BLEND_OP_LIGHTEN_EXT: return IR_ADVANCED_BLEND_LIGHTEN;
   case VK_BLEND_OP_COLORDODGE_EXT: return IR_ADVANCED_BLEND_COLORDODGE;
   case VK_BLEND_OP_COLORBURN_EXT: return IR_ADVANCED_BLEND_COLORBURN;
   case VK_BLEND_OP_HARDLIGHT_EXT: return IR_ADVANCED_BLEND_HARDLIGHT;
   case VK_BLEND_OP_SOFTLIGHT_EXT: return IR_ADVANCED_BLEND_SOFTLIGHT;
   case VK_BLEND_OP_DIFFERENCE_EXT: return IR_ADVANCED_BLEND_DIFFERENCE;
   case VK_BLEND_OP_EXCLUSION_EXT: return IR_ADVANCED_BLEND_EXCLUSION;
   case VK_BLEND_OP_HSL_HUE_EXT: return IR_ADVANCED_BLEND_HSL_HUE;
   case VK_BLEND_OP_HSL_SATURATION_EXT: return IR_ADVANCED_BLEND_HSL_SATURATION;
   case VK_BLEND_OP_HSL_COLOR_EXT: return IR_ADVANCED_BLEND_HSL_COLOR;
   case VK_BLEND_OP_HSL_LUMINOSITY_EXT: return IR_ADVANCED_BLEND_HSL_LUMINOSITY;
   default: return IR_ADVANCED_BLEND_NONE;
   }
}

static enum mesa_prim
ivk_topology(VkPrimitiveTopology topology)
{
   static const enum mesa_prim modes[] = {
      MESA_PRIM_POINTS, MESA_PRIM_LINES, MESA_PRIM_LINE_STRIP,
      MESA_PRIM_TRIANGLES, MESA_PRIM_TRIANGLE_STRIP, MESA_PRIM_TRIANGLE_FAN,
      MESA_PRIM_LINES_ADJACENCY, MESA_PRIM_LINE_STRIP_ADJACENCY,
      MESA_PRIM_TRIANGLES_ADJACENCY, MESA_PRIM_TRIANGLE_STRIP_ADJACENCY,
      MESA_PRIM_PATCHES,
   };
   assert(topology < ARRAY_SIZE(modes));
   return modes[topology];
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdBindVertexBuffers2(VkCommandBuffer commandBuffer, uint32_t firstBinding,
                          uint32_t bindingCount, const VkBuffer *buffers,
                          const VkDeviceSize *offsets, const VkDeviceSize *sizes,
                          const VkDeviceSize *strides)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   for (unsigned i = 0; i < bindingCount; i++) {
      VK_FROM_HANDLE(ivk_buffer, buffer, buffers[i]);
      cmd->vertex_buffers[firstBinding + i].address = buffer ? buffer->vk.device_address + offsets[i] : 0;
      cmd->vertex_buffers[firstBinding + i].size = buffer ?
         vk_buffer_range(&buffer->vk, offsets[i], sizes ? sizes[i] : VK_WHOLE_SIZE) : 0;
   }
   if (strides)
      vk_cmd_set_vertex_binding_strides(&cmd->vk, firstBinding, bindingCount, strides);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdBindIndexBuffer2(VkCommandBuffer commandBuffer, VkBuffer buffer,
                        VkDeviceSize offset, VkDeviceSize size, VkIndexType indexType)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_buffer, index, buffer);
   cmd->index_address = index ? index->vk.device_address + offset : 0;
   cmd->index_size = index ? vk_buffer_range(&index->vk, offset, size) : 0;
   cmd->index_type = indexType;
   vk_cmd_set_index_buffer_type(&cmd->vk, indexType);
}

static ir_offset
ivk_draw_vertex_state(struct ivk_cmd_buffer *cmd, bool indexed, unsigned count,
                      unsigned first, int base_vertex, unsigned base_instance)
{
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct ir_vertex_state vertex = {
      .indices = indexed ? cmd->index_address : 0,
      .index_bytes = indexed ? cmd->index_size : 0,
      .index_size = indexed ? (cmd->index_type == VK_INDEX_TYPE_UINT8_EXT ? 1 :
                               cmd->index_type == VK_INDEX_TYPE_UINT16 ? 2 : 4) : 0,
      .start = first, .count = count,
      .base_vertex = base_vertex, .base_instance = base_instance,
      .restart = indexed && dyn->ia.primitive_restart_enable,
      .restart_index = dyn->ia.primitive_restart_index,
      .mode = ivk_topology(dyn->ia.primitive_topology),
   };
   /* Attributes the vertex shader never reads are not pulled. Each element is
    * fetched independently, so dropping dead ones changes no shader input.
    * 64-bit formats may span two locations and are always kept. */
   const struct ir_shader *vs = cmd->shaders[MESA_SHADER_VERTEX] ?
      container_of(cmd->shaders[MESA_SHADER_VERTEX], struct ivk_shader, vk)->core : NULL;
   uint64_t read = vs && !ir_rdebug(IR_RDEBUG_ALL_VERTEX_INPUTS) ? vs->inputs : ~UINT64_C(0);
   u_foreach_bit(location, dyn->vi->attributes_valid) {
      const struct vk_vertex_attribute_state *attribute = &dyn->vi->attributes[location];
      const struct vk_vertex_binding_state *binding = &dyn->vi->bindings[attribute->binding];
      const struct util_format_description *format = vk_format_description(attribute->format);
      if (!(read & BITFIELD64_BIT(VERT_ATTRIB_GENERIC0 + location)) && format->block.bits <= 128 &&
          format->channel[0].size < 64)
         continue;
      struct ir_vertex_element *element = &vertex.elements[vertex.num_elements++];
      element->address = cmd->vertex_buffers[attribute->binding].address;
      element->size = cmd->vertex_buffers[attribute->binding].size;
      if (attribute->offset <= element->size) {
         element->address += attribute->offset;
         element->size -= attribute->offset;
      } else {
         element->address = element->size = 0;
      }
      element->stride = dyn->vi_binding_strides[attribute->binding];
      element->divisor = binding->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE ? binding->divisor : 0;
      element->zero_divisor = binding->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE && !binding->divisor;
      element->slot = VERT_ATTRIB_GENERIC0 + location;
      element->bytes = format->block.bits / 8;
      element->pure_integer = vk_format_is_int(attribute->format);
      for (unsigned c = 0; c < 4; c++) {
         const struct util_format_channel_description *channel = &format->channel[c];
         element->channel[c] = (struct ir_vertex_channel){
            .type = channel->type == UTIL_FORMAT_TYPE_FLOAT ? IR_VERTEX_FLOAT :
                    channel->type == UTIL_FORMAT_TYPE_SIGNED ? IR_VERTEX_SINT :
                    channel->type == UTIL_FORMAT_TYPE_UNSIGNED ? IR_VERTEX_UINT : IR_VERTEX_VOID,
            .size = channel->size, .shift = channel->shift,
            .normalized = channel->normalized, .pure_integer = channel->pure_integer,
         };
         element->swizzle[c] = format->swizzle[c];
      }
   }
   return ir_command_stream_alloc(cmd->stream, &vertex, sizeof(vertex));
}

static void
ivk_draw_raster_state(struct ivk_cmd_buffer *cmd, struct ir_cmd_draw *draw)
{
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct ir_raster_state *state = &draw->state;
   const struct ir_shader *fs = draw->program->fs;
   const struct ir_shader *producer = draw->program->gs ? draw->program->gs :
                                     draw->program->tes ? draw->program->tes : draw->program->vs;
   *state = (struct ir_raster_state){
      .width = cmd->rendering.x + cmd->rendering.width,
      .height = cmd->rendering.y + cmd->rendering.height,
      .layers = MAX2(cmd->rendering.layers, 1), .layered = cmd->rendering.layers > 1,
      .nr_cbufs = cmd->rendering_active ? cmd->rendering.color_count : dyn->cb.attachment_count,
      .position_slot = VARYING_SLOT_POS, .face_slot = VARYING_SLOT_FACE,
      .occlusion = cmd->occlusion_counter,
      .clip_halfz = !dyn->vp.depth_clip_negative_one_to_one,
      .depth_clip_near = vk_rasterization_state_depth_clip_enable(&dyn->rs),
      .depth_clip_far = vk_rasterization_state_depth_clip_enable(&dyn->rs),
      .depth_clamp = dyn->rs.depth_clamp_enable,
      .cull_face = dyn->rs.cull_mode,
      .front_ccw = dyn->rs.front_face == VK_FRONT_FACE_CLOCKWISE,
      .flatshade_first = dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT,
      .scissor_enable = true, .rasterizer_discard = dyn->rs.rasterizer_discard_enable,
      .sample_count = MAX2(dyn->ms.rasterization_samples, 1), .sample_mask = dyn->ms.sample_mask,
      .multisample = true, .single_sample_coverage = true,
      .per_sample = fs->resources.per_sample || fs->nir->info.fs.uses_sample_shading ||
                    fs->nir->info.fs.uses_sample_qualifier,
      .alpha_to_coverage = dyn->ms.alpha_to_coverage_enable, .alpha_to_one = dyn->ms.alpha_to_one_enable,
      .color_outputs = (fs->nir->info.outputs_written >> FRAG_RESULT_DATA0) & 0xff,
      .needs_quads = fs->resources.needs_quads,
      .clip_distance_slot = VARYING_SLOT_CLIP_DIST0,
      .cull_distance_start = producer->nir->info.clip_distance_array_size,
      .cull_distance_count = producer->nir->info.cull_distance_array_size,
      .writes_memory = fs->resources.writes_memory || draw->program->vs->resources.writes_memory ||
                       (draw->program->gs && draw->program->gs->resources.writes_memory) ||
                       (draw->program->tcs && draw->program->tcs->resources.writes_memory) ||
                       (draw->program->tes && draw->program->tes->resources.writes_memory),
      .early_fragment_tests = fs->nir->info.fs.early_fragment_tests,
      .point_quad = true, .sprite_upper_left = true, .point_bottom_edge = false,
      .precise_interpolation = true,
      .primitive_size = dyn->rs.line.width, .point_size_max = 256,
      .polygon_line_width = dyn->rs.line.width, .polygon_point_size = 1,
      .fill_front = dyn->rs.polygon_mode, .fill_back = dyn->rs.polygon_mode,
      .line_rectangular = dyn->rs.line.mode != VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR,
      .line_bottom_edge = true,
      .line_smooth = dyn->rs.line.mode == VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_KHR,
      .line_stipple_pattern = dyn->rs.line.stipple.pattern,
      .line_stipple_factor = dyn->rs.line.stipple.enable ? dyn->rs.line.stipple.factor : 0,
      .line_stipple_reset = !draw->program->gs &&
         (dyn->ia.primitive_topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ||
          dyn->ia.primitive_topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY),
      .depth_test = dyn->ds.depth.test_enable, .depth_write = dyn->ds.depth.write_enable,
      .depth_func = dyn->ds.depth.compare_op,
      .depth_bounds_min = dyn->ds.depth.bounds_test.min,
      .depth_bounds_max = dyn->ds.depth.bounds_test.max,
      .logicop_enable = dyn->cb.logic_op_enable ? 1u | IR_LOGICOP_DISABLE_SRGB : 0,
      .logicop_func = ivk_logic_op(dyn->cb.logic_op),
   };
   assert(state->cull_distance_start + state->cull_distance_count <= 8);
   state->clip_plane_enable = BITFIELD_MASK(producer->nir->info.clip_distance_array_size);
   if (dyn->ds.depth.bounds_test.enable)
      state->clip_plane_enable |= IR_DEPTH_BOUNDS_ENABLE;
   if (fs->nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DUAL_SRC_BLEND))
      state->color_outputs |= 1u;
   state->active_inputs[0] = fs->nir->info.inputs_read;
   state->active_inputs[1] = fs->nir->info.inputs_read >> 32;
   if (fs->nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH))
      state->depth_output = FRAG_RESULT_DEPTH + 1;
   if (producer->nir->info.outputs_written & VARYING_BIT_PSIZ)
      state->point_size_slot = VARYING_SLOT_PSIZ + 1;
   if (producer->nir->info.outputs_written & VARYING_BIT_LAYER)
      state->layer_slot = VARYING_SLOT_LAYER + 1;
   if (producer->nir->info.outputs_written & VARYING_BIT_VIEWPORT)
      state->viewport_slot = VARYING_SLOT_VIEWPORT + 1;
   if (producer->nir->info.outputs_written & VARYING_BIT_PRIMITIVE_ID)
      state->primitive_id_slot = VARYING_SLOT_PRIMITIVE_ID + 1;
   state->sprite_inputs[VARYING_SLOT_PNTC / 32] = 1u << (VARYING_SLOT_PNTC % 32);
   nir_foreach_shader_in_variable(var, fs->nir) {
      unsigned count = glsl_count_attribute_slots(var->type, false);
      for (unsigned i = 0; i < count; i++) {
         unsigned slot = var->data.location + i;
         state->interpolation[slot] = var->data.interpolation == INTERP_MODE_FLAT ? IR_RASTER_INTERP_FLAT :
                                      var->data.interpolation == INTERP_MODE_NOPERSPECTIVE ? IR_RASTER_INTERP_LINEAR : IR_RASTER_INTERP_SMOOTH;
         if (var->data.centroid)
            state->centroid_inputs[slot / 32] |= 1u << (slot % 32);
      }
   }
   for (unsigned rt = 0; rt < state->nr_cbufs; rt++) {
      const struct ir_attachment empty = {0};
      const struct ir_attachment *attachment = cmd->rendering_active ?
         ir_command_stream_map(cmd->stream, cmd->rendering.color_attachments + rt * sizeof(struct ir_attachment)) : &empty;
      VK_FROM_HANDLE(ivk_image_view, view,
         cmd->rendering_active ? cmd->attachments[rt].imageView : VK_NULL_HANDLE);
      const struct vk_color_blend_attachment_state *blend = &dyn->cb.attachments[rt];
      const VkFormat format = view ? view->vk.view_format : cmd->inherited_formats[rt];
      struct ir_color_state *color = &state->cbufs[rt];
      *color = (struct ir_color_state){
         .address = attachment->view.address, .stride = attachment->view.row_stride,
         .layer_stride = attachment->view.layer_stride, .layers = attachment->view.layers,
         .format = attachment->view.format, .bytes = attachment->view.element_bytes,
         .srgb = vk_format_is_srgb(format),
         .mask = dyn->cb.color_write_enables & (1u << rt) ? blend->write_mask : 0,
         .blend_enable = blend->blend_enable && !dyn->cb.logic_op_enable &&
                         !IR_TEXTURE_IS_INTEGER(attachment->view.format),
         .advanced_blend = blend->blend_enable && !dyn->cb.logic_op_enable ?
                           ivk_advanced_blend(blend->color_blend_op) : 0,
         .advanced_blend_clamp = blend->clamp_results,
         .blend_func = {blend->color_blend_op, blend->alpha_blend_op},
         .blend_src = {ivk_blend_factor(blend->src_color_blend_factor), ivk_blend_factor(blend->src_alpha_blend_factor)},
         .blend_dst = {ivk_blend_factor(blend->dst_color_blend_factor), ivk_blend_factor(blend->dst_alpha_blend_factor)},
      };
   }
   /* Output locations are separate from physical attachment/blend indices.
    * Input descriptors already name their views, so input-index remapping
    * does not change resource storage or require descriptor replay. */
   struct ir_color_state physical[IR_MAX_RENDER_TARGETS];
   memcpy(physical, state->cbufs, sizeof(physical));
   memset(state->cbufs, 0, sizeof(state->cbufs));
   unsigned physical_count = state->nr_cbufs;
   state->nr_cbufs = 0;
   draw->remap_color_attachments = true;
   for (unsigned rt = 0; rt < physical_count; rt++) {
      unsigned location = dyn->cal.color_map[rt];
      if (location >= IR_MAX_RENDER_TARGETS)
         continue;
      state->cbufs[location] = physical[rt];
      draw->color_attachment_map[location] = rt + 1;
      state->nr_cbufs = MAX2(state->nr_cbufs, location + 1);
   }
   ir_offset depth_offset = cmd->rendering.depth_attachment ? cmd->rendering.depth_attachment :
                           cmd->rendering.stencil_attachment;
   if (depth_offset) {
      const struct ir_attachment *attachment = ir_command_stream_map(cmd->stream, depth_offset);
      draw->depth = attachment->view.address;
      state->depth_stride = attachment->view.row_stride;
      state->depth_layer_stride = attachment->view.layer_stride;
      state->depth_layers = attachment->view.layers;
      VK_FROM_HANDLE(ivk_image_view, view,
         cmd->attachments[cmd->rendering.depth_attachment ? IR_MAX_RENDER_TARGETS : IR_MAX_RENDER_TARGETS + 1].imageView);
      switch (view->vk.format) {
      case VK_FORMAT_D16_UNORM: state->depth_format = IR_RASTER_DEPTH_Z16; break;
      case VK_FORMAT_X8_D24_UNORM_PACK32:
      case VK_FORMAT_D24_UNORM_S8_UINT: state->depth_format = IR_RASTER_DEPTH_Z24S8; break;
      case VK_FORMAT_D32_SFLOAT: state->depth_format = IR_RASTER_DEPTH_Z32F; break;
      case VK_FORMAT_D32_SFLOAT_S8_UINT: state->depth_format = IR_RASTER_DEPTH_Z32FS8; break;
      default: break;
      }
      if (cmd->rendering.stencil_attachment)
         state->stencil_bytes = attachment->view.element_bytes;
   }
   state->stencil_enable = dyn->ds.stencil.test_enable &&
      (!cmd->rendering_active || cmd->rendering.stencil_attachment);
   const struct vk_stencil_test_face_state *faces[2] = {&dyn->ds.stencil.front, &dyn->ds.stencil.back};
   static const unsigned ops[] = {IR_STENCIL_OP_KEEP, IR_STENCIL_OP_ZERO,
      IR_STENCIL_OP_REPLACE, IR_STENCIL_OP_INCR, IR_STENCIL_OP_DECR,
      IR_STENCIL_OP_INVERT, IR_STENCIL_OP_INCR_WRAP, IR_STENCIL_OP_DECR_WRAP};
   for (unsigned i = 0; i < 2; i++)
      state->stencil[i] = (struct ir_stencil_state){
         .func = faces[i]->op.compare, .fail_op = ops[faces[i]->op.fail],
         .zfail_op = ops[faces[i]->op.depth_fail], .zpass_op = ops[faces[i]->op.pass],
         .value_mask = faces[i]->compare_mask, .write_mask = faces[i]->write_mask,
         .ref = faces[i]->reference,
      };
   if (dyn->rs.depth_bias.enable) {
      state->polygon_offset_mask = 7;
      state->offset_scale = dyn->rs.depth_bias.slope_factor;
      state->offset_clamp = dyn->rs.depth_bias.clamp;
      state->offset_units = dyn->rs.depth_bias.constant_factor;
      state->offset_float = dyn->rs.depth_bias.representation != VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT &&
         (state->depth_format == IR_RASTER_DEPTH_Z32F || state->depth_format == IR_RASTER_DEPTH_Z32FS8);
      if (!state->offset_float && dyn->rs.depth_bias.representation != VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT)
         state->offset_units /= state->depth_format == IR_RASTER_DEPTH_Z16 ? 65535.0f : 16777215.0f;
   }
   bool color_writes = false;
   for (unsigned rt = 0; rt < state->nr_cbufs; rt++)
      color_writes |= state->cbufs[rt].address && state->cbufs[rt].mask;
   state->depth_only = ir_raster_depth_only(&fs->resources, state, color_writes,
      cmd->rendering.depth_attachment, draw->depth, dyn->ds.depth.bounds_test.enable,
      cmd->statistics_counter || cmd->inherited_statistics,
      dyn->rs.conservative_mode != VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT);
   memcpy(state->blend_color, dyn->cb.blend_constants, sizeof(state->blend_color));
   struct ir_viewport_state viewports[IR_MAX_VIEWPORTS] = {0};
   for (unsigned i = 0; i < dyn->vp.viewport_count; i++) {
      const VkViewport *vp = &dyn->vp.viewports[i];
      const VkRect2D *sc = &dyn->vp.scissors[i];
      viewports[i] = (struct ir_viewport_state){
         .scale = {vp->width * 0.5f, vp->height * 0.5f, vp->maxDepth - vp->minDepth},
         .translate = {vp->x + vp->width * 0.5f, vp->y + vp->height * 0.5f, vp->minDepth},
         .minx = MAX2(sc->offset.x, (int)cmd->rendering.x),
         .miny = MAX2(sc->offset.y, (int)cmd->rendering.y),
         .maxx = cmd->rendering_active ? MIN2(sc->offset.x + sc->extent.width, state->width) : sc->offset.x + sc->extent.width,
         .maxy = cmd->rendering_active ? MIN2(sc->offset.y + sc->extent.height, state->height) : sc->offset.y + sc->extent.height,
      };
      if (dyn->vp.depth_clip_negative_one_to_one) {
         viewports[i].scale[2] *= 0.5f;
         viewports[i].translate[2] += viewports[i].scale[2];
      }
   }
   memcpy(state->viewport_scale, viewports[0].scale, sizeof(state->viewport_scale));
   memcpy(state->viewport_translate, viewports[0].translate, sizeof(state->viewport_translate));
   draw->viewports = ir_command_stream_alloc(cmd->stream, viewports, sizeof(viewports));
   if (!cmd->standard_samples) {
      float samples[15][2];
      for (unsigned count = 1; count <= 8; count *= 2) {
         const struct vk_sample_locations_state *locations = vk_standard_sample_locations_state(count);
         for (unsigned i = 0; i < count; i++) {
            samples[count - 1 + i][0] = locations->locations[i].x;
            samples[count - 1 + i][1] = locations->locations[i].y;
         }
      }
      cmd->standard_samples = ir_command_stream_alloc(cmd->stream, samples, sizeof(samples));
   }
   draw->sample_locations = cmd->standard_samples;
}

/* Hazard summary of one draw: everything it may read (attachments are W from
 * BeginRendering). Shader memory writes, global pointers and draw side
 * effects (queries, statistics, XFB) are unknown. */
static void
ivk_draw_hazards(struct ivk_cmd_buffer *cmd, bool indexed, const struct ir_cmd_draw *d)
{
   struct ivk_hazard_builder *b = &cmd->hazard;
   static const mesa_shader_stage graphics[] = {MESA_SHADER_VERTEX, MESA_SHADER_TESS_CTRL,
      MESA_SHADER_TESS_EVAL, MESA_SHADER_GEOMETRY, MESA_SHADER_FRAGMENT};
   for (unsigned i = 0; i < ARRAY_SIZE(graphics); i++) {
      const struct ivk_shader *shader = cmd->shaders[graphics[i]] ?
         container_of(cmd->shaders[graphics[i]], struct ivk_shader, vk) : NULL;
      if (shader && (shader->uses_global || shader->core->resources.writes_memory))
         ivk_hazard_builder_set_unknown(b, "shader writes memory or uses global pointers");
   }
   if (d->state.occlusion || d->state.generated_primitives || d->stream_output ||
       cmd->statistics_counter || cmd->inherited_statistics || d->arguments.byte_count_stride)
      ivk_hazard_builder_set_unknown(b, "query, statistics or transform feedback draw");
   if (b->unknown)
      return;
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   u_foreach_bit(location, dyn->vi->attributes_valid) {
      unsigned binding = dyn->vi->attributes[location].binding;
      ivk_hazard_builder_add(b, false, cmd->vertex_buffers[binding].address,
                             cmd->vertex_buffers[binding].size);
   }
   if (indexed)
      ivk_hazard_builder_add(b, false, cmd->index_address, cmd->index_size);
   if (d->arguments.type != IR_DRAW_DIRECT) {
      ivk_hazard_builder_add(b, false, d->arguments.argument_address, d->arguments.argument_size);
      ivk_hazard_builder_add(b, false, d->arguments.count_address, 4);
   }
   for (unsigned i = 0; i < IVK_MAX_DYNAMIC_BUFFERS; i++)
      ivk_hazard_builder_add(b, false, cmd->descriptors[0].root.dynamic_buffers[i].address,
                             cmd->descriptors[0].root.dynamic_buffers[i].size);
   for (unsigned i = 0; i < IVK_MAX_SETS; i++) {
      struct ivk_descriptor_set *set = cmd->descriptors[0].sets[i];
      if (set == &cmd->descriptors[0].push[i]) {
         ivk_hazard_scan_set(b, set); /* push contents change per draw */
         continue;
      }
      bool seen = !set;
      util_dynarray_foreach(&cmd->hazard_sets, struct ivk_descriptor_set *, other)
         seen |= *other == set;
      struct ivk_descriptor_set **slot = seen ? NULL :
         util_dynarray_grow(&cmd->hazard_sets, struct ivk_descriptor_set *, 1);
      if (slot)
         *slot = set;
      else if (!seen)
         ivk_hazard_builder_set_unknown(b, "out of memory");
   }
}

static void
ivk_record_draw(struct ivk_cmd_buffer *cmd, bool indexed, unsigned count,
                 unsigned instances, unsigned first, int base_vertex, unsigned base_instance,
                 unsigned draw_id, const struct ir_draw_arguments *indirect)
{
   if (!indirect && (!count || !instances))
      return;
   struct ir_shader *stages[IR_NUM_STAGES] = {0};
   static const mesa_shader_stage mesa_stages[IR_NUM_STAGES] = {
      MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT, MESA_SHADER_COMPUTE,
      MESA_SHADER_GEOMETRY, MESA_SHADER_TESS_CTRL, MESA_SHADER_TESS_EVAL,
   };
   for (unsigned i = 0; i < IR_NUM_STAGES; i++)
      if (i != IR_STAGE_COMPUTE && cmd->shaders[mesa_stages[i]])
         stages[i] = container_of(cmd->shaders[mesa_stages[i]], struct ivk_shader, vk)->core;
   if (!stages[IR_STAGE_FRAGMENT]) {
      struct ivk_device *device = container_of(cmd->vk.base.device, struct ivk_device, vk);
      stages[IR_STAGE_FRAGMENT] = device->noop_fs;
   }
   struct ir_program *program = ir_program_create(stages);
   if (!program) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   /* Active XFB cannot use multiview (VUID-None-02373), so its mutable
    * legacy continuation belongs to a single view, just as in GL. */
   bool legacy_indirect = indirect && (program->tes || cmd->xfb_active);
   if (legacy_indirect && !program->tes) {
      count = IR_INDIRECT_BATCH * (program->gs ? program->gs->nir->info.gs.vertices_in : 3);
      instances = 1;
   }
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   enum mesa_prim mode = ivk_topology(dyn->ia.primitive_topology);
   unsigned patch_vertices = program->tes ? dyn->ts.patch_control_points : 0;
   unsigned tess_width = 0;
   if (program->tes) {
      if (mode != MESA_PRIM_PATCHES || !patch_vertices || patch_vertices > 32) {
         ir_program_release(program);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      tess_width = program->tes->nir->info.tess.point_mode ? 1 :
         program->tes->nir->info.tess._primitive_mode == TESS_PRIMITIVE_ISOLINES ? 2 : 3;
      enum mesa_prim input = tess_width == 1 ? MESA_PRIM_POINTS :
                            tess_width == 2 ? MESA_PRIM_LINES : MESA_PRIM_TRIANGLES;
      if (program->gs && input != program->gs->nir->info.gs.input_primitive) {
         ir_program_release(program);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      /* The legacy executor assembles bounded batches on the device, reading
       * live indirect arguments/count after preceding commands complete. */
      if (indirect)
         count = IR_INDIRECT_BATCH * patch_vertices;
   }
   unsigned primitives = program->tes ? count / patch_vertices :
                         u_decomposed_prims_for_vertices(mode, count);
   if (program->tes && primitives > UINT32_MAX / 24576) {
      ir_program_release(program);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }
   if (!primitives && !indirect) {
      ir_program_release(program);
      return;
   }
   struct ir_cmd draw = {.type = IR_CMD_DRAW, .d = {
      .program = program, .instances = instances, .input_vertices = count, .exact = true,
      .inherit_rendering = !cmd->rendering_active,
      .restart = indexed && cmd->vk.dynamic_graphics_state.ia.primitive_restart_enable,
      .input_primitives = primitives,
      .arguments = {.type = IR_DRAW_DIRECT, .indexed = indexed, .count = count,
                    .instance_count = instances, .first = first, .first_instance = base_instance,
                    .base_vertex = base_vertex},
   }};
   if (indirect) {
      draw.d.arguments = *indirect;
      draw.d.device_indirect = !legacy_indirect;
      draw.d.draw_id_offset = sizeof(struct ir_descriptor_root);
      if (legacy_indirect) {
         struct ir_indirect args = {
            .address = indirect->argument_address, .bytes = indirect->argument_size,
            .count_address = indirect->count_address, .stride = indirect->stride,
            .draw_count = indirect->max_draw_count,
            .draw_id_offset = draw.d.draw_id_offset,
            .byte_count_stride = indirect->byte_count_stride,
            .byte_count_offset = indirect->byte_count_offset,
            .byte_count_instances = indirect->instance_count,
            .byte_count_first_instance = indirect->first_instance,
         };
         draw.d.indirect = ir_command_stream_alloc(cmd->stream, &args, sizeof(args));
      }
   }
   draw.d.vertex_state = ivk_draw_vertex_state(cmd, indexed, count, first, base_vertex, base_instance);
   ivk_draw_raster_state(cmd, &draw.d);
   for (unsigned stream = 0; stream < IR_GS_MAX_STREAMS; stream++)
      if (cmd->generated_queries[stream])
         draw.d.state.generated_primitives = cmd->xfb_counters + 32;
   if (cmd->xfb_active) {
      const struct ir_shader *last = program->gs ? program->gs : program->tes ? program->tes : program->vs;
      const struct ir_stream_output_info *info = &last->stream_output;
      struct ir_stream_output so = {.num_outputs = info->num_outputs};
      memcpy(so.query_written, cmd->xfb_written, sizeof(so.query_written));
      memcpy(so.query_needed, cmd->xfb_needed, sizeof(so.query_needed));
      for (unsigned b = 0; b < 4; b++) {
         so.buffer[b] = cmd->xfb_buffers[b].address;
         so.size[b] = cmd->xfb_buffers[b].size;
         so.offset[b] = cmd->xfb_counters + b * 8;
         so.stride[b] = so.buffer[b] ? info->stride[b] * 4 : 0;
      }
      for (unsigned i = 0; i < so.num_outputs; i++) {
         so.output[i] = info->output[i];
         so.output[i].slot = last->output_slot[info->output[i].slot];
         so.output[i].offset *= 4;
         so.buffer_stream[so.output[i].buffer] = so.output[i].stream;
      }
      draw.d.stream_output = ir_command_stream_alloc(cmd->stream, &so, sizeof(so));
   }
   draw.d.state.vertex_count = count;
   draw.d.state.triangle_count = primitives;
   draw.d.tess_input = patch_vertices;
   draw.d.tess_flip_winding = program->tes &&
      dyn->ts.domain_origin == VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT;
   unsigned gs_primitives = primitives;
   if (program->tes) {
      draw.d.state.vertex_count = primitives * 8192;
      draw.d.state.triangle_count = primitives * (24576 / tess_width);
      gs_primitives = draw.d.state.triangle_count;
   }
   if (program->gs) {
      unsigned vertices = MAX2(program->gs->nir->info.gs.vertices_out, 1);
      unsigned invocations = program->gs->nir->info.gs.invocations;
      if (!invocations || gs_primitives > UINT32_MAX / vertices / invocations) {
         ir_program_release(program);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      draw.d.state.vertex_count = gs_primitives * vertices * invocations;
      draw.d.state.triangle_count = draw.d.state.vertex_count;
   }
   draw.d.state.primitive_kind = mode == MESA_PRIM_POINTS ? IR_PRIMITIVE_POINT :
                                mode < MESA_PRIM_TRIANGLES || mode == MESA_PRIM_LINES_ADJACENCY ||
                                mode == MESA_PRIM_LINE_STRIP_ADJACENCY ? IR_PRIMITIVE_LINE : IR_PRIMITIVE_TRIANGLE;
   if (program->tes)
      draw.d.state.primitive_kind = tess_width == 1 ? IR_PRIMITIVE_POINT :
                                    tess_width == 2 ? IR_PRIMITIVE_LINE : IR_PRIMITIVE_TRIANGLE;
   if (program->gs)
      draw.d.state.primitive_kind = program->gs->nir->info.gs.output_primitive == MESA_PRIM_POINTS ? IR_PRIMITIVE_POINT :
                                    program->gs->nir->info.gs.output_primitive == MESA_PRIM_LINE_STRIP ? IR_PRIMITIVE_LINE : IR_PRIMITIVE_TRIANGLE;
   draw.d.state.depth_only &= draw.d.state.primitive_kind == IR_PRIMITIVE_TRIANGLE;
   if (program->tes && draw.d.state.primitive_kind == IR_PRIMITIVE_POINT)
      draw.d.state.primitive_size = 1;
   bool implicit = mode == MESA_PRIM_POINTS || mode == MESA_PRIM_LINES || mode == MESA_PRIM_TRIANGLES;
   if (!implicit && !program->gs && !program->tes && !indirect) {
      draw.d.indices = ir_command_stream_alloc(cmd->stream, NULL, primitives * 3 * sizeof(uint32_t));
      uint32_t *indices = ir_command_stream_map(cmd->stream, draw.d.indices);
      for (unsigned p = 0; p < primitives; p++) {
         for (unsigned v = 0; v < 3; v++) {
            unsigned core = draw.d.state.primitive_kind == IR_PRIMITIVE_LINE ? MIN2(v, 1) : v;
            if (mode >= MESA_PRIM_LINES_ADJACENCY)
               core = draw.d.state.primitive_kind == IR_PRIMITIVE_LINE ? core + 1 : core * 2;
            indices[p * 3 + v] = poly_vertex_id_for_topology(mode, draw.d.state.flatshade_first, p, core, primitives);
         }
      }
   }
   ivk_draw_hazards(cmd, indexed, &draw.d);
   ir_offset push_offsets[IVK_MAX_SETS] = {0};
   ivk_upload_push_sets(cmd, 0, push_offsets);
   struct {
      struct ir_descriptor_root descriptors;
      uint32_t draw_id, first_vertex, view_index;
   } root = {.descriptors = cmd->descriptors[0].root, .draw_id = draw_id,
             .first_vertex = indexed ? base_vertex : first};
   uint32_t views = cmd->rendering.view_mask;
   do {
      unsigned view = views ? u_bit_scan(&views) : 0;
      /* Each replay owns its root, including indirect continuations which copy
       * the root and update only draw_id/first_vertex on the device. */
      root.view_index = view;
      ir_offset uniform_offset;
      ivk_upload_root(cmd, 0, &root, sizeof(root), push_offsets, &uniform_offset);
      for (unsigned i = 0; i < IR_NUM_STAGES; i++)
         if (stages[i])
            draw.d.ubos[i] = uniform_offset;
      /* Tessellation's legacy continuation mutates its cursor while executing.
       * A later view must start at the first indirect draw, not the prior view's
       * completed cursor. Keep continuation storage private to each replay. */
      if (draw.d.indirect) {
         struct ir_indirect args = *(const struct ir_indirect *)ir_command_stream_map(cmd->stream, draw.d.indirect);
         draw.d.indirect = ir_command_stream_alloc(cmd->stream, &args, sizeof(args));
      }
      if (cmd->statistics_counter)
         draw.d.statistics = cmd->statistics_counter +
            util_bitcount(cmd->rendering.view_mask & ((1u << view) - 1)) * 88ull;
      if (cmd->statistics_counter || cmd->inherited_statistics) {
         if (!cmd->statistics_counter) draw.d.statistics = UINT64_MAX;
         ir_command_stream_mark_statistics(cmd->stream);
      }
      draw.d.state.view_index = view;
      draw.d.state.multiview = cmd->rendering.view_mask != 0;
      struct ir_vertex_state vertex = *(const struct ir_vertex_state *)ir_command_stream_map(cmd->stream, draw.d.vertex_state);
      vertex.view_index = view;
      draw.d.vertex_state = ir_command_stream_alloc(cmd->stream, &vertex, sizeof(vertex));
      ivk_cmd_record(cmd, &draw);
   } while (views);
   ir_program_release(program);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdDraw(VkCommandBuffer commandBuffer, uint32_t vertexCount, uint32_t instanceCount,
            uint32_t firstVertex, uint32_t firstInstance)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   ivk_record_draw(cmd, false, vertexCount, instanceCount, firstVertex, 0, firstInstance, 0, NULL);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdDrawIndexed(VkCommandBuffer commandBuffer, uint32_t indexCount, uint32_t instanceCount,
                   uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   ivk_record_draw(cmd, true, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance, 0, NULL);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdDrawMultiEXT(VkCommandBuffer commandBuffer, uint32_t drawCount,
                    const VkMultiDrawInfoEXT *pVertexInfo, uint32_t instanceCount,
                    uint32_t firstInstance, uint32_t stride)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   for (unsigned i = 0; i < drawCount; i++) {
      const VkMultiDrawInfoEXT *draw = (const void *)((const uint8_t *)pVertexInfo + (size_t)i * stride);
      ivk_record_draw(cmd, false, draw->vertexCount, instanceCount, draw->firstVertex, 0, firstInstance, i, NULL);
   }
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdDrawMultiIndexedEXT(VkCommandBuffer commandBuffer, uint32_t drawCount,
                           const VkMultiDrawIndexedInfoEXT *pIndexInfo, uint32_t instanceCount,
                           uint32_t firstInstance, uint32_t stride, const int32_t *pVertexOffset)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   for (unsigned i = 0; i < drawCount; i++) {
      const VkMultiDrawIndexedInfoEXT *draw = (const void *)((const uint8_t *)pIndexInfo + (size_t)i * stride);
      ivk_record_draw(cmd, true, draw->indexCount, instanceCount, draw->firstIndex,
                       pVertexOffset ? *pVertexOffset : draw->vertexOffset, firstInstance, i, NULL);
   }
}

void
ivk_record_indirect(struct ivk_cmd_buffer *cmd, VkBuffer buffer, VkDeviceSize offset,
                     VkBuffer count_buffer, VkDeviceSize count_offset,
                     uint32_t count, uint32_t stride, bool indexed)
{
   if (!count)
      return;
   VK_FROM_HANDLE(ivk_buffer, arguments, buffer);
   VK_FROM_HANDLE(ivk_buffer, counter, count_buffer);
   struct ir_draw_arguments draw = {
      .type = counter ? IR_DRAW_INDIRECT_COUNT : IR_DRAW_INDIRECT,
      .indexed = indexed, .argument_address = arguments->vk.device_address + offset,
      .argument_size = vk_buffer_range(&arguments->vk, offset, VK_WHOLE_SIZE),
      .count_address = counter ? counter->vk.device_address + count_offset : 0,
      .stride = stride ? stride : indexed ? 20 : 16, .max_draw_count = count,
   };
   ivk_record_draw(cmd, indexed, 0, 1, 0, 0, 0, 0, &draw);
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdBindTransformFeedbackBuffersEXT(VkCommandBuffer commandBuffer, uint32_t firstBinding,
                                       uint32_t bindingCount, const VkBuffer *pBuffers,
                                       const VkDeviceSize *pOffsets, const VkDeviceSize *pSizes)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   for (unsigned i = 0; i < bindingCount; i++) {
      VK_FROM_HANDLE(ivk_buffer, buffer, pBuffers[i]);
      unsigned b = firstBinding + i;
      cmd->xfb_buffers[b].address = buffer ? buffer->vk.device_address + pOffsets[i] : 0;
      cmd->xfb_buffers[b].size = buffer ? MIN2(buffer->vk.size - pOffsets[i],
         pSizes && pSizes[i] != VK_WHOLE_SIZE ? pSizes[i] : buffer->vk.size - pOffsets[i]) : 0;
   }
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdBeginTransformFeedbackEXT(VkCommandBuffer commandBuffer, uint32_t firstCounterBuffer,
                                 uint32_t counterBufferCount, const VkBuffer *pCounterBuffers,
                                 const VkDeviceSize *pCounterBufferOffsets)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   if (!ivk_cmd_buffer_ensure_xfb_counters(cmd))
      return;
   /* Initialize all buffers on the device timeline, including unlisted and
    * null counters. A command buffer can be submitted repeatedly. */
   struct ir_cmd zero = {.type = IR_CMD_FILL, .fill = {.dst = cmd->xfb_counters, .size = 32}};
   ivk_cmd_record(cmd, &zero);
   for (unsigned i = 0; i < counterBufferCount; i++) {
      VK_FROM_HANDLE(ivk_buffer, buffer, pCounterBuffers ? pCounterBuffers[i] : VK_NULL_HANDLE);
      if (!buffer) continue;
      struct ir_cmd copy = {.type = IR_CMD_COPY, .copy = {
         .src = buffer->vk.device_address + (pCounterBufferOffsets ? pCounterBufferOffsets[i] : 0),
         .dst = cmd->xfb_counters + (firstCounterBuffer + i) * 8ull, .size = 4}};
      ivk_cmd_record(cmd, &copy);
   }
   cmd->xfb_active = true;
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdEndTransformFeedbackEXT(VkCommandBuffer commandBuffer, uint32_t firstCounterBuffer,
                               uint32_t counterBufferCount, const VkBuffer *pCounterBuffers,
                               const VkDeviceSize *pCounterBufferOffsets)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   for (unsigned i = 0; i < counterBufferCount; i++) {
      VK_FROM_HANDLE(ivk_buffer, buffer, pCounterBuffers ? pCounterBuffers[i] : VK_NULL_HANDLE);
      if (!buffer) continue;
      struct ir_cmd copy = {.type = IR_CMD_COPY, .copy = {
         .dst = buffer->vk.device_address + (pCounterBufferOffsets ? pCounterBufferOffsets[i] : 0),
         .src = cmd->xfb_counters + (firstCounterBuffer + i) * 8ull, .size = 4}};
      ivk_cmd_record(cmd, &copy);
   }
   cmd->xfb_active = false;
}

VKAPI_ATTR void VKAPI_CALL
ivk_CmdDrawIndirectByteCountEXT(VkCommandBuffer commandBuffer, uint32_t instanceCount,
                               uint32_t firstInstance, VkBuffer counterBuffer,
                               VkDeviceSize counterBufferOffset, uint32_t counterOffset,
                               uint32_t vertexStride)
{
   VK_FROM_HANDLE(ivk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(ivk_buffer, buffer, counterBuffer);
   const struct ir_draw_arguments arguments = {
      .type = IR_DRAW_INDIRECT, .argument_address = buffer->vk.device_address + counterBufferOffset,
      .argument_size = 4, .max_draw_count = 1, .instance_count = instanceCount,
      .first_instance = firstInstance, .byte_count_offset = counterOffset,
      .byte_count_stride = vertexStride,
   };
   ivk_record_draw(cmd, false, 0, 1, 0, 0, 0, 0, &arguments);
}
