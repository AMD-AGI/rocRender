/* Native scene recorder. No frontend or separate execution pipeline. */
#include "instinct_batch.h"
#include "instinct_interop.h"
#include "ir_public.h"
#include "compiler/nir/nir_builder.h"
#include "frontend/winsys_handle.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "util/u_inlines.h"
#include "util/u_framebuffer.h"
#include "util/u_surface.h"
#include "util/u_sampler.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define API __attribute__((visibility("default")))
#define BATCH_CONTEXTS 8
struct instinct_batch {
   struct pipe_screen *screen;
   struct pipe_context *pipe[BATCH_CONTEXTS];
   void *vs[BATCH_CONTEXTS], *fs[BATCH_CONTEXTS], *elements[BATCH_CONTEXTS];
   void *blend[BATCH_CONTEXTS], *raster[BATCH_CONTEXTS], *dsa[BATCH_CONTEXTS], *sampler[BATCH_CONTEXTS];
   struct instinct_batch_texture *white;
};
struct instinct_batch_mesh {
   struct instinct_batch *batch;
   struct pipe_resource *vertices, *indices;
   uint32_t count, vertex_count;
};
struct instinct_batch_texture {
   struct instinct_batch *batch;
   struct pipe_resource *resource;
   struct pipe_sampler_view *view[BATCH_CONTEXTS];
};
struct instinct_batch_output {
   struct instinct_batch *batch;
   struct instinct_batch_layout layout;
   struct pipe_resource **color, **depth, **segmentation;
   struct instinct_batch_layout plane_layout[INSTINCT_BATCH_OUTPUT_KINDS];
};
struct instinct_batch_fence {
   struct instinct_batch *batch;
   struct pipe_fence_handle *fence;
};
/* Identical ir_batch_constant layout in both stages. Rows make transform arithmetic
 * explicit and reproducible by the matching GL shader. */
struct batch_uniforms {
   float mvp[4][4], normal[4][4], color[4], light[4], diffuse[4];
   uint32_t instance_id[4];
};

static nir_def *
ir_batch_constant(nir_builder *b, unsigned row)
{
   return nir_load_ubo(b, 4, 32, nir_imm_int(b, 0), nir_imm_int(b, row * 16),
                      .align_mul = 16, .range_base = row * 16, .range = 16);
}
static nir_variable *
ir_batch_io(nir_builder *b, nir_variable_mode mode, unsigned location, unsigned driver,
   const struct glsl_type *type)
{
   nir_variable *v = nir_variable_create(b->shader, mode, type, "batch_io");
   v->data.location = location;
   v->data.driver_location = driver;
   v->data.interpolation = INTERP_MODE_SMOOTH;
   return v;
}
static nir_shader *
ir_batch_shader(struct pipe_screen *screen, mesa_shader_stage stage)
{
   nir_builder b = nir_builder_init_simple_shader(stage, screen->nir_options[stage], "instinct native material");
   b.shader->info.num_ubos = 1;
   b.shader->info.first_ubo_is_default_ubo = true;
   if (stage == MESA_SHADER_VERTEX) {
      nir_variable *p = ir_batch_io(&b, nir_var_shader_in, VERT_ATTRIB_GENERIC0, 0, glsl_vector_type(GLSL_TYPE_FLOAT, 3));
      nir_variable *n = ir_batch_io(&b, nir_var_shader_in, VERT_ATTRIB_GENERIC1, 1, glsl_vector_type(GLSL_TYPE_FLOAT, 3));
      nir_variable *uv = ir_batch_io(&b, nir_var_shader_in, VERT_ATTRIB_GENERIC2, 2, glsl_vec2_type());
      nir_variable *c = ir_batch_io(&b, nir_var_shader_in, VERT_ATTRIB_GENERIC3, 3, glsl_vec4_type());
      nir_def *xyz = nir_load_var(&b, p);
      nir_def *pos = nir_vec4(&b, nir_channel(&b, xyz, 0), nir_channel(&b, xyz, 1), nir_channel(&b, xyz, 2), nir_imm_float(&b, 1));
      nir_def *normal = nir_load_var(&b, n);
      nir_def *clip[4], *transformed[3];
      for (unsigned i = 0; i < 4; i++)
         clip[i] = nir_fdot4(&b, pos, ir_batch_constant(&b, i));
      for (unsigned i = 0; i < 3; i++)
         transformed[i] = nir_fdot3(&b, normal, nir_trim_vector(&b, ir_batch_constant(&b, i + 4), 3));
      nir_store_var(&b, ir_batch_io(&b, nir_var_shader_out, VARYING_SLOT_POS, 0, glsl_vec4_type()), nir_vec(&b, clip, 4), 15);
      nir_store_var(&b, ir_batch_io(&b, nir_var_shader_out, VARYING_SLOT_VAR0, 1, glsl_vector_type(GLSL_TYPE_FLOAT, 3)), nir_vec(&b, transformed, 3), 7);
      nir_store_var(&b, ir_batch_io(&b, nir_var_shader_out, VARYING_SLOT_VAR1, 2, glsl_vec2_type()), nir_load_var(&b, uv), 3);
      nir_store_var(&b, ir_batch_io(&b, nir_var_shader_out, VARYING_SLOT_VAR2, 3, glsl_vec4_type()), nir_load_var(&b, c), 15);
   } else {
      nir_def *normal = nir_load_var(&b, ir_batch_io(&b, nir_var_shader_in, VARYING_SLOT_VAR0, 0, glsl_vector_type(GLSL_TYPE_FLOAT, 3)));
      nir_def *uv = nir_load_var(&b, ir_batch_io(&b, nir_var_shader_in, VARYING_SLOT_VAR1, 1, glsl_vec2_type()));
      nir_def *color = nir_load_var(&b, ir_batch_io(&b, nir_var_shader_in, VARYING_SLOT_VAR2, 2, glsl_vec4_type()));
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      b.shader->info.num_textures = 1;
      color = nir_fmul(&b, nir_fmul(&b, color, ir_batch_constant(&b, 8)), &tex->def);
      /* Zero normals produce ambient-only shading, not NaNs. */
      nir_def *len2 = nir_fmax(&b, nir_fdot3(&b, normal, normal), nir_imm_float(&b, 1e-30f));
      normal = nir_fmul(&b, normal, nir_frsq(&b, len2));
      nir_def *light = ir_batch_constant(&b, 9);
      nir_def *dot = nir_fmax(&b, nir_fdot3(&b, normal, nir_trim_vector(&b, light, 3)), nir_imm_float(&b, 0));
      nir_def *illum = nir_fadd(&b, nir_channel(&b, light, 3), nir_fmul(&b, dot, nir_channel(&b, ir_batch_constant(&b, 10), 0)));
      nir_def *out[4];
      for (unsigned i = 0; i < 3; i++)
         out[i] = nir_fmul(&b, nir_channel(&b, color, i), illum);
      out[3] = nir_channel(&b, color, 3);
      nir_store_var(&b, ir_batch_io(&b, nir_var_shader_out, FRAG_RESULT_DATA0, 0, glsl_vec4_type()), nir_vec(&b, out, 4), 15);
      nir_store_var(&b, ir_batch_io(&b, nir_var_shader_out, FRAG_RESULT_DATA1, 1, glsl_uint_type()),
                    nir_channel(&b, ir_batch_constant(&b, 11), 0), 1);
   }
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

API void
instinct_batch_texture_destroy(struct instinct_batch_texture *t)
{
   if (!t)
      return;
   for (unsigned i = 0; i < BATCH_CONTEXTS; i++)
      pipe_sampler_view_reference(&t->view[i], NULL);
   pipe_resource_reference(&t->resource, NULL);
   free(t);
}
API void
instinct_batch_mesh_destroy(struct instinct_batch_mesh *m)
{
   if (!m)
      return;
   pipe_resource_reference(&m->vertices, NULL);
   pipe_resource_reference(&m->indices, NULL);
   free(m);
}
API void
instinct_batch_destroy(struct instinct_batch *b)
{
   if (!b)
      return;
   instinct_batch_texture_destroy(b->white);
   for (unsigned i = 0; i < BATCH_CONTEXTS; i++) {
      struct pipe_context *p = b->pipe[i];
      if (!p)
         continue;
      p->bind_vs_state(p, NULL);
      p->bind_fs_state(p, NULL);
      if (b->vs[i])
         p->delete_vs_state(p, b->vs[i]);
      if (b->fs[i])
         p->delete_fs_state(p, b->fs[i]);
      if (b->elements[i])
         p->delete_vertex_elements_state(p, b->elements[i]);
      if (b->blend[i])
         p->delete_blend_state(p, b->blend[i]);
      if (b->raster[i])
         p->delete_rasterizer_state(p, b->raster[i]);
      if (b->dsa[i])
         p->delete_depth_stencil_alpha_state(p, b->dsa[i]);
      if (b->sampler[i])
         p->delete_sampler_state(p, b->sampler[i]);
      p->destroy(p);
   }
   if (b->screen)
      b->screen->destroy(b->screen);
   glsl_type_singleton_decref();
   free(b);
}
API struct instinct_batch *
instinct_batch_create(const struct instinct_batch_config *config)
{
   if (!config || config->version != INSTINCT_BATCH_VERSION ||
       config->size != sizeof(*config) ||
       config->vertex_size != sizeof(struct instinct_batch_vertex) ||
       config->material_size != sizeof(struct instinct_batch_material) ||
       config->instance_size != sizeof(struct instinct_batch_instance) ||
       config->scene_size != sizeof(struct instinct_batch_scene) ||
       config->camera_size != sizeof(struct instinct_batch_camera) ||
       config->layout_size != sizeof(struct instinct_batch_layout))
          return NULL;
   struct instinct_batch *b = calloc(1, sizeof(*b));
   if (!b)
      return NULL;
   glsl_type_singleton_init_or_ref();
   b->screen = instinct_create_screen(NULL);
   if (!b->screen)
      goto fail;
   for (unsigned i = 0; i < BATCH_CONTEXTS; i++) {
      struct pipe_context *p = b->pipe[i] = b->screen->context_create(b->screen, NULL, 0);
      if (!p)
         goto fail;
      struct pipe_shader_state s = {.type = PIPE_SHADER_IR_NIR};
      s.ir.nir = ir_batch_shader(b->screen, MESA_SHADER_VERTEX);
      b->vs[i] = p->create_vs_state(p, &s);
      if (!b->vs[i]) {
         ralloc_free(s.ir.nir);
         goto fail;
      }
      s.ir.nir = ir_batch_shader(b->screen, MESA_SHADER_FRAGMENT);
      b->fs[i] = p->create_fs_state(p, &s);
      if (!b->fs[i]) {
         ralloc_free(s.ir.nir);
         goto fail;
      }
      struct pipe_vertex_element elements[4] = {
         {.src_offset = 0, .src_format = PIPE_FORMAT_R32G32B32_FLOAT},
         {.src_offset = 12, .src_format = PIPE_FORMAT_R32G32B32_FLOAT},
         {.src_offset = 24, .src_format = PIPE_FORMAT_R32G32_FLOAT},
         {.src_offset = 32, .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT},
      };
      for (unsigned j = 0; j < 4; j++)
         elements[j].src_stride = sizeof(struct instinct_batch_vertex);
      b->elements[i] = p->create_vertex_elements_state(p, 4, elements);
      struct pipe_blend_state blend = {0};
      blend.rt[0].colormask = PIPE_MASK_RGBA;
      blend.rt[1].colormask = PIPE_MASK_R;
      blend.independent_blend_enable = true;
      struct pipe_rasterizer_state raster = {.front_ccw = true, .depth_clip_near = true,
         .depth_clip_far = true, .half_pixel_center = true, .bottom_edge_rule = true,
         .line_width = 1, .point_size = 1};
      struct pipe_depth_stencil_alpha_state dsa = {.depth_enabled = true, .depth_writemask = true, .depth_func = PIPE_FUNC_LESS};
      struct pipe_sampler_state sampler = {.wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE, .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .unnormalized_coords = false};
      b->blend[i] = p->create_blend_state(p, &blend);
      b->raster[i] = p->create_rasterizer_state(p, &raster);
      b->dsa[i] = p->create_depth_stencil_alpha_state(p, &dsa);
      b->sampler[i] = p->create_sampler_state(p, &sampler);
      if (!b->vs[i] || !b->fs[i] || !b->elements[i] || !b->blend[i] || !b->raster[i] || !b->dsa[i] || !b->sampler[i])
         goto fail;
      p->bind_vs_state(p, b->vs[i]);
      p->bind_fs_state(p, b->fs[i]);
      p->bind_vertex_elements_state(p, b->elements[i]);
      p->bind_blend_state(p, b->blend[i]);
      p->bind_rasterizer_state(p, b->raster[i]);
      p->bind_depth_stencil_alpha_state(p, b->dsa[i]);
      p->bind_sampler_states(p, MESA_SHADER_FRAGMENT, 0, 1, &b->sampler[i]);
   }
   const uint8_t white[4] = {255,255,255,255};
   b->white = instinct_batch_texture_create(b, 1, 1, white, 4);
   if (!b->white)
      goto fail;
   return b;
fail:
   instinct_batch_destroy(b);
   return NULL;
}
API struct instinct_batch_mesh *
instinct_batch_mesh_create(struct instinct_batch *b,
   const struct instinct_batch_vertex *vertices, uint32_t count, const uint32_t *indices, uint32_t index_count)
{
   if (!b || !vertices || !indices || !count || !index_count || index_count % 3 ||
       count > UINT32_MAX / sizeof(*vertices) || index_count > UINT32_MAX / 4)
          return NULL;
   for (unsigned i = 0; i < index_count; i++) if (indices[i] >= count)
      return NULL;
   struct instinct_batch_mesh *m = calloc(1, sizeof(*m));
   if (!m)
      return NULL;
   m->batch = b;
   m->count = index_count;
   m->vertex_count = count;
   m->vertices = pipe_buffer_create(b->screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, count * sizeof(*vertices));
   m->indices = pipe_buffer_create(b->screen, PIPE_BIND_INDEX_BUFFER, PIPE_USAGE_DEFAULT, index_count * 4);
   if (!m->vertices || !m->indices) {
      instinct_batch_mesh_destroy(m);
      return NULL;
   }
   struct pipe_resource *buffers[2] = {m->vertices, m->indices};
   const void *data[2] = {vertices, indices};
   const unsigned sizes[2] = {count * sizeof(*vertices), index_count * 4};
   for (unsigned i = 0; i < 2; i++) {
      struct pipe_transfer *transfer = NULL;
      void *map = pipe_buffer_map(b->pipe[0], buffers[i], PIPE_MAP_WRITE |
                                 PIPE_MAP_DISCARD_WHOLE_RESOURCE, &transfer);
      if (!map) {
         instinct_batch_mesh_destroy(m);
         return NULL;
      }
      memcpy(map, data[i], sizes[i]);
      pipe_buffer_unmap(b->pipe[0], transfer);
   }
   return m;
}
API struct instinct_batch_texture *
instinct_batch_texture_create(struct instinct_batch *b,
   uint32_t width, uint32_t height, const uint8_t *rgba, uint32_t stride)
{
   if (!b || !rgba || !width || !height || width > 4096 || height > 4096 || stride < width * 4)
      return NULL;
   struct instinct_batch_texture *t = calloc(1, sizeof(*t));
   if (!t)
      return NULL;
   t->batch = b;
   struct pipe_resource r = {.target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = width, .height0 = height, .depth0 = 1, .array_size = 1,
      .bind = PIPE_BIND_SAMPLER_VIEW, .usage = PIPE_USAGE_DEFAULT};
   t->resource = b->screen->resource_create(b->screen, &r);
   if (!t->resource)
      goto fail;
   struct pipe_box box = {.width = width, .height = height, .depth = 1};
   struct pipe_transfer *transfer = NULL;
   uint8_t *map = b->pipe[0]->texture_map(b->pipe[0], t->resource, 0,
      PIPE_MAP_WRITE | PIPE_MAP_DISCARD_WHOLE_RESOURCE, &box, &transfer);
   if (!map)
      goto fail;
   for (unsigned y = 0; y < height; y++)
      memcpy(map + (size_t)y * transfer->stride, rgba + (size_t)y * stride, width * 4);
   b->pipe[0]->texture_unmap(b->pipe[0], transfer);
   for (unsigned i = 0; i < BATCH_CONTEXTS; i++) {
      struct pipe_sampler_view v;
      u_sampler_view_default_template(&v, t->resource, r.format);
      t->view[i] = b->pipe[i]->create_sampler_view(b->pipe[i], t->resource, &v);
      if (!t->view[i])
         goto fail;
   }
   return t;
fail:
   instinct_batch_texture_destroy(t);
   return NULL;
}
API void
instinct_batch_output_destroy(struct instinct_batch_output *o)
{
   if (!o)
      return;
   for (unsigned i = 0; i < o->layout.planes; i++) {
      if (o->color)
         pipe_resource_reference(&o->color[i], NULL);
      if (o->depth)
         pipe_resource_reference(&o->depth[i], NULL);
      if (o->segmentation)
         pipe_resource_reference(&o->segmentation[i], NULL);
   }
   free(o->color);
   free(o->depth);
   free(o->segmentation);
   free(o);
}
static struct instinct_batch_output *
ir_batch_output_import(struct instinct_batch *b,
   int fd, const uint64_t offsets[INSTINCT_BATCH_OUTPUT_KINDS],
   uint32_t planes, uint32_t width, uint32_t height, bool typed)
{
   uint64_t offset = offsets[INSTINCT_BATCH_COLOR];
   if (!b || fd < 0 || offset % 64 || !planes || !width || !height || width > 4096 || height > 4096 ||
       !b->screen->resource_from_memobj)
          return NULL;
   uint32_t stride = (width * 4 + 63) & ~63u, layer = stride * height;
   if ((uint64_t)planes * layer > UINT64_MAX - offset)
      return NULL;
   struct instinct_batch_output *o = calloc(1, sizeof(*o));
   if (!o)
      return NULL;
   o->batch = b;
   o->layout = (struct instinct_batch_layout){offset, (uint64_t)planes * layer, planes, width, height, 4, stride, layer};
   o->color = calloc(planes, sizeof(*o->color));
   o->depth = calloc(planes, sizeof(*o->depth));
   if (typed)
      o->segmentation = calloc(planes, sizeof(*o->segmentation));
   if (!o->color || !o->depth || (typed && !o->segmentation))
      goto fail;
   struct winsys_handle handle = {.type = WINSYS_HANDLE_TYPE_FD, .handle = fd};
   struct pipe_memory_object *mem = b->screen->memobj_create_from_handle(b->screen, &handle, false);
   if (!mem)
      goto fail;
   struct pipe_resource r = {.target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = width, .height0 = height, .depth0 = 1, .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET, .usage = PIPE_USAGE_DEFAULT};
   for (unsigned i = 0; i < planes; i++) {
      o->color[i] = b->screen->resource_from_memobj(b->screen, &r, mem, offset + (uint64_t)i * layer);
      r.format = PIPE_FORMAT_Z32_FLOAT;
      r.bind = PIPE_BIND_DEPTH_STENCIL;
      o->depth[i] = typed ? b->screen->resource_from_memobj(b->screen, &r, mem,
         offsets[INSTINCT_BATCH_DEPTH] + (uint64_t)i * layer) :
         b->screen->resource_create(b->screen, &r);
      if (typed) {
         r.format = PIPE_FORMAT_R32_UINT;
         r.bind = PIPE_BIND_RENDER_TARGET;
         o->segmentation[i] = b->screen->resource_from_memobj(b->screen, &r, mem,
            offsets[INSTINCT_BATCH_SEGMENTATION] + (uint64_t)i * layer);
      }
      r.format = PIPE_FORMAT_R8G8B8A8_UNORM;
      r.bind = PIPE_BIND_RENDER_TARGET;
      if (!o->color[i] || !o->depth[i] || (typed && !o->segmentation[i]))
         break;
   }
   b->screen->memobj_destroy(b->screen, mem);
   for (unsigned i = 0; i < planes; i++) {
      if (!o->color[i] || !o->depth[i] || (typed && !o->segmentation[i]))
         goto fail;
   }
   for (unsigned kind = 0; kind < INSTINCT_BATCH_OUTPUT_KINDS; kind++) {
      o->plane_layout[kind] = o->layout;
      o->plane_layout[kind].allocation_offset = offsets[kind];
      o->plane_layout[kind].channels = kind == INSTINCT_BATCH_COLOR ? 4 : 1;
   }
   return o;
fail:
   instinct_batch_output_destroy(o);
   return NULL;
}
API struct instinct_batch_output *
instinct_batch_output_import(struct instinct_batch *b, int fd, uint64_t offset,
                             uint32_t planes, uint32_t width, uint32_t height)
{
   const uint64_t offsets[INSTINCT_BATCH_OUTPUT_KINDS] = {offset};
   return ir_batch_output_import(b, fd, offsets, planes, width, height, false);
}

API struct instinct_batch_output *
instinct_batch_output_import_planes(struct instinct_batch *b,
                                    const struct instinct_batch_output_desc *desc)
{
   if (!desc || desc->version != INSTINCT_BATCH_PLANES_VERSION ||
       desc->size != sizeof(*desc) || !desc->width || !desc->height ||
       desc->width > 4096 || desc->height > 4096 || !desc->planes)
      return NULL;
   uint64_t bytes = (uint64_t)((desc->width * 4 + 63) & ~63u) * desc->height * desc->planes;
   for (unsigned i = 0; i < INSTINCT_BATCH_OUTPUT_KINDS; i++) {
      if (desc->offsets[i] % 64 || bytes > UINT64_MAX - desc->offsets[i])
         return NULL;
      for (unsigned j = 0; j < i; j++) {
         if (desc->offsets[i] < desc->offsets[j] + bytes &&
             desc->offsets[j] < desc->offsets[i] + bytes)
            return NULL;
      }
   }
   return ir_batch_output_import(b, desc->fd, desc->offsets, desc->planes,
                                 desc->width, desc->height, true);
}

API int
instinct_batch_output_plane_layout(struct instinct_batch_output *out, uint32_t kind,
                                  struct instinct_batch_layout *layout)
{
   if (!out || !layout || kind >= INSTINCT_BATCH_OUTPUT_KINDS ||
       (kind != INSTINCT_BATCH_COLOR && !out->segmentation))
      return -1;
   *layout = out->plane_layout[kind];
   return 0;
}

API int
instinct_batch_output_layout(struct instinct_batch_output *o, struct instinct_batch_layout *l)
{
   if (!o || !l)
      return -1;
   *l = o->layout;
   return 0;
}
static bool
ir_batch_finite_matrix(const float *p, unsigned count)
{
   for (unsigned i = 0; i < count; i++) {
      if (!isfinite(p[i]))
         return false;
   }
   return true;
}
static void
ir_batch_uniforms(struct batch_uniforms *u, const struct instinct_batch_instance *in,
                     const struct instinct_batch_camera *camera)
{
   for (unsigned r = 0; r < 4; r++) {
      for (unsigned c = 0; c < 4; c++) {
         u->mvp[r][c] = 0;
         for (unsigned k = 0; k < 4; k++)
            u->mvp[r][c] += camera->view_projection[k * 4 + r] * in->model[c * 4 + k];
         u->normal[r][c] = in->normal[c * 4 + r];
      }
   }
   memcpy(u->color, in->material.color, sizeof(u->color));
   memcpy(u->light, in->material.direction, 3 * sizeof(float));
   u->light[3] = in->material.ambient;
   u->diffuse[0] = in->material.diffuse;
}
static int
ir_batch_render(struct instinct_batch *b, const struct instinct_batch_scene *scenes,
   uint32_t ns, const struct instinct_batch_camera *cameras, uint32_t nc,
   const uint32_t *const *ids, uint64_t camera_stride, struct instinct_batch_output *out,
   struct instinct_batch_fence **result)
{
   if (!b || !scenes || !cameras || !ns || !nc || !out || out->batch != b || !result ||
       (uint64_t)ns * nc != out->layout.planes)
      return -1;
   for (unsigned s = 0; s < (camera_stride ? ns : 1); s++) {
      for (unsigned c = 0; c < nc; c++) {
         const struct instinct_batch_camera *camera = &cameras[s * camera_stride + c];
         if (!ir_batch_finite_matrix(camera->view_projection, 16) ||
             !ir_batch_finite_matrix(camera->clear_color, 4))
            return -1;
      }
   }
   for (unsigned s = 0; s < ns; s++) {
      if (scenes[s].count && !scenes[s].instances)
         return -1;
      for (unsigned j = 0; j < scenes[s].count; j++) {
         const struct instinct_batch_instance *in = &scenes[s].instances[j];
         if (!in->mesh || in->mesh->batch != b || (in->material.texture && in->material.texture->batch != b) ||
             !ir_batch_finite_matrix(in->model, 16) || !ir_batch_finite_matrix(in->normal, 16) ||
             !ir_batch_finite_matrix(in->material.color, 4) || !ir_batch_finite_matrix(in->material.direction, 3) ||
             !isfinite(in->material.ambient) || !isfinite(in->material.diffuse))
            return -1;
      }
   }
   struct instinct_batch_fence *f = calloc(1, sizeof(*f));
   if (!f)
      return -1;
   f->batch = b;
   for (unsigned first = 0; first < out->layout.planes;) {
      unsigned count = MIN2(BATCH_CONTEXTS, out->layout.planes - first);
      for (unsigned i = 0; i < count; i++) {
         unsigned plane = first + i, s = plane / nc, c = plane % nc;
         const struct instinct_batch_camera *camera = &cameras[s * camera_stride + c];
         struct pipe_context *p = b->pipe[i];
         struct pipe_framebuffer_state fb = {.width = out->layout.width, .height = out->layout.height, .samples = 1, .layers = 1, .nr_cbufs = 1};
         fb.cbufs[0] = (struct pipe_surface){.texture = out->color[plane], .format = PIPE_FORMAT_R8G8B8A8_UNORM};
         fb.zsbuf = (struct pipe_surface){.texture = out->depth[plane], .format = PIPE_FORMAT_Z32_FLOAT};
         if (out->segmentation) {
            fb.nr_cbufs = 2;
            fb.cbufs[1] = (struct pipe_surface){.texture = out->segmentation[plane],
               .format = PIPE_FORMAT_R32_UINT};
         }
         p->set_framebuffer_state(p, &fb);
         struct pipe_viewport_state vp = {.scale = {fb.width / 2.f, fb.height / 2.f, .5f}, .translate = {fb.width / 2.f, fb.height / 2.f, .5f}};
         p->set_viewport_states(p, 0, 1, &vp);
         union pipe_color_union clear;
         memcpy(clear.f, camera->clear_color, sizeof(clear.f));
         p->clear(p, PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH, PIPE_MASK_RGBA, 0, NULL, &clear, 1, 0);
         if (out->segmentation) {
            union pipe_color_union zero = {0};
            p->clear(p, PIPE_CLEAR_COLOR1, PIPE_MASK_R << 4, 0, NULL, &zero, 1, 0);
         }
         for (unsigned j = 0; j < scenes[s].count; j++) {
            const struct instinct_batch_instance *in = &scenes[s].instances[j];
            struct batch_uniforms u = {0};
            ir_batch_uniforms(&u, in, camera);
            u.instance_id[0] = ids && ids[s] ? ids[s][j] : 0;
            struct pipe_constant_buffer cb = {.user_buffer = &u, .buffer_size = sizeof(u)};
            p->set_constant_buffer(p, MESA_SHADER_VERTEX, 0, &cb);
            p->set_constant_buffer(p, MESA_SHADER_FRAGMENT, 0, &cb);
            struct pipe_vertex_buffer vb = {.buffer.resource = in->mesh->vertices};
            p->set_vertex_buffers(p, 1, &vb);
            struct instinct_batch_texture *t = in->material.texture ? in->material.texture : b->white;
            p->set_sampler_views(p, MESA_SHADER_FRAGMENT, 0, 1, 0, &t->view[i]);
            struct pipe_draw_info info = {.mode = MESA_PRIM_TRIANGLES, .index_size = 4,
               .index.resource = in->mesh->indices, .instance_count = 1,
               .index_bounds_valid = true, .max_index = in->mesh->vertex_count - 1};
            struct pipe_draw_start_count_bias draw = {.count = in->mesh->count};
            p->draw_vbo(p, &info, 0, NULL, &draw, 1);
         }
         /* Constant user pointers are snapshotted by draw_vbo, not retained. */
         p->set_constant_buffer(p, MESA_SHADER_VERTEX, 0, NULL);
         p->set_constant_buffer(p, MESA_SHADER_FRAGMENT, 0, NULL);
      }
      /* First flush batches eligible pending peers; remaining flushes also
       * handle empty scenes / mixed variants / frames beyond bin-range limits.
       * The last event covers all chunks on this screen's ordered HIP stream. */
      for (unsigned i = 0; i < count; i++)
         b->pipe[i]->flush(b->pipe[i], &f->fence, 0);
      first += count;
   }
   *result = f;
   return 0;
}
API int
instinct_batch_render(struct instinct_batch *b, const struct instinct_batch_scene *scenes,
                      uint32_t ns, const struct instinct_batch_camera *cameras, uint32_t nc,
                      struct instinct_batch_output *out, struct instinct_batch_fence **result)
{
   return ir_batch_render(b, scenes, ns, cameras, nc, NULL, 0, out, result);
}

API int
instinct_batch_render_planes(struct instinct_batch *b, const struct instinct_batch_render_desc *desc,
                             struct instinct_batch_output *out, struct instinct_batch_fence **result)
{
   if (!desc || desc->version != INSTINCT_BATCH_PLANES_VERSION || desc->size != sizeof(*desc) ||
       !out || !out->segmentation)
      return -1;
   return ir_batch_render(b, desc->scenes, desc->scene_count, desc->cameras,
                          desc->camera_count, desc->instance_ids, 0, out, result);
}

API int
instinct_batch_render_grid(struct instinct_batch *b, const struct instinct_batch_camera_grid_desc *desc,
                           struct instinct_batch_output *out, struct instinct_batch_fence **result)
{
   if (!desc || desc->version != INSTINCT_BATCH_GRID_VERSION || desc->size != sizeof(*desc) ||
       !desc->scene_count || !desc->camera_count || desc->scene_stride < desc->camera_count ||
       !out || (desc->instance_ids && !out->segmentation))
      return -1;
   /* Validate element arithmetic before dereferencing any scene/camera pointer.
    * PTRDIFF_MAX also bounds C pointer arithmetic on the declared array. */
   uint64_t last_scene = desc->scene_count - 1;
   if (last_scene && desc->scene_stride > (UINT64_MAX - desc->camera_count) / last_scene)
      return -1;
   uint64_t required = last_scene * desc->scene_stride + desc->camera_count;
   if (required > desc->camera_elements || required > PTRDIFF_MAX / sizeof(*desc->cameras))
      return -1;
   return ir_batch_render(b, desc->scenes, desc->scene_count, desc->cameras,
                          desc->camera_count, desc->instance_ids, desc->scene_stride, out, result);
}

API int
instinct_batch_fence_wait(struct instinct_batch_fence *f, uint64_t timeout)
{
   return f && f->batch->screen->fence_finish(f->batch->screen, NULL, f->fence, timeout) ? 0 : -1;
}
API void
instinct_batch_fence_destroy(struct instinct_batch_fence *f)
{
   if (!f)
      return;
   f->batch->screen->fence_reference(f->batch->screen, &f->fence, NULL);
   free(f);
}
API int
instinct_batch_output_stream(struct instinct_batch_output *o, uint32_t operation, uint64_t stream, uint64_t runtime)
{
   if (!o || (operation != INSTINCT_INTEROP_ACQUIRE && operation != INSTINCT_INTEROP_RELEASE))
      return -1;
   struct instinct_interop req = {.version = INSTINCT_INTEROP_VERSION, .operation = operation,
      .stream = stream, .runtime = runtime, .status = -1};
   bool fd = false;
   /* Render explicitly flushed every recorder. All planes share one stream,
    * so one existing interop event bridge covers the entire submission. */
   o->batch->screen->interop_export_object(o->batch->screen, o->color[0], sizeof(req), &req, &fd);
   return req.status;
}
