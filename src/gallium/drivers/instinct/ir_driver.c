/*
 * Experimental HIP-backed Gallium driver.
 *
 * Unsupported shader, raster and resource state fails explicitly through
 * ir_reject() instead of rendering something wrong.  Clears are recorded and
 * replayed at flush time; draws run the generated vertex kernel and the fixed
 * raster kernel (ir_raster.hip) synchronously.
 */

#include "ir_public.h"
#include "instinct_interop.h"
#include "frontend/winsys_handle.h"
#include "ir_hip.h"
#include "ir_nir.h"
#include "ir_generic.h"
#include "ir_generic_header.h"
#include "poly/prim.h"
#include "ir_raster.h"
#include "ir_raster_header.h"
#include "ir_raster_source.h"
#include "ir_fragment_source.h"
#include "ir_setup_source.h"
#include "ir_epoch.h"
#include "ir_epoch_header.h"
#include "ir_bin.h"
#include "ir_bin_header.h"
#include "ir_bin_source.h"
#include "ir_texture.h"
#include "ir_texture_header.h"
#include "ir_texture_source.h"
#include "ir_memory_source.h"
#include "ir_format_source.h"
#include "ir_vertex.h"
#include "ir_vertex_header.h"
#include "ir_vertex_source.h"
#include "ir_geometry_source.h"
#include "ir_poly_tess_source.h"
#include "ir_tess_source.h"
#include "poly/geometry.h"
#include "poly/tessellator.h"
#include "poly/nir/poly_nir.h"

#include "compiler/nir/nir.h"
#include "compiler/glsl/gl_nir.h"
#include "nir/tgsi_to_nir.h"
#include "util/u_blitter.h"
#include "indices/u_indices.h"
#include "draw/draw_private.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "frontend/sw_winsys.h"
#include "util/format/u_format.h"
#include "util/macros.h"
#include "util/mesa-blake3.h"
#include "util/os_time.h"
#include "util/ralloc.h"
#include "util/simple_mtx.h"
#include "util/u_call_once.h"
#include "util/u_debug.h"
#include "util/u_dynarray.h"
#include "util/u_framebuffer.h"
#include "util/u_helpers.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/u_pack_color.h"
#include "util/u_prim.h"
#include "util/u_queue.h"
#include "util/u_screen.h"
#include "util/u_surface.h"
#include "util/u_transfer.h"
#include "util/u_transfer_helper.h"
#include "util/u_upload_mgr.h"

#include <inttypes.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define IR_MAX_SLOTS IR_RASTER_SLOTS

enum ir_stage {
   IR_STAGE_VERTEX,
   IR_STAGE_FRAGMENT,
   IR_STAGE_COMPUTE,
   IR_STAGE_GEOMETRY,
   IR_STAGE_TESS_CTRL,
   IR_STAGE_TESS_EVAL,
   IR_NUM_STAGES,
};

/* Admission counts include executing jobs, so util_queue_add_job never waits
 * for a queue slot. Refuse speculative work rather than resize the queue. */
#define IR_COMPILE_JOBS 16
#define IR_EPOCH_SCRATCH_BUDGET ((size_t)4 << 30)
#define IR_MODULE_CACHE_ENTRIES 32
#define IR_COMPILE_SOURCE_LIMIT (32 * 1024 * 1024)

struct ir_module_job {
   struct util_queue_fence fence;
   atomic_bool done;
   struct ir_hip *hip;
   char *source, *error;
   size_t bytes;
   struct ir_hip_module *module;
   unsigned char key[BLAKE3_OUT_LEN];
   uint64_t age;
};

struct ir_screen {
   struct pipe_screen base;
   struct sw_winsys *winsys;
   struct ir_hip *hip;
   simple_mtx_t *submit_mutex;
   struct util_queue shader_queue, compile_queue;
   atomic_uint shader_jobs;
   mtx_t compile_mutex;
   struct ir_module_job *modules[IR_MODULE_CACHE_ENTRIES];
   uint64_t compile_age;
   size_t compile_bytes;
   struct ir_hip_module *generic_module;
   char *blend_source;
};

struct ir_memory_object {
   struct pipe_memory_object base;
   struct pipe_reference reference;
   struct ir_hip_memory *memory;
   dev_t device;
   ino_t inode;
};

/* Device memory laid out as levels of (layers x rows x stride) bytes. */
struct ir_resource {
   struct pipe_resource base;
   void *device;
   /* Persistent buffers use coherent pinned host storage instead of HBM.
    * All kernels still access device; host is its stable CPU alias.
    */
   void *host;
   struct sw_displaytarget *displaytarget;
   unsigned display_stride;
   struct ir_memory_object *memory;
   uint64_t memory_offset;
   size_t size;
   size_t offset[PIPE_MAX_TEXTURE_LEVELS];
   unsigned stride[PIPE_MAX_TEXTURE_LEVELS];
   uint64_t layer[PIPE_MAX_TEXTURE_LEVELS];
};

struct ir_profile {
   bool enabled;
   const void *context;
   uint64_t id, draws, clears, dispatches, epochs, launches, upload_bytes, graph_launches, uploads;
   int64_t record_ns, submit_start, submit_ns, completion_ns, recycle_wait_ns;
   uint64_t indirect_batches;
   int64_t indirect_wait_ns;
};

/* Command storage and resource references are recycled only after completion. */
struct ir_frame {
   struct ir_profile profile;
   struct util_dynarray commands;
   struct util_dynarray clears;
   struct util_dynarray resources;
   struct util_dynarray upload;
   struct util_dynarray relocations;
   unsigned last_resources[IR_NUM_STAGES], last_generic_code[IR_NUM_STAGES];
   const struct ir_generic_shader *last_generic[IR_NUM_STAGES];
   void *host, *device, *scratch;
   size_t capacity, scratch_capacity, scratch_bytes;
   struct pipe_fence_handle *fence;
   struct ir_hip_module *module;
   unsigned char module_key[BLAKE3_OUT_LEN];
   struct ir_hip_graph *graph;
   unsigned char graph_key[BLAKE3_OUT_LEN];
   uint64_t graph_kernels;
   bool graph_seen;
};

struct ir_shader {
   atomic_uint refs;
   struct util_queue_fence emit_fence;
   atomic_bool emitted;
   bool emit_queued;
   char *emit_error;
   struct ir_screen *emit_screen;
   nir_shader *nir;
   char *source;
   struct ir_generic_shader *generic;
   char name[BLAKE3_HEX_LEN + 8];
   unsigned input_slot[IR_MAX_SLOTS];
   uint64_t inputs;
   struct ir_nir_resources resources;
   struct pipe_stream_output_info stream_output;
   unsigned output_slot[IR_MAX_SLOTS];
};

struct ir_elements {
   unsigned count;
   struct pipe_vertex_element element[PIPE_MAX_ATTRIBS];
};

/* A compiled vertex/fragment shader pair. */
struct ir_program {
   unsigned refs;
   struct ir_shader *vs;
   struct ir_shader *fs;
   struct ir_shader *gs, *tcs, *tes;
   struct ir_program *next;
};

struct ir_staging {
   void *data;
   size_t capacity;
   bool mapped;
   struct ir_hip_event *event;
   struct pipe_resource *resource;
   struct ir_staging *next;
};

struct ir_context {
   struct pipe_context base;
   unsigned view_index;
   struct blitter_context *blitter;
   bool robust;

   struct ir_shader *vs;
   struct ir_shader *fs, *cs, *gs, *tcs, *tes;
   float tess_outer[4], tess_inner[2];
   unsigned patch_vertices;
   struct pipe_shader_buffer buffers[IR_NUM_STAGES][IR_MAX_SHADER_BUFFERS];
   struct pipe_image_view images[IR_NUM_STAGES][IR_MAX_IMAGES];
   struct ir_elements *elements;

   struct pipe_vertex_buffer vb[PIPE_MAX_ATTRIBS];
   unsigned num_vb;
   struct pipe_constant_buffer cb[IR_NUM_STAGES][IR_MAX_CONST_BUFFERS];
   struct pipe_sampler_state samplers[IR_NUM_STAGES][IR_MAX_SAMPLERS];
   uint32_t sampler_mask[IR_NUM_STAGES];
   struct pipe_sampler_view *views[IR_NUM_STAGES][IR_MAX_SAMPLERS];

   struct pipe_viewport_state viewport[IR_MAX_VIEWPORTS];
   struct pipe_scissor_state scissor[IR_MAX_VIEWPORTS];
   struct pipe_rasterizer_state rasterizer;
   struct pipe_poly_stipple polygon_stipple;
   struct pipe_depth_stencil_alpha_state dsa;
   struct pipe_stencil_ref stencil_ref;
   unsigned sample_mask, min_samples;
   struct pipe_blend_state blend;
   struct pipe_blend_color blend_color;
   struct pipe_framebuffer_state fb;

   struct ir_program *programs;
   struct pipe_stream_output_target *so_targets[PIPE_MAX_SO_BUFFERS];
   unsigned num_so_targets;
   enum mesa_prim so_output_prim;
   struct pipe_resource *occlusion;
   unsigned active_occlusion;
   bool queries_enabled;
   unsigned active_primitive_queries;
   struct pipe_query *render_cond_query;
   bool render_cond_condition;
   enum pipe_render_cond_flag render_cond_mode;

   struct ir_frame frames[3];
   unsigned current_frame;
   bool profile_enabled, graph_enabled;
   uint64_t next_profile_id;
   struct ir_staging staging[3];
   struct ir_staging *extra_staging;
   unsigned next_staging;
   struct ir_context *next;
};

struct ir_transfer {
   struct pipe_transfer base;
   struct ir_staging *staging;
   void *data;
};

struct pipe_fence_handle {
   struct pipe_reference reference;
   struct ir_hip_event *event;
};

/* Offsets remain valid when the recording arena grows. */
struct ir_relocation {
   unsigned offset, target;
};

struct ir_draw {
   struct ir_program *program;
   struct ir_raster_state state;
   void *depth;
   unsigned vertex_state, indices, edge_masks, indirect, stream_output, viewports;
   unsigned ubos[IR_NUM_STAGES], resources[IR_NUM_STAGES];
   unsigned instances, input_vertices, input_primitives;
   bool restart;
   unsigned tess_input;
   float tess_outer[4], tess_inner[2];
   unsigned read_start, read_end;
   struct pipe_resource *color_resources[IR_MAX_RENDER_TARGETS], *depth_resource;
};

struct ir_compute {
   struct ir_shader *shader;
   unsigned block[3], grid[3];
   unsigned ubos, resources;
};

struct ir_command {
   bool draw, compute;
   union {
      struct ir_draw d;
      struct ir_compute cs;
      struct {
         struct ir_hip_clear_batch batch;
         unsigned offset;
      } clear;
   };
};

static inline struct ir_screen *
ir_screen(struct pipe_screen *pscreen)
{
   return (struct ir_screen *)pscreen;
}

static inline struct ir_context *
ir_context(struct pipe_context *pipe)
{
   return (struct ir_context *)pipe;
}

/* All recorders sharing a HIP owner share ordering and collection. The head
 * is protected by that owner's submission mutex, not by a screen lifetime.
 * Gallium callers keep each screen alive until its contexts are destroyed.
 */
static struct ir_context **
ir_context_list(struct ir_screen *screen)
{
   return ir_hip_context_list(screen->hip);
}

static inline struct ir_resource *
ir_resource(struct pipe_resource *pres)
{
   return (struct ir_resource *)pres;
}

static inline struct ir_transfer *
ir_transfer(struct pipe_transfer *ptrans)
{
   return (struct ir_transfer *)ptrans;
}

static inline struct ir_hip *
ir_device(struct pipe_context *pipe)
{
   return ir_screen(pipe->screen)->hip;
}

static NORETURN void
ir_reject(const char *what)
{
   fprintf(stderr, "instinct: %s is not implemented\n", what);
   abort();
}

/* Bytes per element; buffers are addressed in bytes. */
static unsigned
ir_bytes_per_element(const struct pipe_resource *pres)
{
   if (pres->target == PIPE_BUFFER)
      return 1;
   return util_format_get_blocksize(pres->format);
}

static size_t
ir_resource_offset(const struct ir_resource *res, unsigned level,
                   unsigned x, unsigned y, unsigned z)
{
   return res->offset[level] + (size_t)z * res->layer[level] +
          (size_t)y * res->stride[level] +
          (size_t)x * ir_bytes_per_element(&res->base) * MAX2(res->base.nr_samples, 1);
}

static enum ir_stage
ir_stage_index(mesa_shader_stage stage)
{
   return stage == MESA_SHADER_TESS_CTRL   ? IR_STAGE_TESS_CTRL
          : stage == MESA_SHADER_TESS_EVAL ? IR_STAGE_TESS_EVAL
          : stage == MESA_SHADER_COMPUTE   ? IR_STAGE_COMPUTE
          : stage == MESA_SHADER_GEOMETRY  ? IR_STAGE_GEOMETRY
          : stage == MESA_SHADER_FRAGMENT  ? IR_STAGE_FRAGMENT
                                           : IR_STAGE_VERTEX;
}

/*
 * Screen
 */

static const char *
ir_get_name(struct pipe_screen *pscreen)
{
   return "instinct (HIP gfx950, experimental)";
}

static const char *
ir_get_vendor(struct pipe_screen *pscreen)
{
   return "Mesa";
}

static const char *
ir_get_device_vendor(struct pipe_screen *pscreen)
{
   return "AMD";
}

static int
ir_get_screen_fd(struct pipe_screen *pscreen)
{
   return -1;
}

static bool
ir_vertex_format_supported(enum pipe_format format)
{
   if (format == PIPE_FORMAT_R11G11B10_FLOAT)
      return true;
   const struct util_format_description *desc = util_format_description(format);
   if (desc->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       desc->colorspace != UTIL_FORMAT_COLORSPACE_RGB ||
       !desc->block.bits || desc->block.bits > 256)
      return false;
   for (unsigned c = 0; c < 4; c++) {
      const struct util_format_channel_description *ch = &desc->channel[c];
      if (ch->type == UTIL_FORMAT_TYPE_VOID)
         continue;
      if (ch->size == 64 && ch->shift % 8 == 0 &&
          ch->type == UTIL_FORMAT_TYPE_FLOAT)
         continue;
      if (!ch->size || ch->size > 32 || ch->shift % 8 + ch->size > 32 ||
          (ch->type == UTIL_FORMAT_TYPE_FLOAT && ch->size != 16 && ch->size != 32) ||
          (ch->type != UTIL_FORMAT_TYPE_FLOAT &&
           ch->type != UTIL_FORMAT_TYPE_SIGNED &&
           ch->type != UTIL_FORMAT_TYPE_UNSIGNED))
         return false;
   }
   return true;
}

static unsigned
ir_buffer_texture_format(enum pipe_format format)
{
   const struct util_format_description *desc = util_format_description(format);
   if (desc->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       desc->colorspace != UTIL_FORMAT_COLORSPACE_RGB ||
       !desc->nr_channels || desc->nr_channels > 4)
      return 0;
   const struct util_format_channel_description *ch = &desc->channel[0];
   if ((ch->size != 8 && ch->size != 16 && ch->size != 32) ||
       desc->block.bits != ch->size * desc->nr_channels)
      return 0;
   unsigned type;
   if (ch->type == UTIL_FORMAT_TYPE_FLOAT && (ch->size == 16 || ch->size == 32))
      type = IR_TEXTURE_BUFFER_FLOAT;
   else if (ch->pure_integer && ch->type == UTIL_FORMAT_TYPE_UNSIGNED)
      type = IR_TEXTURE_BUFFER_UINT;
   else if (ch->pure_integer && ch->type == UTIL_FORMAT_TYPE_SIGNED)
      type = IR_TEXTURE_BUFFER_SINT;
   else if (ch->normalized && ch->type == UTIL_FORMAT_TYPE_UNSIGNED && ch->size <= 16)
      type = 0;
   else if (ch->normalized && ch->type == UTIL_FORMAT_TYPE_SIGNED && ch->size <= 16)
      type = IR_TEXTURE_BUFFER_SNORM;
   else
      return 0;
   for (unsigned c = 0; c < desc->nr_channels; c++) {
      const struct util_format_channel_description *other = &desc->channel[c];
      if (other->size != ch->size || other->type != ch->type ||
          other->pure_integer != ch->pure_integer || other->normalized != ch->normalized ||
          other->shift != c * ch->size)
         return 0;
   }
   return IR_TEXTURE_BUFFER | type | (desc->nr_channels << 4) | (ch->size / 8);
}

static unsigned
ir_integer_texture_format(enum pipe_format format)
{
   const struct util_format_description *desc = util_format_description(format);
   if (!util_format_is_pure_integer(format) || desc->nr_channels == 3)
      return 0;
   for (unsigned c = 0; c < desc->nr_channels; c++) {
      if (desc->swizzle[c] != c)
         return 0;
   }
   return ir_buffer_texture_format(format);
}

/* Image formats share texture decoding and packed/half/SNORM codecs. RGB9E5
 * is sampling-only, not a legal image load/store format.
 */
static unsigned
ir_image_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R11G11B10_FLOAT: return IR_FORMAT_R11G11B10F;
   case PIPE_FORMAT_R10G10B10A2_UNORM: return IR_FORMAT_RGB10A2;
   case PIPE_FORMAT_R10G10B10A2_UINT: return IR_FORMAT_RGB10A2UI;
   default: break;
   }
   const struct util_format_description *desc = util_format_description(format);
   if (desc->nr_channels != 1 && desc->nr_channels != 2 && desc->nr_channels != 4)
      return 0;
   for (unsigned c = 0; c < desc->nr_channels; c++) {
      if (desc->swizzle[c] != c)
         return 0;
   }
   return ir_buffer_texture_format(format);
}

static unsigned
ir_added_color_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R11G11B10_FLOAT: return IR_FORMAT_R11G11B10F;
   case PIPE_FORMAT_R9G9B9E5_FLOAT: return IR_FORMAT_RGB9E5;
   case PIPE_FORMAT_R10G10B10A2_UNORM: return IR_FORMAT_RGB10A2;
   case PIPE_FORMAT_R10G10B10A2_UINT: return IR_FORMAT_RGB10A2UI;
   case PIPE_FORMAT_R8_SNORM:
   case PIPE_FORMAT_R8G8_SNORM:
   case PIPE_FORMAT_R8G8B8A8_SNORM:
   case PIPE_FORMAT_R16_SNORM:
   case PIPE_FORMAT_R16G16_SNORM:
   case PIPE_FORMAT_R16G16B16A16_SNORM:
   case PIPE_FORMAT_R16G16B16A16_UNORM:
      return ir_buffer_texture_format(format);
   default: return 0;
   }
}

static bool
ir_is_format_supported(struct pipe_screen *pscreen, enum pipe_format format,
                       enum pipe_texture_target target, unsigned sample_count,
                       unsigned storage_sample_count, unsigned bindings)
{
   unsigned samples = MAX2(sample_count, 1);
   if (bindings & PIPE_BIND_DISPLAY_TARGET) {
      struct sw_winsys *winsys = ir_screen(pscreen)->winsys;
      if (!winsys || target != PIPE_TEXTURE_2D || samples != 1 ||
          !winsys->is_displaytarget_format_supported(winsys, bindings, format))
         return false;
      bindings &= ~PIPE_BIND_DISPLAY_TARGET;
   }
   if (bindings & PIPE_BIND_SHADER_IMAGE) {
      if (!ir_image_format(format))
         return false;
      bindings &= ~PIPE_BIND_SHADER_IMAGE;
   }
   if ((samples != 1 && samples != 2 && samples != 4 && samples != 8) ||
       (storage_sample_count && storage_sample_count != samples))
      return false;
   if (samples > 1 && target != PIPE_TEXTURE_2D && target != PIPE_TEXTURE_2D_ARRAY)
      return false;

   /* Mesa quantizes attachment-free sample counts through this sentinel. */
   if (format == PIPE_FORMAT_NONE)
      return target == PIPE_TEXTURE_2D && !(bindings & ~PIPE_BIND_RENDER_TARGET);

   if (target == PIPE_BUFFER)
      return (!(bindings & PIPE_BIND_VERTEX_BUFFER) || ir_vertex_format_supported(format)) &&
             (!(bindings & PIPE_BIND_SAMPLER_VIEW) || ir_buffer_texture_format(format));

   if (target != PIPE_TEXTURE_1D && target != PIPE_TEXTURE_2D &&
       target != PIPE_TEXTURE_3D && target != PIPE_TEXTURE_RECT &&
       target != PIPE_TEXTURE_2D_ARRAY && target != PIPE_TEXTURE_1D_ARRAY &&
       target != PIPE_TEXTURE_CUBE && target != PIPE_TEXTURE_CUBE_ARRAY)
      return false;

   if (format == PIPE_FORMAT_X24S8_UINT || format == PIPE_FORMAT_S8X24_UINT ||
       format == PIPE_FORMAT_X32_S8X24_UINT)
      return !(bindings & ~PIPE_BIND_SAMPLER_VIEW);

   if (ir_added_color_format(format)) {
      /* EXT_texture_shared_exponent defines texture storage, not color buffers. */
      unsigned allowed = PIPE_BIND_SAMPLER_VIEW;
      if (format != PIPE_FORMAT_R9G9B9E5_FLOAT)
         allowed |= PIPE_BIND_RENDER_TARGET;
      if (format != PIPE_FORMAT_R9G9B9E5_FLOAT && format != PIPE_FORMAT_R10G10B10A2_UINT)
         allowed |= PIPE_BIND_BLENDABLE;
      return !(bindings & ~allowed);
   }
   if (format == PIPE_FORMAT_R16G16B16X16_FLOAT)
      return !(bindings & ~PIPE_BIND_SAMPLER_VIEW);
   if (ir_integer_texture_format(format))
      return !(bindings & ~(PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET));

   switch (format) {
   case PIPE_FORMAT_R8_UNORM:
   case PIPE_FORMAT_R8G8_UNORM:
   case PIPE_FORMAT_R16_UNORM:
   case PIPE_FORMAT_R16G16_UNORM:
   case PIPE_FORMAT_R16_FLOAT:
   case PIPE_FORMAT_R16G16_FLOAT:
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_R32G32_FLOAT:
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
   case PIPE_FORMAT_R8G8B8A8_SRGB:
   case PIPE_FORMAT_R8G8B8X8_SRGB:
   case PIPE_FORMAT_B8G8R8A8_SRGB:
   case PIPE_FORMAT_B8G8R8X8_SRGB:
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R8G8B8X8_UNORM:
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_B8G8R8X8_UNORM:
   case PIPE_FORMAT_B5G6R5_UNORM:
   case PIPE_FORMAT_B4G4R4A4_UNORM:
   case PIPE_FORMAT_B5G5R5A1_UNORM:
   case PIPE_FORMAT_Z16_UNORM:
   case PIPE_FORMAT_Z24_UNORM_S8_UINT:
   case PIPE_FORMAT_Z24X8_UNORM:
   case PIPE_FORMAT_Z32_FLOAT:
   case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
   case PIPE_FORMAT_S8_UINT:
      return true;
   default:
      return false;
   }
}

static struct pipe_resource *
ir_resource_layout(struct pipe_screen *pscreen,
                   const struct pipe_resource *templ)
{
   struct ir_resource *res;
   unsigned bpp;
   uint64_t size = 0;

   if ((templ->nr_samples > 1 && templ->last_level) ||
       templ->last_level >= PIPE_MAX_TEXTURE_LEVELS ||
       (templ->target != PIPE_BUFFER &&
        !ir_is_format_supported(pscreen, templ->format, templ->target,
                                templ->nr_samples, templ->nr_storage_samples,
                                templ->bind)))
      return NULL;

   res = CALLOC_STRUCT(ir_resource);
   if (!res)
      return NULL;

   res->base = *templ;
   res->base.screen = pscreen;
   if (res->base.nr_samples > 1 && !res->base.nr_storage_samples)
      res->base.nr_storage_samples = res->base.nr_samples;
   pipe_reference_init(&res->base.reference, 1);

   bpp = ir_bytes_per_element(templ) * MAX2(templ->nr_samples, 1);
   for (unsigned l = 0; l <= templ->last_level; l++) {
      uint64_t stride = align64((uint64_t)u_minify(templ->width0, l) * bpp, 64);
      uint64_t layer = stride * MAX2(1, u_minify(templ->height0, l));
      uint64_t layers = MAX2(templ->array_size, u_minify(templ->depth0, l));

      /* Row strides are 32-bit; layers and total allocations are 64-bit. */
      if (stride > UINT32_MAX)
         goto fail;

      res->offset[l] = size;
      res->stride[l] = stride;
      res->layer[l] = layer;
      if (layers && layer > (SIZE_MAX - size) / layers)
         goto fail;
      size += layer * layers;
   }
   res->size = size;

   return &res->base;

fail:
   FREE(res);
   return NULL;
}

/* Proxy texture checks use the identical checked layout as real allocation,
 * rather than Mesa's conservative generic per-texture memory ceiling.
 */
static bool
ir_can_create_resource(struct pipe_screen *pscreen,
                       const struct pipe_resource *templ)
{
   struct pipe_resource proxy = *templ;
   /* Mesa checks requested MSAA counts here before st_texture_storage rounds
    * them to supported physical counts. Keep ordinary 0/1-sample templates
    * unchanged; the bound also avoids overflow when rounding arbitrary input.
    */
   if (proxy.nr_samples > 1 && proxy.nr_samples <= 8 &&
       proxy.nr_storage_samples == proxy.nr_samples) {
      proxy.nr_samples = util_next_power_of_two(proxy.nr_samples);
      proxy.nr_storage_samples = proxy.nr_samples;
   }
   struct pipe_resource *resource = ir_resource_layout(pscreen, &proxy);
   if (!resource)
      return false;
   FREE(ir_resource(resource));
   return true;
}

static struct pipe_resource *
ir_resource_create(struct pipe_screen *pscreen, const struct pipe_resource *templ)
{
   if (ir_hip_device_reset(ir_screen(pscreen)->hip))
      return NULL;
   struct pipe_resource *pres = ir_resource_layout(pscreen, templ);
   if (!pres)
      return NULL;
   struct ir_resource *res = ir_resource(pres);
   struct sw_winsys *winsys = ir_screen(pscreen)->winsys;
   if (templ->bind & PIPE_BIND_DISPLAY_TARGET) {
      if (!winsys || templ->target != PIPE_TEXTURE_2D || templ->last_level ||
          templ->array_size > 1 || MAX2(templ->nr_samples, 1) > 1) {
         FREE(res);
         return NULL;
      }
      res->displaytarget = winsys->displaytarget_create(
         winsys, templ->bind, templ->format, templ->width0, templ->height0,
         64, NULL, &res->display_stride);
      if (!res->displaytarget) {
         FREE(res);
         return NULL;
      }
   }
   if (templ->flags & (PIPE_RESOURCE_FLAG_MAP_PERSISTENT |
                       PIPE_RESOURCE_FLAG_MAP_COHERENT)) {
      if (templ->target != PIPE_BUFFER ||
          !(templ->flags & PIPE_RESOURCE_FLAG_MAP_PERSISTENT)) {
         if (res->displaytarget)
            winsys->displaytarget_destroy(winsys, res->displaytarget);
         FREE(res);
         return NULL;
      }
      res->host = ir_hip_alloc_coherent(ir_screen(pscreen)->hip, res->size,
                                         &res->device);
      unsigned alignment = MAX2(pscreen->caps.min_map_buffer_alignment, 1);
      if (res->host && (uintptr_t)res->host % alignment) {
         ir_hip_free_pinned_complete(ir_screen(pscreen)->hip, res->host);
         res->host = res->device = NULL;
      }
   } else {
      res->device = ir_hip_alloc(ir_screen(pscreen)->hip, res->size);
   }
   if (!res->device) {
      if (res->displaytarget)
         winsys->displaytarget_destroy(winsys, res->displaytarget);
      FREE(res);
      return NULL;
   }
   return pres;
}

static struct pipe_memory_object *
ir_memobj_create(struct pipe_screen *pscreen, struct winsys_handle *handle,
                 bool dedicated)
{
   struct stat st;
   if (handle->type != WINSYS_HANDLE_TYPE_FD || fstat(handle->handle, &st))
      return NULL;
   struct ir_memory_object *memory = CALLOC_STRUCT(ir_memory_object);
   if (!memory)
      return NULL;
   memory->memory = ir_hip_memory_import(ir_screen(pscreen)->hip, handle->handle);
   if (!memory->memory) {
      FREE(memory);
      return NULL;
   }
   memory->device = st.st_dev;
   memory->inode = st.st_ino;
   pipe_reference_init(&memory->reference, 1);
   return &memory->base;
}

static void
ir_memobj_destroy(struct pipe_screen *pscreen, struct pipe_memory_object *object)
{
   struct ir_memory_object *memory = (struct ir_memory_object *)object;
   if (memory && pipe_reference(&memory->reference, NULL)) {
      ir_hip_memory_destroy(memory->memory);
      FREE(memory);
   }
}

static struct pipe_resource *
ir_resource_from_memobj(struct pipe_screen *pscreen,
                        const struct pipe_resource *templ,
                        struct pipe_memory_object *object, uint64_t offset)
{
   /* HIP VMM imports are device-only. Never substitute a host allocation:
    * that would break both the external owner and overlapping import aliases.
    * EXT_memory_object buffer storage has no persistent/coherent map flags.
    */
   if (ir_hip_device_reset(ir_screen(pscreen)->hip) || !object || offset % 64 ||
       (templ->flags & (PIPE_RESOURCE_FLAG_MAP_PERSISTENT |
                        PIPE_RESOURCE_FLAG_MAP_COHERENT)))
      return NULL;
   struct ir_memory_object *memory = (struct ir_memory_object *)object;
   struct pipe_resource copy = *templ;
   /* All driver textures are linear, including the optimal-tiling choice. */
   copy.bind &= ~PIPE_BIND_LINEAR;
   struct pipe_resource *pres = ir_resource_layout(pscreen, &copy);
   if (!pres)
      return NULL;
   struct ir_resource *res = ir_resource(pres);
   size_t size;
   void *address = ir_hip_memory_address(memory->memory, &size);
   if (!address || offset > size || res->size > size - offset) {
      FREE(res);
      return NULL;
   }
   res->base.bind = templ->bind;
   res->memory = memory;
   res->memory_offset = offset;
   res->device = (uint8_t *)address + offset;
   pipe_reference(NULL, &memory->reference);
   return pres;
}

static bool
ir_resource_alias(struct pipe_resource *a, struct pipe_resource *b)
{
   if (a == b)
      return a != NULL;
   if (!a || !b)
      return false;
   const struct ir_resource *x = ir_resource(a), *y = ir_resource(b);
   return x->memory && y->memory &&
          x->memory->device == y->memory->device &&
          x->memory->inode == y->memory->inode &&
          x->memory_offset < y->memory_offset + y->size &&
          y->memory_offset < x->memory_offset + x->size;
}

static void
ir_get_device_uuid(struct pipe_screen *pscreen, char *uuid)
{
   ir_hip_device_uuid(ir_screen(pscreen)->hip, uuid);
}

static void
ir_get_driver_uuid(struct pipe_screen *pscreen, char *uuid)
{
   static const char id[PIPE_UUID_SIZE] = "instinct-hip-v1";
   memcpy(uuid, id, sizeof(id));
}

static void
ir_resource_destroy(struct pipe_screen *pscreen, struct pipe_resource *pres)
{
   struct ir_resource *res = ir_resource(pres);

   if (res->displaytarget) {
      struct sw_winsys *winsys = ir_screen(pscreen)->winsys;
      winsys->displaytarget_destroy(winsys, res->displaytarget);
   }
   if (res->memory)
      ir_memobj_destroy(pscreen, &res->memory->base);
   else if (res->host)
      ir_hip_free_pinned(ir_screen(pscreen)->hip, res->host);
   else
      ir_hip_free(ir_screen(pscreen)->hip, res->device);
   FREE(res);
}

static void
ir_fence_reference(struct pipe_screen *pscreen,
                   struct pipe_fence_handle **ptr,
                   struct pipe_fence_handle *fence)
{
   struct pipe_fence_handle *old = *ptr;

   if (pipe_reference(old ? &old->reference : NULL,
                      fence ? &fence->reference : NULL)) {
      ir_hip_event_destroy(old->event);
      FREE(old);
   }
   *ptr = fence;
}

static bool
ir_context_device_lost(struct ir_context *ctx)
{
   return ir_hip_device_reset(ir_screen(ctx->base.screen)->hip);
}

static void
ir_check_frame(struct ir_frame *frame)
{
   if (frame->fence && ir_hip_event_ready(frame->fence->event)) {
      uint32_t error;
      memcpy(&error, frame->host, sizeof(error));
      if (error)
         ir_reject("asynchronous raster failure");
      if (frame->profile.enabled && !frame->profile.completion_ns)
         frame->profile.completion_ns =
            os_time_get_nano() - frame->profile.submit_start;
   }
}

/* Caller holds the screen lock, so no upload/status storage can be recycled. */
static void
ir_check_completed(struct ir_screen *screen)
{
   for (struct ir_context *ctx = *ir_context_list(screen); ctx; ctx = ctx->next) {
      for (unsigned i = 0; i < ARRAY_SIZE(ctx->frames); i++)
         if (!ir_hip_device_reset(screen->hip))
            ir_check_frame(&ctx->frames[i]);
   }
}

static bool
ir_fence_finish(struct pipe_screen *pscreen, struct pipe_context *ctx,
                struct pipe_fence_handle *fence, uint64_t timeout)
{
   if (ir_hip_device_reset(ir_screen(pscreen)->hip))
      return false;
   if (fence && !ir_hip_event_wait(fence->event, timeout))
      return false;
   struct ir_screen *screen = ir_screen(pscreen);
   simple_mtx_lock(screen->submit_mutex);
   ir_check_completed(screen);
   simple_mtx_unlock(screen->submit_mutex);
   return true;
}

static void
ir_flush_frontbuffer(struct pipe_screen *pscreen, struct pipe_context *pipe,
                     struct pipe_resource *pres, unsigned level, unsigned layer,
                     void *winsys_drawable_handle, unsigned nboxes,
                     struct pipe_box *sub_box)
{
   if (pipe)
      pipe->flush(pipe, NULL, 0);
   struct ir_screen *screen = ir_screen(pscreen);
   simple_mtx_lock(screen->submit_mutex);
   if (!ir_hip_synchronize(screen->hip) && !ir_hip_device_reset(screen->hip))
      ir_reject("frontbuffer completion");
   ir_check_completed(screen);
   /* HIP remains the renderer. Mesa's software winsys owns the presentation
    * staging and window-system upload; preserve its layout and damage boxes.
    */
   struct ir_resource *res = ir_resource(pres);
   struct sw_winsys *winsys = screen->winsys;
   bool presented = false;
   if (res->displaytarget && !ir_hip_device_reset(screen->hip)) {
      if (level || layer)
         ir_reject("displaytarget level/layer");
      void *map = winsys->displaytarget_map(winsys, res->displaytarget, PIPE_MAP_WRITE);
      if (!map)
         ir_reject("displaytarget mapping");
      unsigned bytes = util_format_get_stride(pres->format, pres->width0);
      unsigned rows = util_format_get_nblocksy(pres->format, pres->height0);
      bool copied = ir_hip_copy2d_d2h_async(screen->hip, map, res->display_stride,
                                            res->device, res->stride[0], bytes, rows) &&
                    ir_hip_synchronize(screen->hip);
      winsys->displaytarget_unmap(winsys, res->displaytarget);
      if (!copied && !ir_hip_device_reset(screen->hip))
         ir_reject("displaytarget readback");
      presented = copied;
   }
   simple_mtx_unlock(screen->submit_mutex);
   if (presented)
      winsys->displaytarget_display(winsys, res->displaytarget,
                                   winsys_drawable_handle, nboxes, sub_box);
}

static void ir_compile_destroy(struct ir_screen *screen);

static void
ir_screen_destroy(struct pipe_screen *pscreen)
{
   u_transfer_helper_destroy(pscreen->transfer_helper);
   ir_compile_destroy(ir_screen(pscreen));
   free(ir_screen(pscreen)->blend_source);
   ir_hip_destroy(ir_screen(pscreen)->hip);
   FREE(pscreen);
}

/*
 * Flush and clears
 */

static void
ir_program_release(struct ir_program *program);

static unsigned
ir_frame_alloc(struct ir_frame *frame, const void *data, size_t bytes);

/* Immutable per-draw tables repeat across consecutive draws; share the
 * previous upload when the bytes are identical. Never used for storage that
 * the host or device writes after allocation. */
static unsigned
ir_frame_alloc_shared(struct ir_frame *frame, unsigned *last, const void *data, size_t bytes)
{
   if (*last && *last + bytes <= frame->upload.size &&
       !memcmp((const uint8_t *)frame->upload.data + *last, data, bytes))
      return *last;
   *last = ir_frame_alloc(frame, data, bytes);
   return *last;
}

static unsigned
ir_frame_alloc(struct ir_frame *frame, const void *data, size_t bytes)
{
   size_t offset = align64(frame->upload.size, 16);
   if (offset > UINT_MAX || bytes > UINT_MAX - offset)
      ir_reject("frame upload size");
   void *p = util_dynarray_resize_bytes(&frame->upload, offset + bytes, 1);
   if (!p)
      ir_reject("frame upload allocation");
   p = (uint8_t *)frame->upload.data + offset;
   if (data)
      memcpy(p, data, bytes);
   else
      memset(p, 0, bytes);
   return offset;
}

static void
ir_frame_relocate(struct ir_frame *frame, unsigned offset, unsigned target)
{
   struct ir_relocation *rel =
      util_dynarray_grow(&frame->relocations, struct ir_relocation, 1);
   if (!rel)
      ir_reject("frame relocation allocation");
   *rel = (struct ir_relocation){offset, target};
}

static void
ir_frame_reference(struct ir_frame *frame, struct pipe_resource *resource)
{
   if (!resource)
      return;
   struct pipe_resource **ref =
      util_dynarray_grow(&frame->resources, struct pipe_resource *, 1);
   if (!ref)
      ir_reject("frame resource allocation");
   *ref = NULL;
   pipe_resource_reference(ref, resource);
}

static void ir_shader_release(struct ir_shader *shader);

static void
ir_frame_recycle(struct pipe_screen *screen, struct ir_frame *frame)
{
   if (frame->fence) {
      bool lost = ir_hip_device_reset(ir_screen(screen)->hip);
      int64_t start = frame->profile.enabled ? os_time_get_nano() : 0;
      if (!lost && !ir_hip_event_wait(frame->fence->event, OS_TIMEOUT_INFINITE) &&
          !ir_hip_device_reset(ir_screen(screen)->hip))
         ir_reject("frame completion failure");
      if (frame->profile.enabled)
         frame->profile.recycle_wait_ns = os_time_get_nano() - start;
      if (!ir_hip_device_reset(ir_screen(screen)->hip))
         ir_check_frame(frame);
      if (frame->profile.enabled) {
         const struct ir_profile *p = &frame->profile;
         /* Host observation includes queueing and delayed polling, not GPU time.
          * IDs are per context; output is emitted once when a slot is retired.
          */
         fprintf(stderr, "instinct profile context=%p frame=%" PRIu64
                 " draws=%" PRIu64 " clears=%" PRIu64 " dispatches=%" PRIu64 " commands=%" PRIu64
                 " epochs=%" PRIu64 " launches=%" PRIu64 " graph_launches=%" PRIu64
                 " uploads=%" PRIu64 " upload_bytes=%" PRIu64 " status_reads=1 status_bytes=4"
                 " record_snapshot_cpu_ns=%" PRId64 " submit_cpu_ns=%" PRId64
                 " completion_observed_ns=%" PRId64 " recycle_wait_cpu_ns=%" PRId64
                 " indirect_batches=%" PRIu64 " indirect_control_wait_ns=%" PRId64 "\n",
                 p->context, p->id, p->draws, p->clears, p->dispatches,
                 p->draws + p->clears + p->dispatches,
                 p->epochs, p->launches, p->graph_launches, p->uploads, p->upload_bytes, p->record_ns, p->submit_ns,
                 p->completion_ns, p->recycle_wait_ns, p->indirect_batches, p->indirect_wait_ns);
      }
      ir_fence_reference(screen, &frame->fence, NULL);
   }
   util_dynarray_foreach(&frame->commands, struct ir_command, cmd) {
      if (cmd->draw)
         ir_program_release(cmd->d.program);
      else if (cmd->compute)
         ir_shader_release(cmd->cs.shader);
   }
   util_dynarray_foreach(&frame->resources, struct pipe_resource *, res)
      pipe_resource_reference(res, NULL);
   util_dynarray_clear(&frame->resources);
   util_dynarray_clear(&frame->commands);
   util_dynarray_clear(&frame->clears);
   util_dynarray_clear(&frame->upload);
   memset(frame->last_resources, 0, sizeof(frame->last_resources));
   memset(frame->last_generic, 0, sizeof(frame->last_generic));
   util_dynarray_clear(&frame->relocations);
   frame->scratch_bytes = 256;
   frame->profile = (struct ir_profile){0};
}

static struct ir_frame *
ir_recording_frame(struct ir_context *ctx)
{
   struct ir_frame *frame = &ctx->frames[ctx->current_frame];
   if (frame->fence)
      ir_frame_recycle(ctx->base.screen, frame);
   if (!frame->upload.size) {
      frame->profile.enabled = ctx->profile_enabled;
      frame->profile.context = ctx;
      ir_frame_alloc(frame, NULL, 16);
      frame->scratch_bytes = 256;
   }
   return frame;
}

static void
ir_finish_clears(struct ir_frame *frame)
{
   unsigned count =
      util_dynarray_num_elements(&frame->clears, struct ir_hip_clear_cmd);
   if (!count)
      return;
   struct ir_command *cmd =
      util_dynarray_grow(&frame->commands, struct ir_command, 1);
   if (!cmd)
      ir_reject("clear record allocation");
   *cmd = (struct ir_command){0};
   cmd->clear.offset = ir_frame_alloc(
      frame, NULL, (size_t)count * 2 * sizeof(struct ir_hip_clear_record));
   struct ir_hip_clear_record *records =
      (void *)((uint8_t *)frame->upload.data + cmd->clear.offset);
   if (!ir_hip_pack_clears(frame->clears.data, count, records, &cmd->clear.batch))
      ir_reject("clear packing");
   util_dynarray_clear(&frame->clears);
}

struct ir_epoch {
   struct ir_draw *target;
   struct ir_command *clear, *compute;
   unsigned commands, vertex_work, geometry_work, tess_work, tess_groups,
       setup_work, planes;
   unsigned vertex_groups, geometry_groups, setup_groups, primitives, command_count;
   unsigned continuation_chunks;
   bool tess_patch_group;
   bool restart, line_stipple;
   unsigned indirect;
   size_t primitive_offset, bin_offsets[7], bin_strides[7];
   unsigned bin_ranges;
   struct ir_bins bins;
};

static void
ir_frame_graph_discard(struct ir_frame *frame)
{
   ir_hip_graph_destroy_complete(frame->graph);
   frame->graph = NULL;
   frame->graph_seen = false;
}

/* Kernel arguments copied by capture must match exactly. Device arena contents
 * (uniforms, vertices and immutable commands) are freshly uploaded on each run.
 */
static void
ir_frame_graph_key(struct ir_frame *frame, struct util_dynarray *epochs,
                   unsigned char key[BLAKE3_OUT_LEN])
{
   blake3_hasher hash;
   _mesa_blake3_init(&hash);
   _mesa_blake3_update(&hash, frame->module_key, sizeof(frame->module_key));
   _mesa_blake3_update(&hash, &frame->device, sizeof(frame->device));
   _mesa_blake3_update(&hash, &frame->scratch, sizeof(frame->scratch));
   util_dynarray_foreach(epochs, struct ir_epoch, epoch) {
      struct ir_epoch shape = *epoch;
      shape.target = NULL;
      shape.clear = NULL;
      shape.compute = NULL;
      _mesa_blake3_update(&hash, &shape, sizeof(shape));
      bool clear = epoch->clear != NULL;
      _mesa_blake3_update(&hash, &clear, sizeof(clear));
      bool compute = epoch->compute != NULL;
      _mesa_blake3_update(&hash, &compute, sizeof(compute));
      if (compute) {
         const struct ir_compute *cs = &epoch->compute->cs;
         _mesa_blake3_update(&hash, cs->shader->name, strlen(cs->shader->name) + 1);
         _mesa_blake3_update(&hash, cs->grid, sizeof(cs->grid));
         _mesa_blake3_update(&hash, cs->block, sizeof(cs->block));
         _mesa_blake3_update(&hash, &cs->shader->resources.shared_size,
                             sizeof(cs->shader->resources.shared_size));
         _mesa_blake3_update(&hash, &cs->ubos, sizeof(cs->ubos));
         _mesa_blake3_update(&hash, &cs->resources, sizeof(cs->resources));
      } else if (clear) {
         _mesa_blake3_update(&hash, &epoch->clear->clear, sizeof(epoch->clear->clear));
      } else {
         bool stream_output = epoch->target->stream_output != 0;
         _mesa_blake3_update(&hash, &stream_output, sizeof(stream_output));
         _mesa_blake3_update(&hash, &epoch->target->depth, sizeof(epoch->target->depth));
         _mesa_blake3_update(&hash, &epoch->target->state, sizeof(epoch->target->state));
      }
   }
   _mesa_blake3_final(&hash, key);
}

static void
ir_source_append(struct util_dynarray *source, const char *text)
{
   size_t bytes = strlen(text);
   void *dst = util_dynarray_grow_bytes(source, bytes, 1);
   if (!dst)
      ir_reject("frame module source allocation");
   memcpy(dst, text, bytes);
}

static int
ir_variant_compare(const void *a, const void *b)
{
   return strcmp((*(struct ir_shader *const *)a)->name,
                 (*(struct ir_shader *const *)b)->name);
}

static unsigned
ir_variant_id(struct util_dynarray *variants, struct ir_shader *shader)
{
   unsigned n = util_dynarray_num_elements(variants, struct ir_shader *);
   for (unsigned i = 0; i < n; i++) {
      struct ir_shader *v = *util_dynarray_element(variants, struct ir_shader *, i);
      if (!strcmp(v->name, shader->name))
         return i;
   }
   ir_reject("missing frame variant");
}

static char *
ir_module_source(struct ir_screen *screen, struct util_dynarray *variants,
                 size_t *bytes, const char *generic)
{
   struct util_dynarray source = UTIL_DYNARRAY_INIT;
   unsigned count = util_dynarray_num_elements(variants, struct ir_shader *);
   ir_source_append(&source, ir_raster_header);
   ir_source_append(&source, ir_epoch_header);
   ir_source_append(&source, ir_bin_header);
   ir_source_append(&source, ir_texture_header);
   ir_source_append(&source, ir_generic_header);
   ir_source_append(&source, ir_vertex_header);
   ir_source_append(&source, ir_format_source);
   ir_source_append(&source, ir_texture_source);
   ir_source_append(&source, ir_memory_source);
   ir_source_append(&source, ir_poly_tess_source);
   ir_source_append(&source, ir_fragment_source);
   util_dynarray_foreach(variants, struct ir_shader *, v)
      ir_source_append(&source, (*v)->source);
   if (generic)
      ir_source_append(&source, generic);
   ir_source_append(&source, screen->blend_source);
   for (unsigned stage = 0; stage < 2; stage++) {
      ir_source_append(&source, stage ?
         "\n__device__ __forceinline__ bool ir_run_fs(" :
         "\n__device__ bool ir_run_vs(");
      if (stage) {
         ir_source_append(&source,
            "unsigned variant, const float4 *vertices, const ir_primitive &primitive, "
            "const ir_raster_state &state, const ir_setup_triangle &triangle, float3 weight, float4 centroid, float4 fragcoord, bool front, "
            "float4 *color, float4 &secondary, float &depth, ir_sample_info sample, unsigned &sample_mask, ");
      } else {
         ir_source_append(&source,
            "unsigned variant, const float4 *input, float4 *output, ");
      }
      ir_source_append(&source,
         "const unsigned char *const *ubos, const ir_shader_resources *resources, "
         "ir_draw_id ids, bool helper) { switch (variant) {\n");
      if (generic) {
         if (!stage) {
            ir_source_append(&source, "default: return ir_generic_eval(input, output, ubos, resources, ids, helper); } }\n");
         } else {
            ir_source_append(&source,
               "default: { float4 input[64] = {}, output[64] = {};\n"
               "const ir_generic_shader *shader = (const ir_generic_shader*)resources->generic_shader;\n");
            for (unsigned slot = 0; slot < IR_MAX_SLOTS; slot++) {
               if (slot == VARYING_SLOT_POS || slot == VARYING_SLOT_FACE) continue;
               char call[256];
               if (slot == VARYING_SLOT_VIEWPORT)
                  snprintf(call, sizeof(call), "if (shader->inputs & (1ull << %u)) input[%u].x = __uint_as_float(primitive.viewport);\n", slot, slot);
               else
                  snprintf(call, sizeof(call), "if (shader->inputs & (1ull << %u)) input[%u] = ir_fragment_input<%u>(vertices, primitive, state, triangle, weight, fragcoord, centroid);\n", slot, slot, slot);
               ir_source_append(&source, call);
            }
            char call[512];
            snprintf(call, sizeof(call),
               "input[%u] = fragcoord; input[%u].x = __uint_as_float(front ? ~0u : 0u);\n"
               "input[%u] = ir_fragment_input<%u>(vertices, primitive, state, triangle, weight, fragcoord, centroid);\n"
               "bool keep = ir_generic_eval(input, output, ubos, resources, ids, helper, sample);\n"
               "if (shader->sample_mask && state.multisample && state.sample_count > 1) sample_mask &= __float_as_uint(output[%u].x);\n",
               VARYING_SLOT_POS, VARYING_SLOT_FACE, VARYING_SLOT_PNTC, VARYING_SLOT_PNTC, FRAG_RESULT_SAMPLE_MASK);
            ir_source_append(&source, call);
            for (unsigned rt = 0; rt < IR_MAX_RENDER_TARGETS; rt++) {
               snprintf(call, sizeof(call), "color[%u] = output[shader->broadcast ? %u : %u];\n", rt, FRAG_RESULT_COLOR, FRAG_RESULT_DATA0 + rt);
               ir_source_append(&source, call);
            }
            snprintf(call, sizeof(call), "secondary = output[%u]; depth = output[%u].x; return keep; } } }\n", FRAG_RESULT_DUAL_SRC_BLEND, FRAG_RESULT_DEPTH);
            ir_source_append(&source, call);
         }
         continue;
      }
      for (unsigned i = 0; i < count; i++) {
         struct ir_shader *v = *util_dynarray_element(variants, struct ir_shader *, i);
         if (v->nir->info.stage != (stage ? MESA_SHADER_FRAGMENT : MESA_SHADER_VERTEX))
            continue;
         char call[512];
         if (!stage) {
            snprintf(call, sizeof(call),
                     "case %u: return %s(input, output, ubos, resources, ids, helper);\n",
                     i, v->name);
            ir_source_append(&source, call);
            continue;
         }
         snprintf(call, sizeof(call),
                  "case %u: { float4 input[64] = {}, output[64] = {};\n"
                  "ir_fragment_interp interp = {vertices, &primitive, &triangle, &state, fragcoord, centroid};\n", i);
         ir_source_append(&source, call);
         for (unsigned slot = 0; slot < IR_MAX_SLOTS; slot++) {
            if (!(v->inputs & BITFIELD64_BIT(slot)) ||
                slot == VARYING_SLOT_POS || slot == VARYING_SLOT_FACE)
               continue;
            if (slot == VARYING_SLOT_PRIMITIVE_ID)
               snprintf(call, sizeof(call), "input[%u].x = __uint_as_float(primitive.primitive_id);\n", slot);
            else if (slot == VARYING_SLOT_VIEWPORT)
               snprintf(call, sizeof(call), "input[%u].x = __uint_as_float(primitive.viewport);\n", slot);
            else
               snprintf(call, sizeof(call),
                        "input[%u] = ir_fragment_input<%u>(vertices, primitive, "
                        "state, triangle, weight, fragcoord, centroid);\n", slot, slot);
            ir_source_append(&source, call);
         }
         snprintf(call, sizeof(call),
                  "input[%u] = fragcoord; input[%u].x = __uint_as_float(front ? ~0u : 0u);\n"
                  "input[%u] = ir_fragment_input<%u>(vertices, primitive, state, triangle, weight, fragcoord, centroid);\n"
                  "bool keep = %s(input, output, ubos, resources, ids, helper, sample, &interp);\n",
                  VARYING_SLOT_POS, VARYING_SLOT_FACE,
                  VARYING_SLOT_PNTC, VARYING_SLOT_PNTC, v->name);
         ir_source_append(&source, call);
         if (v->nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK)) {
            snprintf(call, sizeof(call), "if (state.multisample && state.sample_count > 1) sample_mask &= __float_as_uint(output[%u].x);\n",
                     FRAG_RESULT_SAMPLE_MASK);
            ir_source_append(&source, call);
         }
         bool broadcast = v->nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_COLOR);
         for (unsigned rt = 0; rt < IR_MAX_RENDER_TARGETS; rt++) {
            snprintf(call, sizeof(call), "color[%u] = output[%u];\n", rt,
                     broadcast ? FRAG_RESULT_COLOR : FRAG_RESULT_DATA0 + rt);
            ir_source_append(&source, call);
         }
         snprintf(call, sizeof(call), "secondary = output[%u]; depth = output[%u].x; return keep; }\n",
                  FRAG_RESULT_DUAL_SRC_BLEND, FRAG_RESULT_DEPTH);
         ir_source_append(&source, call);
      }
      ir_source_append(&source, "default: return false; } }\n");
   }
   ir_source_append(&source,
      "\n__device__ bool ir_run_gs(unsigned variant, const float4 *input, float4 *output, "
      "const unsigned char *const *ubos, const ir_shader_resources *resources, "
      "ir_draw_id ids, bool helper, float4 *emitted, unsigned *indices, unsigned *streams, "
      "unsigned primitive_id, unsigned invocation_id, bool flatshade_first, const unsigned *input_indices) { switch (variant) {\n");
   if (generic)
      ir_source_append(&source, "default: return ir_generic_eval(input, output, ubos, resources, ids, helper, ir_sample_info{}, emitted, indices, streams, primitive_id, invocation_id, flatshade_first, input_indices); } }\n");
   for (unsigned i = 0; i < count; i++) {
      struct ir_shader *v = *util_dynarray_element(variants, struct ir_shader *, i);
      if (v->nir->info.stage != MESA_SHADER_GEOMETRY)
         continue;
      char call[512];
      snprintf(call, sizeof(call),
               "case %u: return %s(input, output, ubos, resources, ids, helper, "
               "emitted, indices, streams, primitive_id, invocation_id, flatshade_first, input_indices);\n", i, v->name);
      ir_source_append(&source, call);
   }
   if (!generic)
      ir_source_append(&source, "default: return false; } }\n");
   for (unsigned stage = 0; stage < 2; stage++) {
      ir_source_append(&source, stage ? "__device__ bool ir_run_tes("
                                      : "__device__ bool ir_run_tcs(");
      ir_source_append(&source,
         "unsigned variant, const float4 *input, float4 *output, "
         "const unsigned char *const *ubos, const ir_shader_resources *resources, "
         "ir_draw_id ids, bool helper, const poly_tess_params *tp, "
         "const poly_vertex_params *vp, unsigned id, unsigned patch_base) { switch (variant) {\n");
      for (unsigned i = 0; i < count; i++) {
         struct ir_shader *v =
             *util_dynarray_element(variants, struct ir_shader *, i);
         if (v->nir->info.stage !=
             (stage ? MESA_SHADER_TESS_EVAL : MESA_SHADER_TESS_CTRL))
            continue;
         char call[512];
         snprintf(call, sizeof(call),
                  "case %u: return "
                  "%s(input, output, ubos, resources, ids, helper, tp, vp, id, patch_base);\n",
                  i, v->name);
         ir_source_append(&source, call);
      }
      if (generic)
         ir_source_append(&source, stage ?
            "default: return ir_generic_eval(input,output,ubos,resources,ids,helper,ir_sample_info{},nullptr,nullptr,nullptr,0,0,false,nullptr,uint3{},uint3{},tp,vp,0,patch_base,id); } }\n" :
            "default: return ir_generic_eval(input,output,ubos,resources,ids,helper,ir_sample_info{},nullptr,nullptr,nullptr,0,0,false,nullptr,uint3{},uint3{},tp,vp,id,patch_base,0); } }\n");
      else
         ir_source_append(&source, "default: return false; } }\n");
   }
   ir_source_append(&source, ir_tess_source);
   ir_source_append(&source, ir_vertex_source);
   ir_source_append(&source, ir_geometry_source);
   ir_source_append(&source, ir_setup_source);
   ir_source_append(&source, ir_bin_source);
   ir_source_append(&source, ir_raster_source);
   char *zero = util_dynarray_grow(&source, char, 1);
   if (!zero)
      ir_reject("frame source terminator");
   *zero = 0;
   *bytes = source.size;
   return source.data;
}

static void
ir_module_job_execute(void *data, void *gdata, int index)
{
   struct ir_module_job *job = data;
   /* ir_hip_compile selects the HIP device on this worker thread. */
   job->module = ir_hip_compile(job->hip, job->source, &job->error);
   atomic_store_explicit(&job->done, true, memory_order_release);
}

static void
ir_module_job_destroy(struct ir_module_job *job)
{
   util_queue_fence_wait(&job->fence);
   ir_hip_module_destroy_complete(job->module);
   ir_hip_release(job->hip);
   util_queue_fence_destroy(&job->fence);
   free(job->source);
   free(job->error);
   free(job);
}

/* Cache holds one module reference, each frame another. A frame drops its
 * reference only after completion and graph destruction, even on eviction. */
static struct ir_hip_module *
ir_module_get(struct ir_screen *screen, struct util_dynarray *variants,
              const unsigned char key[BLAKE3_OUT_LEN], bool wait)
{
   struct ir_hip_module *module = NULL;
   if (wait)
      mtx_lock(&screen->compile_mutex);
   else if (mtx_trylock(&screen->compile_mutex) != thrd_success)
      return NULL;
   struct ir_module_job *job = NULL;
   bool debug = debug_get_bool_option("INSTINCT_COMPILE_DEBUG", false);
   unsigned empty = IR_MODULE_CACHE_ENTRIES, victim = IR_MODULE_CACHE_ENTRIES;
   unsigned pending = 0;
   uint64_t oldest = UINT64_MAX;
   for (unsigned i = 0; i < IR_MODULE_CACHE_ENTRIES; i++) {
      struct ir_module_job *entry = screen->modules[i];
      if (!entry) {
         if (empty == IR_MODULE_CACHE_ENTRIES)
            empty = i;
         continue;
      }
      bool done = atomic_load_explicit(&entry->done, memory_order_acquire);
      pending += !done;
      if (!memcmp(entry->key, key, BLAKE3_OUT_LEN))
         job = entry;
      /* Signalled is needed too: execute publishes before queue signals fence. */
      if (done && util_queue_fence_is_signalled(&entry->fence) && entry->age < oldest) {
         oldest = entry->age;
         victim = i;
      }
   }
   unsigned slot = empty < IR_MODULE_CACHE_ENTRIES ? empty : victim;
   if (!job && slot < IR_MODULE_CACHE_ENTRIES && pending < IR_COMPILE_JOBS &&
       util_queue_is_initialized(&screen->compile_queue)) {
      size_t bytes;
      char *source = ir_module_source(screen, variants, &bytes, NULL);
      bool evict[IR_MODULE_CACHE_ENTRIES] = {false};
      size_t retained = screen->compile_bytes;
      if (screen->modules[slot]) {
         evict[slot] = true;
         retained -= screen->modules[slot]->bytes;
      }
      /* Empty slots do not guarantee byte capacity. Plan enough completed LRU
       * victims before changing the cache; executing jobs are never evicted. */
      while (bytes <= IR_COMPILE_SOURCE_LIMIT &&
             retained > IR_COMPILE_SOURCE_LIMIT - bytes) {
         unsigned next = IR_MODULE_CACHE_ENTRIES;
         uint64_t age = UINT64_MAX;
         for (unsigned i = 0; i < IR_MODULE_CACHE_ENTRIES; i++) {
            struct ir_module_job *entry = screen->modules[i];
            if (entry && !evict[i] && entry->age < age &&
                atomic_load_explicit(&entry->done, memory_order_acquire) &&
                util_queue_fence_is_signalled(&entry->fence)) {
               next = i;
               age = entry->age;
            }
         }
         if (next == IR_MODULE_CACHE_ENTRIES)
            break;
         evict[next] = true;
         retained -= screen->modules[next]->bytes;
      }
      if (bytes <= IR_COMPILE_SOURCE_LIMIT &&
          retained <= IR_COMPILE_SOURCE_LIMIT - bytes) {
         job = calloc(1, sizeof(*job));
         if (job) {
            for (unsigned i = 0; i < IR_MODULE_CACHE_ENTRIES; i++) {
               if (evict[i]) {
                  struct ir_module_job *old = screen->modules[i];
                  screen->compile_bytes -= old->bytes;
                  screen->modules[i] = NULL;
                  ir_module_job_destroy(old);
               }
            }
            util_queue_fence_init(&job->fence);
            atomic_init(&job->done, false);
            job->source = source;
            job->bytes = bytes;
            job->hip = screen->hip;
            ir_hip_reference(job->hip);
            memcpy(job->key, key, BLAKE3_OUT_LEN);
            screen->modules[slot] = job;
            screen->compile_bytes += bytes;
            if (debug)
               fprintf(stderr, "instinct compile: queued %s %zu bytes\n", wait ? "demand" : "prewarm", bytes);
            util_queue_add_job(&screen->compile_queue, job, &job->fence,
                               ir_module_job_execute, NULL, bytes);
         }
      }
      if (!job)
         free(source);
   }
   if (job) {
      job->age = ++screen->compile_age;
      if (wait || atomic_load_explicit(&job->done, memory_order_acquire)) {
         if (debug)
            fprintf(stderr, "instinct compile: demand %s\n",
                    atomic_load_explicit(&job->done, memory_order_acquire) ? "ready" : "wait");
         /* Non-admitted shaders retain exact specialized demand compilation. */
         if (wait)
            util_queue_fence_wait(&job->fence);
         atomic_load_explicit(&job->done, memory_order_acquire);
         module = job->module;
         if (!module) {
            fprintf(stderr, "instinct frame module: %s\n",
                    job->error ? job->error : "unknown failure");
            if (!ir_hip_device_reset(screen->hip))
               ir_reject("frame module compilation");
         }
         if (module)
            ir_hip_module_reference(module);
      }
   }
   mtx_unlock(&screen->compile_mutex);
   if (wait && !module) {
      if (debug)
         fprintf(stderr, "instinct compile: synchronous admission fallback\n");
      /* Admission failure is not a rendering fallback. Compile the real source. */
      size_t bytes;
      char *source = ir_module_source(screen, variants, &bytes, NULL), *error = NULL;
      module = ir_hip_compile(screen->hip, source, &error);
      free(source);
      if (!module) {
         fprintf(stderr, "instinct frame module: %s\n", error ? error : "unknown failure");
         free(error);
         if (!ir_hip_device_reset(screen->hip))
            ir_reject("frame module compilation");
      }
   }
   return module;
}

static void ir_shader_release(struct ir_shader *shader);

struct ir_prewarm_job {
   struct ir_screen *screen;
   struct ir_shader *shaders[3];
};

/* Canonical aggregate identity is shared by prewarm, demand and batch
 * screening. Screening never admits a compile job or touches module ownership.
 */
static void
ir_variants_key(struct util_dynarray *variants, unsigned char key[BLAKE3_OUT_LEN])
{
   unsigned n = util_dynarray_num_elements(variants, struct ir_shader *);
   qsort(variants->data, n, sizeof(struct ir_shader *), ir_variant_compare);
   unsigned count = 0;
   for (unsigned i = 0; i < n; i++) {
      struct ir_shader *v = *util_dynarray_element(variants, struct ir_shader *, i);
      if (!count || strcmp(v->name,
            (*util_dynarray_element(variants, struct ir_shader *, count - 1))->name))
         *util_dynarray_element(variants, struct ir_shader *, count++) = v;
   }
   variants->size = count * sizeof(struct ir_shader *);
   blake3_hasher hash;
   _mesa_blake3_init(&hash);
   util_dynarray_foreach(variants, struct ir_shader *, v)
      _mesa_blake3_update(&hash, (*v)->name, strlen((*v)->name) + 1);
   _mesa_blake3_final(&hash, key);
}

static void
ir_prewarm_execute(void *data, void *gdata, int index)
{
   struct ir_prewarm_job *job = data;
   struct util_dynarray variants = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < ARRAY_SIZE(job->shaders); i++) {
      if (!job->shaders[i])
         continue;
      if (!atomic_load_explicit(&job->shaders[i]->emitted, memory_order_acquire)) {
         util_dynarray_fini(&variants);
         return;
      }
      if (!job->shaders[i]->source) {
         util_dynarray_fini(&variants);
         return;
      }
      util_dynarray_append(&variants, job->shaders[i]);
   }
   unsigned char key[BLAKE3_OUT_LEN];
   ir_variants_key(&variants, key);
   ir_hip_module_destroy_complete(ir_module_get(job->screen, &variants, key, false));
   util_dynarray_fini(&variants);
}

static void
ir_prewarm_cleanup(void *data, void *gdata, int index)
{
   struct ir_prewarm_job *job = data;
   for (unsigned i = 0; i < ARRAY_SIZE(job->shaders); i++)
      if (job->shaders[i])
         ir_shader_release(job->shaders[i]);
   atomic_fetch_sub(&job->screen->shader_jobs, 1);
   free(job);
}

/* Enqueue only immutable shader references, never the mutable context. The
 * single emission worker processes creation before subsequent bind prewarm. */
static void
ir_prewarm(struct ir_context *ctx, bool compute)
{
   struct ir_shader *shaders[] = {compute ? ctx->cs : ctx->vs,
                                  compute ? NULL : ctx->fs,
                                  compute ? NULL : ctx->gs};
   if (!shaders[0] || (!compute && !shaders[1]))
      return;
   struct ir_screen *screen = ir_screen(ctx->base.screen);
   unsigned pending = atomic_load(&screen->shader_jobs);
   while (pending < IR_COMPILE_JOBS && util_queue_is_initialized(&screen->shader_queue)) {
      if (atomic_compare_exchange_weak(&screen->shader_jobs, &pending, pending + 1)) {
         struct ir_prewarm_job *job = calloc(1, sizeof(*job));
         if (!job) {
            atomic_fetch_sub(&screen->shader_jobs, 1);
            return;
         }
         job->screen = screen;
         for (unsigned i = 0; i < ARRAY_SIZE(shaders); i++) {
            job->shaders[i] = shaders[i];
            if (shaders[i])
               atomic_fetch_add(&shaders[i]->refs, 1);
         }
         util_queue_add_job(&screen->shader_queue, job, NULL,
                            ir_prewarm_execute, ir_prewarm_cleanup, sizeof(*job));
         return;
      }
   }
}

static void
ir_compile_destroy(struct ir_screen *screen)
{
   if (util_queue_is_initialized(&screen->shader_queue)) {
      util_queue_finish(&screen->shader_queue);
      util_queue_destroy(&screen->shader_queue);
   }
   if (util_queue_is_initialized(&screen->compile_queue)) {
      util_queue_finish(&screen->compile_queue);
      util_queue_destroy(&screen->compile_queue);
   }
   for (unsigned i = 0; i < IR_MODULE_CACHE_ENTRIES; i++)
      if (screen->modules[i])
         ir_module_job_destroy(screen->modules[i]);
   ir_hip_module_destroy_complete(screen->generic_module);
   mtx_destroy(&screen->compile_mutex);
}

static void
ir_frame_variants(struct ir_frame *frame, struct util_dynarray *variants,
                  unsigned char key[BLAKE3_OUT_LEN])
{
   util_dynarray_foreach(&frame->commands, struct ir_command, cmd) {
      if (!cmd->draw && !cmd->compute)
         continue;
      struct ir_shader *shaders[5] = {0};
      if (cmd->compute) {
         shaders[0] = cmd->cs.shader;
      } else {
         shaders[0] = cmd->d.program->vs;
         shaders[1] = cmd->d.program->fs;
         shaders[2] = cmd->d.program->gs;
         shaders[3] = cmd->d.program->tcs;
         shaders[4] = cmd->d.program->tes;
      }
      for (unsigned s = 0; s < ARRAY_SIZE(shaders); s++) {
         if (!shaders[s])
            continue;
         struct ir_shader **v = util_dynarray_grow(variants, struct ir_shader *, 1);
         if (!v)
            ir_reject("frame variants");
         *v = shaders[s];
      }
   }
   ir_variants_key(variants, key);
}

static void
ir_frame_module(struct ir_context *ctx, struct ir_frame *frame,
                struct util_dynarray *variants)
{
   unsigned char key[BLAKE3_OUT_LEN];
   ir_frame_variants(frame, variants, key);
   if (!variants->size)
      return;
   if (frame->module && frame->module != ir_screen(ctx->base.screen)->generic_module &&
       !memcmp(key, frame->module_key, sizeof(key)))
      return;

   struct ir_screen *screen = ir_screen(ctx->base.screen);
   bool admitted = screen->generic_module != NULL;
   util_dynarray_foreach(variants, struct ir_shader *, v)
      admitted &= (*v)->generic != NULL;
   if (admitted) {
      util_dynarray_foreach(&frame->commands, struct ir_command, cmd) {
         if (!cmd->compute)
            continue;
         const struct ir_compute *cs = &cmd->cs;
         unsigned threads = cs->block[0] * cs->block[1] * cs->block[2];
         if (!ir_hip_kernel_admitted(screen->generic_module, "kernel_ir_generic_cs",
                                     threads, cs->shader->resources.shared_size)) {
            /* Keep the workgroup dimensions intact and demand the existing
             * shader-specific HIP/NIR module when the evaluator cannot fit.
             */
            admitted = false;
            break;
         }
      }
   }
   struct ir_hip_module *module = ir_module_get(screen, variants, key, !admitted);
   if (!module && admitted) {
      module = screen->generic_module;
      ir_hip_module_reference(module);
      if (debug_get_bool_option("INSTINCT_COMPILE_DEBUG", false))
         fprintf(stderr, "instinct compile: generic cold-demand execution\n");
   }
   ir_frame_graph_discard(frame);
   ir_hip_module_destroy_complete(frame->module);
   frame->module = module;
   memcpy(frame->module_key, key, sizeof(key));
}

static bool
ir_epoch_target_equal(const struct ir_draw *a, const struct ir_draw *b)
{
   if (a->depth != b->depth || a->state.width != b->state.width ||
       a->state.height != b->state.height || a->state.nr_cbufs != b->state.nr_cbufs ||
       a->state.sample_count != b->state.sample_count ||
       a->state.depth_format != b->state.depth_format ||
       a->state.depth_stride != b->state.depth_stride ||
       a->state.layers != b->state.layers || a->state.layered != b->state.layered ||
       a->state.depth_layers != b->state.depth_layers ||
       a->state.depth_layer_stride != b->state.depth_layer_stride ||
       a->state.stencil_bytes != b->state.stencil_bytes)
      return false;
   for (unsigned rt = 0; rt < a->state.nr_cbufs; rt++) {
      const struct ir_color_state *x = &a->state.cbufs[rt], *y = &b->state.cbufs[rt];
      if (x->address != y->address || x->stride != y->stride ||
          x->layers != y->layers || x->layer_stride != y->layer_stride ||
          x->format != y->format || x->bytes != y->bytes || x->srgb != y->srgb)
         return false;
   }
   return true;
}

static bool
ir_epoch_dependency(struct ir_frame *frame, const struct ir_draw *target,
                    const struct ir_draw *draw)
{
   /* Vertex/setup work for a later draw cannot run ahead of earlier fragment
    * memory writes. Keep memory-writing draws isolated, conservatively, even
    * when the framebuffer itself is unchanged.
    */
   if (target->state.writes_memory || draw->state.writes_memory)
      return true;
   for (unsigned i = draw->read_start; i < draw->read_end; i++) {
      struct pipe_resource *res =
         *util_dynarray_element(&frame->resources, struct pipe_resource *, i);
      if (ir_resource_alias(res, target->depth_resource))
         return true;
      for (unsigned rt = 0; rt < target->state.nr_cbufs; rt++) {
         if (ir_resource_alias(res, target->color_resources[rt]))
            return true;
      }
   }
   return false;
}

static int
ir_clear_target(const struct ir_draw *target, uint64_t address)
{
   int found = -1;
   for (unsigned rt = 0; rt < target->state.nr_cbufs; rt++) {
      if (address == target->state.cbufs[rt].address) {
         if (found >= 0)
            return -1;
         found = rt;
      }
   }
   return found;
}

static bool
ir_epoch_clear_compatible(struct ir_frame *frame, struct ir_command *clear,
                          const struct ir_draw *target)
{
   const struct ir_hip_clear_record *records =
      (const void *)((const uint8_t *)frame->upload.data + clear->clear.offset);
   for (unsigned i = 0; i < clear->clear.batch.commands; i++) {
      const struct ir_hip_clear_record *c = &records[clear->clear.batch.resources + i];
      const struct ir_hip_clear_record *r = &records[c->resource];
      bool depth = r->dst == (uintptr_t)target->depth;
      int rt = depth ? 0 : ir_clear_target(target, r->dst);
      if (rt < 0)
         return false;
      const struct ir_color_state *color = &target->state.cbufs[rt];
      unsigned bytes = depth ?
         (target->state.stencil_bytes ? target->state.stencil_bytes :
          target->state.depth_format == IR_RASTER_DEPTH_Z16 ? 2 : 4) :
         color->bytes;
      if (r->element_bytes != bytes ||
          r->sample_count != target->state.sample_count)
         return false;
      if (c->z || c->depth != 1 ||
          c->x > target->state.width || c->width > target->state.width - c->x ||
          c->y > target->state.height || c->height > target->state.height - c->y ||
          r->element_bytes > 16 ||
          r->row_stride != (depth ? target->state.depth_stride : color->stride))
         return false;
   }
   return true;
}

static size_t
ir_scratch_alloc(size_t *size, size_t bytes)
{
   if (*size > SIZE_MAX - 255 || bytes > SIZE_MAX - align64(*size, 256))
      ir_reject("epoch scratch overflow");
   size_t offset = align64(*size, 256);
   *size = offset + bytes;
   return offset;
}

static void
ir_epoch_append_command(struct util_dynarray *commands,
                        const struct ir_epoch_command *command)
{
   struct ir_epoch_command *c = util_dynarray_grow(commands, struct ir_epoch_command, 1);
   if (!c)
      ir_reject("epoch command allocation");
   *c = *command;
}

static void
ir_epoch_work_append(struct util_dynarray *work, unsigned command, unsigned count)
{
   for (unsigned first = 0; first < count;) {
      struct ir_epoch_work *w = util_dynarray_grow(work, struct ir_epoch_work, 1);
      if (!w)
         ir_reject("epoch work allocation");
      *w = (struct ir_epoch_work){command, first};
      first += MIN2(count - first, 256);
   }
}

/* LDS bytes holding a 16 by th tile of the given per-pixel words. */
static size_t
ir_raster_tile_bytes(unsigned words, unsigned th)
{
   return (size_t)words * 16 * th * sizeof(uint32_t);
}

/* Largest tile within the LDS budget that still leaves enough tiles to fill
 * the device; small or multisampled targets keep 16x2 tiles. */
static unsigned
ir_raster_tile_height(unsigned width, unsigned height, unsigned words)
{
   unsigned th = IR_RASTER_TILE_HEIGHT;
   while (th > 2 && (ir_raster_tile_bytes(words, th) > 48 * 1024 ||
                     (size_t)DIV_ROUND_UP(width, 16) * DIV_ROUND_UP(height, th) < 8192))
      th /= 2;
   while (th > 1 && ir_raster_tile_bytes(words, th) > 48 * 1024)
      th /= 2;
   return th;
}

static void
ir_prepare_epochs(struct ir_frame *frame, struct util_dynarray *epochs,
                  struct util_dynarray *variants)
{
   unsigned total = util_dynarray_num_elements(&frame->commands, struct ir_command);
   for (unsigned first = 0; first < total;) {
      struct ir_command *head = util_dynarray_element(&frame->commands, struct ir_command, first);
      struct ir_draw *target = head->draw ? &head->d : NULL;
      if (!target && !head->compute && first + 1 < total) {
         struct ir_command *next = util_dynarray_element(&frame->commands, struct ir_command, first + 1);
         if (next->draw && ir_epoch_clear_compatible(frame, head, &next->d) &&
             !ir_epoch_dependency(frame, &next->d, &next->d))
            target = &next->d;
      }
      struct ir_epoch *epoch = util_dynarray_grow(epochs, struct ir_epoch, 1);
      if (!epoch)
         ir_reject("epoch allocation");
      *epoch = (struct ir_epoch){.target = target};
      if (head->compute) {
         epoch->compute = head;
         first++;
         continue;
      }
      if (!target) {
         epoch->clear = head;
         first++;
         continue;
      }
      struct util_dynarray commands = UTIL_DYNARRAY_INIT;
      struct util_dynarray vertex_work = UTIL_DYNARRAY_INIT;
      struct util_dynarray geometry_work = UTIL_DYNARRAY_INIT;
      struct util_dynarray tess_work = UTIL_DYNARRAY_INIT;
      struct util_dynarray setup_work = UTIL_DYNARRAY_INIT;
      size_t scratch = 0;
      unsigned end = first;
      for (; end < total; end++) {
         /* Attachment reads must complete before later draws or clears can
          * overwrite those targets, even when the framebuffer is unchanged. */
         if (end != first && ir_epoch_dependency(frame, target, target))
            break;
         struct ir_command *cmd = util_dynarray_element(&frame->commands, struct ir_command, end);
         if (cmd->compute)
            break;
         if (cmd->draw) {
            struct ir_draw *d = &cmd->d;
            /* Bound per-frame scratch: later draws start a new epoch, which
             * reuses the same storage. */
            if (end != first && scratch > IR_EPOCH_SCRATCH_BUDGET)
               break;
            if ((end != first && (target->stream_output || d->stream_output)) ||
                !ir_epoch_target_equal(target, d) ||
                (end != first && ir_epoch_dependency(frame, target, d)))
               break;
            epoch->line_stipple |= d->state.line_stipple_factor &&
                                   (d->state.primitive_kind == IR_PRIMITIVE_LINE ||
                                    d->state.fill_front == PIPE_POLYGON_MODE_LINE || d->state.fill_back == PIPE_POLYGON_MODE_LINE);
            /* Chunked tessellation GS commands own an epoch; output and setup
             * storage can then be reused without disturbing neighboring draws.
             */
            if (end != first && d->program->tes)
               break;
            for (unsigned instance = 0; instance < d->instances; instance++) {
               if (d->state.triangle_count > UINT_MAX - epoch->primitives)
                  ir_reject("epoch primitive count");
               unsigned index = util_dynarray_num_elements(&commands, struct ir_epoch_command);
               unsigned gs_output_per_primitive = d->program->gs ?
                  MAX2(d->program->gs->nir->info.gs.vertices_out, 1) *
                  d->program->gs->nir->info.gs.invocations : 1;
               unsigned output_capacity = d->state.vertex_count;
               unsigned primitive_capacity = d->state.triangle_count;
               if (d->program->tes && !d->program->gs) {
                  unsigned width =
                      d->program->tes->nir->info.tess.point_mode ? 1
                      : d->program->tes->nir->info.tess._primitive_mode ==
                              TESS_PRIMITIVE_ISOLINES
                          ? 2
                          : 3;
                  output_capacity = 8192;
                  primitive_capacity = 24576 / width;
                  epoch->tess_patch_group = true;
               }
               if (d->program->tes && d->program->gs) {
                  epoch->tess_patch_group = true;
                  output_capacity = MIN2(output_capacity,
                     MAX2(1u, IR_BIN_BATCH / gs_output_per_primitive) *
                     gs_output_per_primitive);
                  primitive_capacity = output_capacity;
               }
               struct ir_epoch_command c = {
                   .state = d->state,
                   .vertex_state = d->vertex_state,
                   .indices = d->indices, .edge_masks = d->edge_masks,
                   .stream_output = d->stream_output,
                   .viewports = d->viewports,
                   .stream_output_result =
                       d->stream_output
                           ? ir_scratch_alloc(
                                 &scratch,
                                 sizeof(struct ir_stream_output_reservation))
                           : 0,
                   .ubos = {d->ubos[0], d->ubos[1], d->ubos[2], d->ubos[3],
                            d->ubos[4], d->ubos[5]},
                   .resources = {d->resources[0], d->resources[1],
                                 d->resources[2], d->resources[3],
                                 d->resources[4], d->resources[5]},
                   .vs = ir_variant_id(variants, d->program->vs),
                   .fs = ir_variant_id(variants, d->program->fs),
                   .gs = d->program->gs
                             ? ir_variant_id(variants, d->program->gs)
                             : 0,
                   .gs_vertices =
                       d->program->gs
                           ? MAX2(d->program->gs->nir->info.gs.vertices_out, 1)
                           : 0,
                   .gs_inputs = d->program->gs
                                    ? d->program->gs->nir->info.gs.vertices_in
                                    : 0,
                   .gs_primitives = d->program->gs ? d->input_primitives : 0,
                   .gs_invocations =
                       d->program->gs ? d->program->gs->nir->info.gs.invocations
                                      : 1,
                   .instance = instance,
                   .first = epoch->primitives,
                   .count = primitive_capacity,
               };
               c.state.output_mask = d->program->gs || d->program->tes ? UINT64_MAX :
                  d->program->vs->resources.output_slots;
               c.state.output_stride = util_bitcount64(c.state.output_mask);
               c.output = ir_scratch_alloc(&scratch,
                  (size_t)output_capacity * c.state.output_stride * 16);
               if (d->program->tes) {
                  c.tess_evaluation =
                      c.gs_vertices
                          ? ir_scratch_alloc(&scratch,
                                             (size_t)8192 * IR_MAX_SLOTS * 16)
                          : c.output;
                  nir_shader *tes = d->program->tes->nir,
                             *tcs =
                                 d->program->tcs ? d->program->tcs->nir : NULL;
                  c.tess_patches = d->input_primitives;
                  if (d->restart || d->indirect)
                     c.tess_patch_map = ir_scratch_alloc(
                         &scratch,
                         ((size_t)c.tess_patches + 1) * sizeof(unsigned));
                  c.tess_input = d->tess_input;
                  c.tess_output =
                      tcs ? tcs->info.tess.tcs_vertices_out : d->tess_input;
                  c.tess_constants =
                      tcs ? util_last_bit(tcs->info.patch_outputs_written) : 0;
                  c.tess_outputs =
                      tcs ? poly_tcs_per_vertex_outputs(tcs)
                          : d->program->vs->nir->info.outputs_written;
                  c.vs_outputs = d->program->vs->nir->info.outputs_written;
                  c.tess_stride = poly_tcs_out_stride_el(
                      c.tess_constants, c.tess_output, c.tess_outputs);
                  c.tcs_present = tcs != NULL;
                  c.tcs = tcs ? ir_variant_id(variants, d->program->tcs) : 0;
                  c.tes = ir_variant_id(variants, d->program->tes);
                  c.tess_domain =
                      tes->info.tess._primitive_mode == TESS_PRIMITIVE_TRIANGLES
                          ? 0
                      : tes->info.tess._primitive_mode == TESS_PRIMITIVE_QUADS
                          ? 1
                          : 2;
                  c.tess_partition =
                      tes->info.tess.spacing == TESS_SPACING_FRACTIONAL_ODD
                          ? POLY_TESS_PARTITIONING_FRACTIONAL_ODD
                      : tes->info.tess.spacing == TESS_SPACING_FRACTIONAL_EVEN
                          ? POLY_TESS_PARTITIONING_FRACTIONAL_EVEN
                          : POLY_TESS_PARTITIONING_INTEGER;
                  c.tess_points = tes->info.tess.point_mode;
                  c.tess_ccw = tes->info.tess.ccw;
                  memcpy(c.tess_outer, d->tess_outer, sizeof(c.tess_outer));
                  memcpy(c.tess_inner, d->tess_inner, sizeof(c.tess_inner));
                  c.vs_output = ir_scratch_alloc(
                      &scratch, (size_t)d->input_vertices * IR_MAX_SLOTS * 16);
                  c.tess_vs = ir_scratch_alloc(
                      &scratch, (size_t)d->input_vertices *
                                    util_bitcount64(c.vs_outputs) * 16);
                  c.tess_control = ir_scratch_alloc(
                      &scratch, (size_t)c.tess_patches * c.tess_stride * 4);
                  c.tess_vertex_offsets =
                      ir_scratch_alloc(&scratch, ((size_t)c.tess_patches + 1) *
                                                     sizeof(unsigned));
                  c.tess_counts =
                      ir_scratch_alloc(&scratch, (size_t)c.tess_patches * 4);
                  c.tess_allocs =
                      ir_scratch_alloc(&scratch, (size_t)c.tess_patches * 4);
                  c.tess_coords = ir_scratch_alloc(&scratch, (size_t)8192 * 8);
                  c.tess_indices =
                      ir_scratch_alloc(&scratch, (size_t)24576 * 4);
                  if (c.gs_vertices) {
                     unsigned width = c.tess_points        ? 1
                                      : c.tess_domain == 2 ? 2
                                                           : 3;
                     c.gs_primitives = c.tess_patches * (24576 / width);
                     c.tess_patch_group = true;
                     c.continuation = ir_scratch_alloc(
                         &scratch, sizeof(struct ir_epoch_continuation));
                     unsigned input_capacity =
                         c.count / (c.gs_vertices * c.gs_invocations);
                     c.continuation_chunks =
                         c.tess_patches *
                         DIV_ROUND_UP(24576 / width, input_capacity);
                     c.continuation_first = epoch->continuation_chunks;
                     epoch->continuation_chunks += c.continuation_chunks;
                  } else {
                     c.tess_patch_group = true;
                     c.continuation = ir_scratch_alloc(
                         &scratch, sizeof(struct ir_epoch_continuation));
                     c.continuation_first = epoch->continuation_chunks;
                     c.continuation_chunks = c.tess_patches;
                     epoch->continuation_chunks += c.continuation_chunks;
                  }
                  if (!c.gs_vertices && c.stream_output) {
                     c.generated =
                         ir_scratch_alloc(&scratch, (size_t)c.count * 4);
                  }
                  for (unsigned patch = 0;
                       patch < (c.tess_patch_group ? 1u : c.tess_patches);
                       patch++)
                     util_dynarray_append(
                         &tess_work, ((struct ir_epoch_work){index, patch}));
               }
               /* A clipped convex triangle gains at most one vertex per plane.
                * Native points/lines retain one setup record, regardless of clipping.
                */
               c.triangle_capacity = c.state.primitive_kind == IR_PRIMITIVE_TRIANGLE ?
                  5 + !!c.state.depth_clip_near + !!c.state.depth_clip_far +
                  util_bitcount(c.state.clip_plane_enable & 0xffu) : 1;
               if (c.state.primitive_kind == IR_PRIMITIVE_TRIANGLE &&
                   (c.state.fill_front != PIPE_POLYGON_MODE_FILL || c.state.fill_back != PIPE_POLYGON_MODE_FILL))
                  c.triangle_capacity += 2; /* Boundary has n edges, fan has n-2 triangles. */
               c.triangle_offset = ir_scratch_alloc(&scratch,
                  (size_t)c.count * c.triangle_capacity * sizeof(struct ir_setup_triangle));
               if (d->restart && !d->program->tes) {
                  epoch->restart = true;
                  c.restart = ir_scratch_alloc(&scratch,
                     sizeof(unsigned) * (1 + (size_t)(c.gs_vertices ? c.gs_primitives : c.count) *
                                          3));
               }
               if (c.gs_vertices) {
                  c.gs_indices = ir_scratch_alloc(&scratch, (size_t)c.count * 3 * sizeof(uint32_t));
                  c.gs_streams = ir_scratch_alloc(&scratch, (size_t)c.count * sizeof(unsigned));
                  if (c.stream_output)
                     c.generated = ir_scratch_alloc(&scratch, (size_t)c.count * sizeof(unsigned));
                  if (!c.tess_patches)
                     c.vs_output =
                         ir_scratch_alloc(&scratch, (size_t)d->input_vertices *
                                                        IR_MAX_SLOTS * 16);
                  ir_epoch_work_append(
                      &geometry_work, index,
                      (c.continuation ? c.count / c.gs_vertices
                                      : c.gs_primitives * c.gs_invocations));
               }
               if (d->indirect) {
                  epoch->indirect = c.indirect = d->indirect;
                  c.fetch = ir_scratch_alloc(&scratch,
                                             (size_t)IR_INDIRECT_BATCH *
                                                 (c.tess_patches  ? c.tess_input
                                                  : c.gs_vertices ? c.gs_inputs
                                                                  : 3) *
                                                 sizeof(unsigned));
                  if (!c.gs_vertices && !c.tess_patches)
                     c.generated = ir_scratch_alloc(&scratch, IR_INDIRECT_BATCH * 2 * sizeof(unsigned));
               }
               epoch->primitives += c.count;
               ir_epoch_append_command(&commands, &c);
               ir_epoch_work_append(&vertex_work, index, d->input_vertices);
               ir_epoch_work_append(&setup_work, index, c.count);
            }
            if (d->program->tes) {
               end++;
               break;
            }
         } else {
            if (!ir_epoch_clear_compatible(frame, cmd, target))
               break;
            const struct ir_hip_clear_record *records =
               (const void *)((const uint8_t *)frame->upload.data + cmd->clear.offset);
            for (unsigned i = 0; i < cmd->clear.batch.commands; i++) {
               const struct ir_hip_clear_record *c = &records[cmd->clear.batch.resources + i];
               const struct ir_hip_clear_record *r = &records[c->resource];
               unsigned index = util_dynarray_num_elements(&commands, struct ir_epoch_command);
               if (epoch->primitives == UINT_MAX)
                  ir_reject("epoch clear count");
               struct ir_epoch_command command = {
                  .state = target->state, .first = epoch->primitives++, .count = 1,
                  .clear = true,
                  .c = {.x = c->x, .y = c->y, .width = c->width, .height = c->height,
                        .bytes = r->element_bytes, .depth = r->dst == (uintptr_t)target->depth,
                        .target = r->dst == (uintptr_t)target->depth ? 0 :
                                  (unsigned)ir_clear_target(target, r->dst)},
               };
               memcpy(command.c.value, c->value, sizeof(command.c.value));
               memcpy(command.c.mask, c->mask, sizeof(command.c.mask));
               ir_epoch_append_command(&commands, &command);
               ir_epoch_work_append(&setup_work, index, 1);
            }
         }
      }
      epoch->commands = ir_frame_alloc(frame, commands.data, commands.size);
      epoch->command_count = util_dynarray_num_elements(&commands, struct ir_epoch_command);
      epoch->vertex_groups = util_dynarray_num_elements(&vertex_work, struct ir_epoch_work);
      epoch->geometry_groups = util_dynarray_num_elements(&geometry_work, struct ir_epoch_work);
      epoch->setup_groups = util_dynarray_num_elements(&setup_work, struct ir_epoch_work);
      epoch->vertex_work = ir_frame_alloc(frame, vertex_work.data, vertex_work.size);
      epoch->geometry_work = ir_frame_alloc(frame, geometry_work.data, geometry_work.size);
      epoch->tess_groups =
          util_dynarray_num_elements(&tess_work, struct ir_epoch_work);
      epoch->tess_work = ir_frame_alloc(frame, tess_work.data, tess_work.size);
      epoch->setup_work = ir_frame_alloc(frame, setup_work.data, setup_work.size);
      epoch->primitive_offset = ir_scratch_alloc(&scratch,
         (size_t)epoch->primitives * sizeof(struct ir_primitive));
      struct ir_bins *bins = &epoch->bins;
      bins->count = MIN2(epoch->primitives, IR_BIN_BATCH);
      bins->chunks = DIV_ROUND_UP(bins->count, IR_BIN_CHUNK);
      unsigned color_words = 0;
      for (unsigned rt = 0; rt < target->state.nr_cbufs; rt++)
         color_words += MAX2(target->state.cbufs[rt].bytes / 4, 1);
      bins->tile_words = (color_words + 2) * target->state.sample_count + target->state.nr_cbufs;
      bins->tile_height = ir_raster_tile_height(target->state.width, target->state.height,
                                                bins->tile_words);
      if (ir_raster_tile_bytes(bins->tile_words, bins->tile_height) > 48 * 1024)
         ir_reject("tile storage budget");
      bins->tiles_x = DIV_ROUND_UP(target->state.width, 16);
      bins->tiles_y = DIV_ROUND_UP(target->state.height, bins->tile_height);
      bins->regions_x = DIV_ROUND_UP(bins->tiles_x, 8);
      bins->regions_y = DIV_ROUND_UP(bins->tiles_y, 8);
      size_t regions = (size_t)bins->regions_x * bins->regions_y;
      size_t tiles = (size_t)bins->tiles_x * bins->tiles_y;
      size_t histogram = (regions + 1) * bins->chunks;
      size_t sizes[] = {
         bins->count * sizeof(*bins->bounds), histogram * sizeof(*bins->counts),
         (histogram + 1) * sizeof(*bins->offsets), (tiles + 1) * sizeof(*bins->tiles),
         (size_t)bins->count * (IR_BIN_MAX_REGIONS + 1) * sizeof(*bins->coarse),
         (size_t)bins->count * MIN2(tiles, IR_BIN_MAX_REGIONS * 64u) * sizeof(*bins->fine),
         DIV_ROUND_UP(MAX2(tiles, histogram), IR_BIN_SCAN_BLOCK) * sizeof(*bins->scan),
      };
      epoch->bin_ranges = target->state.layers == 1 ?
         MIN2(DIV_ROUND_UP(epoch->primitives, IR_BIN_BATCH), IR_BIN_MAX_RANGES) : 1;
      size_t range_bytes = 0;
      for (unsigned i = 0; i < ARRAY_SIZE(sizes); i++) {
         epoch->bin_strides[i] = align64(sizes[i], 256);
         if (epoch->bin_strides[i] > SIZE_MAX - range_bytes)
            ir_reject("bin range scratch overflow");
         range_bytes += epoch->bin_strides[i];
      }
      /* Only the extra wave slots are budgeted. A large single range retains
       * its existing bounded allocation, without multiplying fine references.
       */
      if (range_bytes)
         epoch->bin_ranges = MIN2(epoch->bin_ranges,
            1 + ((size_t)16384 * 1024 * 1024) / range_bytes);
      for (unsigned i = 0; i < ARRAY_SIZE(sizes); i++)
         epoch->bin_offsets[i] = ir_scratch_alloc(&scratch, epoch->bin_strides[i] * epoch->bin_ranges);
      frame->scratch_bytes = MAX2(frame->scratch_bytes, scratch);
      epoch->planes = ir_frame_alloc(frame, NULL,
         (size_t)DIV_ROUND_UP(epoch->primitives, IR_BIN_BATCH) * target->state.layers *
         sizeof(struct ir_frame_plane));
      util_dynarray_fini(&commands);
      util_dynarray_fini(&vertex_work);
      util_dynarray_fini(&geometry_work);
      util_dynarray_fini(&tess_work);
      util_dynarray_fini(&setup_work);
      first = end;
   }
}

static bool
ir_profile_launch(struct ir_frame *frame, struct ir_hip_module *module,
                  const char *name, unsigned gx, unsigned gy, unsigned gz,
                  unsigned bx, unsigned by, unsigned bz, unsigned shared_bytes,
                  void **args)
{
   bool ok = ir_hip_launch(module, name, gx, gy, gz, bx, by, bz, shared_bytes, args);
   if (ok && frame->profile.enabled)
      frame->profile.launches++;
   return ok;
}

/* The descriptor array owns each plane's storage/range. A shared x grid is
 * padded to the largest plane; device guards before barriers are uniform.
 */
static bool
ir_bins_prefix(struct ir_frame *frame, void *device_planes,
               unsigned count, unsigned length, bool fine)
{
   unsigned blocks = DIV_ROUND_UP(length, IR_BIN_SCAN_BLOCK);
   if (blocks > IR_BIN_SCAN_BLOCK)
      return false;
   bool totals = false;
   void *args[] = {&device_planes, &fine, &totals};
   if (!ir_profile_launch(frame, frame->module, "ir_bin_prefix_kernel", MAX2(blocks, 1), 1, count,
                          IR_BIN_CHUNK, 1, 1, 0, args))
      return false;
   if (blocks <= 1)
      return true;
   totals = true;
   void *add_args[] = {&device_planes, &fine};
   return ir_profile_launch(frame, frame->module, "ir_bin_prefix_kernel", 1, 1, count,
                            IR_BIN_CHUNK, 1, 1, 0, args) &&
          ir_profile_launch(frame, frame->module, "ir_bin_prefix_add_kernel",
                            DIV_ROUND_UP(length, IR_BIN_CHUNK), 1, count,
                            IR_BIN_CHUNK, 1, 1, 0, add_args);
}

static bool
ir_bins_build(struct ir_frame *frame, void *device_planes,
              const struct ir_frame_plane *planes, unsigned count)
{
   unsigned chunks = 0, histogram = 0, tiles = 0, regions = 0;
   for (unsigned i = 0; i < count; i++) {
      const struct ir_bins *bins = &planes[i].bins;
      chunks = MAX2(chunks, bins->chunks);
      histogram = MAX2(histogram, (bins->regions_x * bins->regions_y + 1) * bins->chunks);
      tiles = MAX2(tiles, bins->tiles_x * bins->tiles_y);
      regions = MAX2(regions, bins->regions_x * bins->regions_y);
   }
   bool scatter = false;
   void *bounds_args[] = {&device_planes};
   void *args[] = {&device_planes, &scatter};
   if (!ir_profile_launch(frame, frame->module, "ir_bin_bounds_kernel", chunks, 1, count,
                          IR_BIN_CHUNK, 1, 1, 0, bounds_args) ||
       !ir_profile_launch(frame, frame->module, "ir_bin_coarse_kernel", histogram, 1, count,
                          IR_BIN_CHUNK, 1, 1, 0, args) ||
       !ir_bins_prefix(frame, device_planes, count, histogram, false))
      return false;
   scatter = true;
   if (!ir_profile_launch(frame, frame->module, "ir_bin_coarse_kernel", histogram, 1, count,
                          IR_BIN_CHUNK, 1, 1, 0, args))
      return false;
   scatter = false;
   if (!ir_profile_launch(frame, frame->module, "ir_bin_fine_kernel", regions, 1, count,
                          IR_BIN_CHUNK, 1, 1, 0, args) ||
       !ir_bins_prefix(frame, device_planes, count, tiles, true))
      return false;
   scatter = true;
   if (!ir_profile_launch(frame, frame->module, "ir_bin_fine_kernel", regions, 1, count,
                          IR_BIN_CHUNK, 1, 1, 0, args))
      return false;
   return true;
}

static bool ir_tess_submit_phases(struct ir_frame *frame,
                                  const struct ir_epoch *epoch, void *commands,
                                  void *work, void *error)
{
   if (!epoch->tess_groups)
      return true;
   unsigned phase = 0;
   void *args[] = {&frame->device, &frame->scratch, &commands,
                   &work,          &error,          &phase};
   if (!ir_profile_launch(frame, frame->module, "ir_tess_kernel",
                          epoch->tess_groups, 1, 1, 64, 1, 1, 0, args))
      return false;
   void *prefix_args[] = {&frame->scratch, &commands};
   if (!ir_profile_launch(frame, frame->module, "ir_tess_vertex_prefix",
                          epoch->command_count, 1, 1, 1, 1, 1, 0, prefix_args))
      return false;
   phase = 1;
   if (!ir_profile_launch(frame, frame->module, "ir_tess_kernel",
                          epoch->tess_groups, 1, 1, 64, 1, 1, 0, args))
      return false;
   return true;
}

/* A ready aggregate module and its immutable canonical variant ordering. */
struct ir_compile_plan {
   struct ir_hip_module *module;
   struct util_dynarray *variants;
   unsigned char key[BLAKE3_OUT_LEN];
};

/* The screen submission mutex also protects its context recorder list. */
static void
ir_submit_execute(struct ir_context *ctx, struct pipe_fence_handle **fence,
                  struct ir_frame_plane *plane, const struct ir_compile_plan *plan)
{
   struct pipe_context *pipe = &ctx->base;
   struct ir_hip *hip = ir_device(pipe);
   struct ir_frame *frame = &ctx->frames[ctx->current_frame];
   if (ir_hip_device_reset(hip)) {
      if (fence)
         ir_fence_reference(pipe->screen, fence, NULL);
      return;
   }
   int64_t submit_start = !frame->fence && frame->profile.enabled ?
                          os_time_get_nano() : 0;
   if (!frame->fence)
      ir_finish_clears(frame);
#define IR_SUBMIT_FAIL(message) do { \
   if (ir_hip_device_reset(hip)) goto device_lost; \
   ir_reject(message); \
} while (0)
   bool pending = !frame->fence && frame->commands.size;
   if (!pending && !fence)
      return;
   struct util_dynarray epochs = UTIL_DYNARRAY_INIT;
   struct util_dynarray variants = UTIL_DYNARRAY_INIT;
   if (pending) {
      if (frame->profile.enabled) {
         frame->profile.id = ctx->next_profile_id++;
         frame->profile.submit_start = submit_start;
      }
      if (plan) {
         ir_frame_graph_discard(frame);
         ir_hip_module_destroy_complete(frame->module);
         frame->module = plan->module;
         ir_hip_module_reference(frame->module);
         memcpy(frame->module_key, plan->key, sizeof(frame->module_key));
         util_dynarray_foreach(plan->variants, struct ir_shader *, shader)
            util_dynarray_append(&variants, *shader);
      } else {
         ir_frame_module(ctx, frame, &variants);
      }
      if (ir_context_device_lost(ctx)) goto device_lost;
      ir_prepare_epochs(frame, &epochs, &variants);
      if (plane && (util_dynarray_num_elements(&epochs, struct ir_epoch) != 1 ||
                    util_dynarray_element(&epochs, struct ir_epoch, 0)->clear))
         ir_reject("batch eligibility/executor mismatch");
      size_t upload_capacity = frame->upload.size + (plane ? 8 * sizeof(*plane) : 0);
      if (frame->capacity < upload_capacity) {
         ir_frame_graph_discard(frame);
         ir_hip_free(hip, frame->device);
         ir_hip_free_pinned(hip, frame->host);
         frame->capacity = MAX2(upload_capacity * 2, 4096);
         frame->host = ir_hip_alloc_pinned(hip, frame->capacity);
         frame->device = ir_hip_alloc(hip, frame->capacity);
         if (!frame->host || !frame->device)
            IR_SUBMIT_FAIL("frame upload allocation");
      }
      if (frame->scratch_capacity < frame->scratch_bytes) {
         ir_frame_graph_discard(frame);
         ir_hip_free(hip, frame->scratch);
         frame->scratch_capacity = frame->scratch_bytes;
         frame->scratch = ir_hip_alloc(hip, frame->scratch_capacity);
         if (!frame->scratch)
            IR_SUBMIT_FAIL("frame scratch allocation");
      }
      /* Immutable descriptors are uploaded with the frame, before graph
       * capture. Separate primitive batches share bin storage, but not descriptor
       * addresses; graph replay therefore retains each batch's original range.
       */
      util_dynarray_foreach(&epochs, struct ir_epoch, epoch) {
         if (!epoch->target)
            continue;
         struct ir_frame_plane *descriptors = (void *)((uint8_t *)frame->upload.data + epoch->planes);
         struct ir_bins bins = epoch->bins;
         for (unsigned first = 0; first < epoch->primitives;) {
            unsigned slot = (first / IR_BIN_BATCH) % epoch->bin_ranges;
            bins.bounds = (void *)((uint8_t *)frame->scratch + epoch->bin_offsets[0] + slot * epoch->bin_strides[0]);
            bins.counts = (void *)((uint8_t *)frame->scratch + epoch->bin_offsets[1] + slot * epoch->bin_strides[1]);
            bins.offsets = (void *)((uint8_t *)frame->scratch + epoch->bin_offsets[2] + slot * epoch->bin_strides[2]);
            bins.tiles = (void *)((uint8_t *)frame->scratch + epoch->bin_offsets[3] + slot * epoch->bin_strides[3]);
            bins.coarse = (void *)((uint8_t *)frame->scratch + epoch->bin_offsets[4] + slot * epoch->bin_strides[4]);
            bins.fine = (void *)((uint8_t *)frame->scratch + epoch->bin_offsets[5] + slot * epoch->bin_strides[5]);
            bins.scan = (void *)((uint8_t *)frame->scratch + epoch->bin_offsets[6] + slot * epoch->bin_strides[6]);
            bins.first = first;
            bins.count = MIN2(epoch->primitives - first, IR_BIN_BATCH);
            bins.chunks = DIV_ROUND_UP(bins.count, IR_BIN_CHUNK);
            for (unsigned layer = 0; layer < epoch->target->state.layers; layer++)
               *descriptors++ = (struct ir_frame_plane){
                  .arena = frame->device, .scratch = frame->scratch,
                  .commands = (void *)((uint8_t *)frame->device + epoch->commands),
                  .primitives = (void *)((uint8_t *)frame->scratch + epoch->primitive_offset),
                  .bins = bins, .depth = epoch->target->depth,
                  .state = epoch->target->state, .error = frame->device, .layer = layer,
                  .setup_work = (void *)((uint8_t *)frame->device + epoch->setup_work),
                  .setup_groups = epoch->setup_groups,
                  .raster_ranges = epoch->target->state.layers == 1 ?
                     MIN2(epoch->bin_ranges - slot,
                        DIV_ROUND_UP(epoch->primitives - first, IR_BIN_BATCH)) : 1,
               };
            first += bins.count;
         }
      }
      if (frame->profile.enabled) {
         frame->profile.epochs = util_dynarray_num_elements(&epochs, struct ir_epoch);
         frame->profile.upload_bytes = frame->upload.size;
         frame->profile.uploads = 1;
      }
      memcpy(frame->host, frame->upload.data, frame->upload.size);
      util_dynarray_foreach(&frame->relocations, struct ir_relocation, rel) {
         void *ptr = (uint8_t *)frame->device + rel->target;
         memcpy((uint8_t *)frame->host + rel->offset, &ptr, sizeof(ptr));
      }
      if (!ir_hip_copy_h2d_async(hip, frame->device, frame->host, frame->upload.size))
         IR_SUBMIT_FAIL("frame upload");
      void *error = frame->device;
      unsigned char graph_key[BLAKE3_OUT_LEN];
      bool capture = false, replay = false;
      bool indirect_frame = false;
      util_dynarray_foreach(&epochs, struct ir_epoch, e)
         indirect_frame |= e->indirect != 0;
      /* GPU-dependent continuation waits cannot be captured in a static graph. */
      if (!plane && ctx->graph_enabled && !indirect_frame && ir_hip_graph_supported(hip)) {
         ir_frame_graph_key(frame, &epochs, graph_key);
         bool same = frame->graph_seen &&
            !memcmp(graph_key, frame->graph_key, sizeof(graph_key));
         if (!same) {
            ir_frame_graph_discard(frame);
            memcpy(frame->graph_key, graph_key, sizeof(graph_key));
            frame->graph_seen = true;
         }
         /* Do not instantiate graphs for frame shapes that never repeat. */
         capture = same;
         replay = same && frame->graph;
      }
      if (capture && !replay && !ir_hip_graph_begin(hip))
         IR_SUBMIT_FAIL("frame graph capture");
      if (!replay) {
         util_dynarray_foreach(&epochs, struct ir_epoch, epoch) {
            if (epoch->compute) {
               struct ir_compute *cs = &epoch->compute->cs;
               char entry[sizeof(cs->shader->name) + 8];
               snprintf(entry, sizeof(entry), "kernel_%s", frame->module == ir_screen(ctx->base.screen)->generic_module ? "ir_generic_cs" : cs->shader->name);
               void *args[] = {&frame->device, &cs->ubos, &cs->resources};
               if (!ir_profile_launch(frame, frame->module, entry,
                                      cs->grid[0], cs->grid[1], cs->grid[2],
                                      cs->block[0], cs->block[1], cs->block[2],
                                      cs->shader->resources.shared_size, args))
                  IR_SUBMIT_FAIL("compute submission");
               continue;
            }
            if (epoch->clear) {
               void *records = (uint8_t *)frame->device + epoch->clear->clear.offset;
               if (!ir_hip_clear_batch(hip, records, &epoch->clear->clear.batch))
                  IR_SUBMIT_FAIL("clear submission");
               if (frame->profile.enabled && epoch->clear->clear.batch.pixels)
                  frame->profile.launches++;
               continue;
            }
            void *commands = (uint8_t *)frame->device + epoch->commands;
            void *vertex_work = (uint8_t *)frame->device + epoch->vertex_work;
            void *tess_work = (uint8_t *)frame->device + epoch->tess_work;
            void *geometry_work = (uint8_t *)frame->device + epoch->geometry_work;
            void *primitives = (uint8_t *)frame->scratch + epoch->primitive_offset;
            unsigned indirect_done = 0;
            do {
               if (epoch->indirect) {
                  void *decode_args[] = {&frame->device, &frame->scratch, &commands, &error};
                  if (!ir_profile_launch(frame, frame->module, "ir_indirect_kernel",
                        1, 1, 1, 1, 1, 1, 0, decode_args))
                     IR_SUBMIT_FAIL("indirect decode");
               }
               if (epoch->tess_groups) {
                  void *patch_args[] = {&frame->device, &frame->scratch,
                                        &commands, &error};
                  if (!ir_profile_launch(
                          frame, frame->module, "ir_tess_patch_assemble",
                          epoch->command_count, 1, 1, 1, 1, 1, 0, patch_args))
                     IR_SUBMIT_FAIL("tessellation patch assembly");
               }
               void *restart_args[] = {&frame->device, &frame->scratch, &commands, &error};
               if (epoch->restart && !ir_profile_launch(frame, frame->module, "ir_restart_kernel",
                     epoch->command_count, 1, 1, 256, 1, 1, 0, restart_args))
                  IR_SUBMIT_FAIL("epoch restart submission");
               if (epoch->restart && epoch->geometry_groups &&
                   !ir_profile_launch(frame, frame->module, "ir_geometry_restart",
                     epoch->command_count, 1, 1, 256, 1, 1, 0, restart_args))
                  IR_SUBMIT_FAIL("geometry restart assembly");
               void *vs_args[] = {&frame->device, &frame->scratch, &commands, &vertex_work, &error};
               void *gs_args[] = {&frame->device, &frame->scratch, &commands, &geometry_work, &error};
               void *setup_planes = (uint8_t *)frame->device + epoch->planes;
               void *setup_args[] = {&setup_planes};
               if (epoch->vertex_groups && !ir_profile_launch(frame, frame->module, "ir_vertex_kernel",
                     epoch->vertex_groups, 1, 1, 256, 1, 1, 0, vs_args))
                  IR_SUBMIT_FAIL("epoch vertex submission");
               if (!epoch->tess_patch_group &&
                   !ir_tess_submit_phases(frame, epoch, commands, tess_work, error))
                  IR_SUBMIT_FAIL("tessellation submission");
               for (unsigned tess_chunk = 0;
                    tess_chunk < MAX2(epoch->continuation_chunks, 1u);
                    tess_chunk++) {
                  if (epoch->continuation_chunks) {
                     void *continue_args[] = {&frame->scratch, &commands,
                                              &tess_chunk};
                     if (!ir_profile_launch(frame, frame->module,
                                            "ir_tess_continue",
                                            epoch->command_count, 1, 1, 1, 1, 1,
                                            0, continue_args))
                        IR_SUBMIT_FAIL("tessellation continuation");
                  }
                  if (epoch->tess_patch_group &&
                      !ir_tess_submit_phases(frame, epoch, commands, tess_work, error))
                     IR_SUBMIT_FAIL("tessellation submission");
                  if (epoch->geometry_groups &&
                      !ir_profile_launch(
                          frame, frame->module, "ir_geometry_kernel",
                          epoch->geometry_groups, 1, 1, 256, 1, 1, 0, gs_args))
                     IR_SUBMIT_FAIL("epoch geometry submission");
                  if (epoch->target->stream_output) {
                     void *so_args[] = {&frame->device, &frame->scratch,
                                        &commands, &epoch->command_count};
                     if (!ir_profile_launch(frame, frame->module,
                                            "ir_stream_output_reserve", 1, 1, 1,
                                            1, 1, 1, 0, so_args))
                        IR_SUBMIT_FAIL("stream output reservation");
                  }
                  if (!plane &&
                      !ir_profile_launch(frame, frame->module,
                                         "ir_setup_kernel", epoch->setup_groups,
                                         1, 1, 256, 1, 1, 0, setup_args))
                     IR_SUBMIT_FAIL("epoch setup submission");
                  if (!plane && epoch->line_stipple &&
                      !ir_profile_launch(frame, frame->module, "ir_line_stipple_prefix",
                                         epoch->setup_groups, 1, 1, 256, 1, 1, 0,
                                         setup_args))
                     IR_SUBMIT_FAIL("line stipple prefix");
                  struct ir_bins bins = epoch->bins;
                  bins.bounds = (void *)((uint8_t *)frame->scratch +
                                         epoch->bin_offsets[0]);
                  bins.counts = (void *)((uint8_t *)frame->scratch +
                                         epoch->bin_offsets[1]);
                  bins.offsets = (void *)((uint8_t *)frame->scratch +
                                          epoch->bin_offsets[2]);
                  bins.tiles = (void *)((uint8_t *)frame->scratch +
                                        epoch->bin_offsets[3]);
                  bins.coarse = (void *)((uint8_t *)frame->scratch +
                                         epoch->bin_offsets[4]);
                  bins.fine = (void *)((uint8_t *)frame->scratch +
                                       epoch->bin_offsets[5]);
                  bins.scan = (void *)((uint8_t *)frame->scratch +
                                       epoch->bin_offsets[6]);
                  struct ir_draw *target = epoch->target;
                  for (unsigned first = 0; first < epoch->primitives;) {
                     bins.first = first;
                     bins.count = MIN2(epoch->primitives - first, IR_BIN_BATCH);
                     bins.chunks = DIV_ROUND_UP(bins.count, IR_BIN_CHUNK);
                     size_t descriptor_offset =
                         epoch->planes + (size_t)(first / IR_BIN_BATCH) *
                                             target->state.layers *
                                             sizeof(struct ir_frame_plane);
                     void *device_planes =
                         (uint8_t *)frame->device + descriptor_offset;
                     void *fs_args[] = {&device_planes};
                     if (plane) {
                        *plane = (struct ir_frame_plane){
                            .arena = frame->device,
                            .scratch = frame->scratch,
                            .commands = commands,
                            .primitives = primitives,
                            .bins = bins,
                            .depth = target->depth,
                            .state = target->state,
                            .error = error,
                            .setup_work = (void *)((uint8_t *)frame->device +
                                                   epoch->setup_work),
                            .setup_groups = epoch->setup_groups,
                        };
                     } else {
                        const struct ir_frame_plane *host_plane =
                            (void *)((uint8_t *)frame->upload.data +
                                     descriptor_offset);
                        unsigned range = first / IR_BIN_BATCH;
                        if (!(range % epoch->bin_ranges)) {
                           unsigned ranges = MIN2(epoch->bin_ranges,
                              DIV_ROUND_UP(epoch->primitives - first, IR_BIN_BATCH));
                           struct ir_frame_plane *bin_planes = malloc(ranges * sizeof(*bin_planes));
                           if (!bin_planes)
                              IR_SUBMIT_FAIL("bin descriptor allocation");
                           for (unsigned i = 0; i < ranges; i++)
                              bin_planes[i] = host_plane[i * target->state.layers];
                           /* Multilayer epochs retain one range slot. */
                           bool built = ir_bins_build(frame, device_planes, bin_planes, ranges);
                           free(bin_planes);
                           if (!built)
                              IR_SUBMIT_FAIL("bin submission");
                        } else {
                           first += bins.count;
                           continue;
                        }
                        if (!ir_profile_launch(
                                frame, frame->module, "ir_raster_kernel",
                                bins.tiles_x, bins.tiles_y,
                                target->state.layers, 16 * bins.tile_height, 1,
                                1,
                                ir_raster_tile_bytes(bins.tile_words,
                                                     bins.tile_height),
                                fs_args))
                           IR_SUBMIT_FAIL("epoch raster submission");
                     }
                     first += bins.count;
                  }
               }
               if (epoch->indirect && epoch->tess_groups) {
                  void *base_args[] = {&frame->device, &frame->scratch, &commands};
                  if (!ir_profile_launch(frame, frame->module, "ir_tess_indirect_generated_base",
                                         epoch->command_count, 1, 1, 1, 1, 1, 0, base_args))
                     IR_SUBMIT_FAIL("tessellation generated primitive carry");
               }
               if (epoch->indirect) {
                  void *done = (uint8_t *)frame->device + epoch->indirect +
                               offsetof(struct ir_indirect, done);
                  int64_t wait_start = frame->profile.enabled ? os_time_get_nano() : 0;
                  if (!ir_hip_copy_d2h(hip, &indirect_done, done, sizeof(indirect_done)))
                     IR_SUBMIT_FAIL("indirect continuation");
                  if (frame->profile.enabled) {
                     frame->profile.indirect_batches++;
                     frame->profile.indirect_wait_ns += os_time_get_nano() - wait_start;
                  }
               }
            } while (epoch->indirect && !indirect_done);
         }
      }
      if (capture) {
         if (!replay) {
            frame->graph = ir_hip_graph_end(hip);
            if (!frame->graph)
               IR_SUBMIT_FAIL("frame graph compilation");
            memcpy(frame->graph_key, graph_key, sizeof(graph_key));
            frame->graph_kernels = frame->profile.launches;
         }
         if (!ir_hip_graph_launch(frame->graph))
            IR_SUBMIT_FAIL("frame graph replay");
         if (frame->profile.enabled) {
            frame->profile.launches = frame->graph_kernels;
            frame->profile.graph_launches = 1;
         }
      }
      if (!plane && !ir_hip_copy_d2h_async(hip, frame->host, error, sizeof(uint32_t)))
         IR_SUBMIT_FAIL("frame status submission");
   }
   util_dynarray_fini(&variants);
   util_dynarray_fini(&epochs);
   if (plane)
      return;
   struct pipe_fence_handle *f = CALLOC_STRUCT(pipe_fence_handle);
   if (!f)
      IR_SUBMIT_FAIL("fence allocation");
   pipe_reference_init(&f->reference, 1);
   f->event = ir_hip_event_record(hip);
   if (!f->event) {
      FREE(f);
      IR_SUBMIT_FAIL("frame event submission");
   }
   if (pending) {
      if (frame->profile.enabled)
         frame->profile.submit_ns = os_time_get_nano() - submit_start;
      ir_fence_reference(pipe->screen, &frame->fence, f);
      ctx->current_frame = (ctx->current_frame + 1) % ARRAY_SIZE(ctx->frames);
   }
   if (fence)
      ir_fence_reference(pipe->screen, fence, f);
   ir_fence_reference(pipe->screen, &f, NULL);
   return;
device_lost:
   /* Failed queue work is not successful rendering. Stop submitting immediately;
    * the reset callback reports UNKNOWN and fences remain unfulfilled. */
   util_dynarray_fini(&variants);
   util_dynarray_fini(&epochs);
   if (fence)
      ir_fence_reference(pipe->screen, fence, NULL);
#undef IR_SUBMIT_FAIL
}

static void
ir_submit(struct ir_context *ctx, struct pipe_fence_handle **fence)
{
   ir_submit_execute(ctx, fence, NULL, NULL);
}

/* Bound the first package to independent, single-epoch frame planes. Shared
 * immutable mesh/texture reads are allowed; imported aliases use resource_alias.
 * No frame waits for a batch window; only work already recorded is eligible.
 */
static bool
ir_batch_eligible(struct ir_context *ctx, struct ir_bins *shape)
{
   struct ir_frame *frame = &ctx->frames[ctx->current_frame];
   if (ctx->robust || frame->fence || ctx->active_occlusion || ctx->active_primitive_queries)
      return false;
   ir_finish_clears(frame);
   struct ir_draw *target = NULL;
   unsigned primitives = 0;
   util_dynarray_foreach(&frame->commands, struct ir_command, cmd) {
      if (cmd->compute)
         return false;
      if (cmd->draw) {
         if (!target)
            target = &cmd->d;
         if (cmd->d.program->gs || cmd->d.indirect || cmd->d.stream_output ||
             cmd->d.state.layers != 1 ||
             !ir_epoch_target_equal(target, &cmd->d) ||
             ir_epoch_dependency(frame, target, &cmd->d) ||
             cmd->d.state.occlusion || cmd->d.state.generated_primitives ||
             !cmd->d.instances || cmd->d.instances > IR_BIN_BATCH ||
             cmd->d.state.triangle_count > IR_BIN_BATCH / cmd->d.instances)
            return false;
         unsigned count = cmd->d.instances * cmd->d.state.triangle_count;
         if (count > IR_BIN_BATCH - primitives)
            return false;
         primitives += count;
      }
   }
   if (!target)
      return false;
   struct ir_command *head = util_dynarray_element(&frame->commands, struct ir_command, 0);
   if (!head->draw && (util_dynarray_num_elements(&frame->commands, struct ir_command) < 2 ||
       !util_dynarray_element(&frame->commands, struct ir_command, 1)->draw))
      return false;
   util_dynarray_foreach(&frame->commands, struct ir_command, cmd) {
      if (!cmd->draw) {
         if (!ir_epoch_clear_compatible(frame, cmd, target) ||
             cmd->clear.batch.commands > IR_BIN_BATCH - primitives)
            return false;
         primitives += cmd->clear.batch.commands;
      }
   }
   unsigned words = 0;
   for (unsigned rt = 0; rt < target->state.nr_cbufs; rt++)
      words += MAX2(target->state.cbufs[rt].bytes / 4, 1);
   *shape = (struct ir_bins){.tile_height = IR_RASTER_TILE_HEIGHT,
      .tile_words = (words + 2) * target->state.sample_count + target->state.nr_cbufs};
   shape->tile_height = ir_raster_tile_height(target->state.width, target->state.height,
                                              shape->tile_words);
   shape->tiles_x = DIV_ROUND_UP(target->state.width, 16);
   shape->tiles_y = DIV_ROUND_UP(target->state.height, shape->tile_height);
   return true;
}

/* Resource references added while recording vertex/UBO/sampler inputs are
 * reads. All other references (clear targets, attachments, query counters) are
 * writes. Preserve duplicates: a sampled resource may also be an attachment.
 */
static bool
ir_batch_reference_reads(struct ir_frame *frame, unsigned index)
{
   util_dynarray_foreach(&frame->commands, struct ir_command, cmd) {
      if (cmd->draw && index >= cmd->d.read_start && index < cmd->d.read_end)
         return true;
   }
   return false;
}

static bool
ir_batch_disjoint(struct ir_frame *a, struct ir_frame *b)
{
   unsigned i = 0;
   util_dynarray_foreach(&a->resources, struct pipe_resource *, x) {
      unsigned j = 0;
      bool read = ir_batch_reference_reads(a, i++);
      util_dynarray_foreach(&b->resources, struct pipe_resource *, y) {
         bool other_read = ir_batch_reference_reads(b, j++);
         if (!(read && other_read) && ir_resource_alias(*x, *y))
            return false;
      }
   }
   return true;
}

static void
ir_submit_batch(struct ir_context *ctx, struct pipe_fence_handle **fence)
{
   enum { MAX_PLANES = 8 };
   struct ir_context *contexts[MAX_PLANES] = {ctx};
   struct ir_frame *frames[MAX_PLANES] = {&ctx->frames[ctx->current_frame]};
   struct ir_frame_plane planes[MAX_PLANES];
   struct ir_bins shape;
   struct ir_screen *screen = ir_screen(ctx->base.screen);
   struct ir_hip *hip = screen->hip;
   if (ir_hip_device_reset(hip)) {
      if (fence)
         ir_fence_reference(ctx->base.screen, fence, NULL);
      return;
   }
   unsigned count = 1;
   uint64_t tiles = 0;
   if (!debug_get_bool_option("INSTINCT_BATCH", true) ||
       !ir_batch_eligible(ctx, &shape)) {
      ir_submit(ctx, fence);
      return;
   }
   tiles = (uint64_t)shape.tiles_x * shape.tiles_y;
   struct util_dynarray variants = UTIL_DYNARRAY_INIT;
   ir_frame_module(ctx, frames[0], &variants);
   util_dynarray_fini(&variants);
   if (ir_hip_device_reset(hip)) {
      if (fence) ir_fence_reference(ctx->base.screen, fence, NULL);
      return;
   }
   for (struct ir_context *other = *ir_context_list(screen); other && count < MAX_PLANES;
        other = other->next) {
      struct ir_bins candidate;
      if (other == ctx || !ir_batch_eligible(other, &candidate) ||
          shape.tile_height != candidate.tile_height || shape.tile_words != candidate.tile_words)
         continue;
      /* Bound grid padding rather than admitting one large camera alongside
       * arbitrarily many tiny planes. Equal-size batches have no padding.
       */
      uint64_t candidate_tiles = (uint64_t)candidate.tiles_x * candidate.tiles_y;
      uint64_t grid_tiles = (uint64_t)MAX2(shape.tiles_x, candidate.tiles_x) *
                            MAX2(shape.tiles_y, candidate.tiles_y);
      if (grid_tiles * (count + 1) > 2 * (tiles + candidate_tiles))
         continue;
      struct ir_frame *frame = &other->frames[other->current_frame];
      bool independent = true;
      for (unsigned i = 0; i < count; i++)
         independent &= ir_batch_disjoint(frames[i], frame);
      /* Do not opportunistically advance a candidate past any other recorder's
       * pending resource users. Dependency/interop paths still use ir_submit.
       */
      for (struct ir_context *pending = *ir_context_list(screen); pending; pending = pending->next) {
         if (pending == other || pending == ctx)
            continue;
         struct ir_frame *recorded = &pending->frames[pending->current_frame];
         if (!recorded->fence && (recorded->commands.size || recorded->clears.size))
            independent &= ir_batch_disjoint(frame, recorded);
      }
      if (!independent)
         continue;
      /* Only recorded independent planes participate in the prospective union.
       * Their shaders are collected below without admitting individual compiles.
       */
      contexts[count] = other;
      frames[count++] = frame;
      tiles += candidate_tiles;
      shape.tiles_x = MAX2(shape.tiles_x, candidate.tiles_x);
      shape.tiles_y = MAX2(shape.tiles_y, candidate.tiles_y);
   }
   if (count == 1) {
      ir_submit(ctx, fence);
      return;
   }
   struct util_dynarray aggregate_variants = UTIL_DYNARRAY_INIT;
   struct ir_compile_plan plan = {.variants = &aggregate_variants};
   struct pipe_fence_handle *f = NULL;
#define IR_BATCH_FAIL(message) do { \
   if (ir_hip_device_reset(hip)) goto device_lost; \
   ir_reject(message); \
} while (0)
   unsigned char frame_keys[MAX_PLANES][BLAKE3_OUT_LEN];
   bool mixed = false;
   for (unsigned i = 0; i < count; i++) {
      struct util_dynarray candidate_variants = UTIL_DYNARRAY_INIT;
      ir_frame_variants(frames[i], &candidate_variants, frame_keys[i]);
      mixed |= memcmp(frames[0]->module_key, frame_keys[i], BLAKE3_OUT_LEN) != 0;
      util_dynarray_foreach(&candidate_variants, struct ir_shader *, shader)
         util_dynarray_append(&aggregate_variants, *shader);
      util_dynarray_fini(&candidate_variants);
   }
   if (mixed) {
      ir_variants_key(&aggregate_variants, plan.key);
      plan.module = ir_module_get(screen, &aggregate_variants, plan.key, false);
      if (ir_hip_device_reset(hip)) goto device_lost;
      if (!plan.module) {
         /* Never wait for union compilation. Cold frames retain the existing
          * exact-set batching policy and their original module identities.
          */
         unsigned keep = 1;
         ir_batch_eligible(contexts[0], &shape);
         tiles = (uint64_t)shape.tiles_x * shape.tiles_y;
         for (unsigned i = 1; i < count; i++) {
            if (memcmp(frames[0]->module_key, frame_keys[i], BLAKE3_OUT_LEN))
               continue;
            struct ir_bins selected;
            if (!ir_batch_eligible(contexts[i], &selected))
               IR_BATCH_FAIL("cold batch eligibility changed");
            uint64_t selected_tiles = (uint64_t)selected.tiles_x * selected.tiles_y;
            uint64_t grid_tiles = (uint64_t)MAX2(shape.tiles_x, selected.tiles_x) *
                                  MAX2(shape.tiles_y, selected.tiles_y);
            if (grid_tiles * (keep + 1) > 2 * (tiles + selected_tiles))
               continue;
            contexts[keep] = contexts[i];
            frames[keep++] = frames[i];
            tiles += selected_tiles;
            shape.tiles_x = MAX2(shape.tiles_x, selected.tiles_x);
            shape.tiles_y = MAX2(shape.tiles_y, selected.tiles_y);
         }
         count = keep;
      }
   }
   if (count == 1) {
      ir_hip_module_destroy_complete(plan.module);
      util_dynarray_fini(&aggregate_variants);
      ir_submit(ctx, fence);
      return;
   }
   for (unsigned i = 0; i < count; i++) {
      ir_submit_execute(contexts[i], NULL, &planes[i], plan.module ? &plan : NULL);
      if (ir_hip_device_reset(hip)) goto device_lost;
   }
   ir_hip_module_destroy_complete(plan.module);
   plan.module = NULL;
   util_dynarray_fini(&aggregate_variants);
   /* Reserved beyond upload.size: never mutate bytes in an in-flight upload. */
   size_t offset = frames[0]->upload.size;
   /* The descriptor is owned by the first frame slot, retained through the
    * shared completion event. Each other slot owns its arena/module/resources.
    */
   memcpy((uint8_t *)frames[0]->host + offset, planes, count * sizeof(planes[0]));
   void *device_planes = (uint8_t *)frames[0]->device + offset;
   if (!ir_hip_copy_h2d_async(hip, device_planes,
                            (uint8_t *)frames[0]->host + offset, count * sizeof(planes[0])))
      IR_BATCH_FAIL("batch descriptor upload");
   if (frames[0]->profile.enabled) {
      frames[0]->profile.uploads++;
      frames[0]->profile.upload_bytes += count * sizeof(planes[0]);
   }
   void *args[] = {&device_planes};
   unsigned setup_groups = 0;
   bool line_stipple = false;
   for (unsigned i = 0; i < count; i++) {
      setup_groups = MAX2(setup_groups, planes[i].setup_groups);
      util_dynarray_foreach(&frames[i]->commands, struct ir_command, cmd)
         line_stipple |= cmd->draw && cmd->d.state.line_stipple_factor &&
                         (cmd->d.state.primitive_kind == IR_PRIMITIVE_LINE ||
                          cmd->d.state.fill_front == PIPE_POLYGON_MODE_LINE || cmd->d.state.fill_back == PIPE_POLYGON_MODE_LINE);
   }
   if (!ir_profile_launch(frames[0], frames[0]->module, "ir_setup_kernel",
                          setup_groups, 1, count, 256, 1, 1, 0, args))
      IR_BATCH_FAIL("batch setup submission");
   if (line_stipple && !ir_profile_launch(frames[0], frames[0]->module, "ir_line_stipple_prefix",
                          setup_groups, 1, count, 256, 1, 1, 0, args))
      IR_BATCH_FAIL("batch line stipple prefix");
   if (!ir_bins_build(frames[0], device_planes, planes, count))
      IR_BATCH_FAIL("batch bin submission");
   if (!ir_profile_launch(frames[0], frames[0]->module, "ir_raster_kernel",
                          shape.tiles_x, shape.tiles_y, count,
                          16 * shape.tile_height, 1, 1,
                          ir_raster_tile_bytes(shape.tile_words, shape.tile_height), args))
      IR_BATCH_FAIL("batch raster submission");
   for (unsigned i = 0; i < count; i++) {
      if (!ir_hip_copy_d2h_async(hip, frames[i]->host, frames[i]->device, sizeof(uint32_t)))
         IR_BATCH_FAIL("batch frame status submission");
   }
   f = CALLOC_STRUCT(pipe_fence_handle);
   if (!f)
      IR_BATCH_FAIL("batch fence allocation");
   pipe_reference_init(&f->reference, 1);
   f->event = ir_hip_event_record(hip);
   if (!f->event)
      IR_BATCH_FAIL("batch completion event");
   if (ir_hip_device_reset(hip)) goto device_lost;
   for (unsigned i = 0; i < count; i++) {
      ir_fence_reference(ctx->base.screen, &frames[i]->fence, f);
      contexts[i]->current_frame = (contexts[i]->current_frame + 1) % ARRAY_SIZE(contexts[i]->frames);
      if (frames[i]->profile.enabled)
         frames[i]->profile.submit_ns = os_time_get_nano() - frames[i]->profile.submit_start;
   }
   if (frames[0]->profile.enabled)
      fprintf(stderr, "instinct batch planes=%u setup_dispatches=1 bin_dispatches=shared raster_dispatches=1 screen=%p context=%p\n", count, screen, ctx);
   if (fence)
      ir_fence_reference(ctx->base.screen, fence, f);
   ir_fence_reference(ctx->base.screen, &f, NULL);
   return;
device_lost:
   /* No slot is published as completed before every plane's status copy and
    * the shared event succeed. Failed batches keep all frame-owned resources
    * until loss-aware recycling; never consume an uninitialized descriptor.
    */
   ir_hip_module_destroy_complete(plan.module);
   util_dynarray_fini(&aggregate_variants);
   if (f) {
      ir_hip_event_destroy(f->event);
      FREE(f);
   }
   if (fence)
      ir_fence_reference(ctx->base.screen, fence, NULL);
#undef IR_BATCH_FAIL
}

static void
ir_flush(struct pipe_context *pipe, struct pipe_fence_handle **fence,
         unsigned flags)
{
   struct ir_screen *screen = ir_screen(pipe->screen);
   simple_mtx_lock(screen->submit_mutex);
   ir_submit_batch(ir_context(pipe), fence);
   simple_mtx_unlock(screen->submit_mutex);
}

/* Conservatively order mutations against every context's recorded users. */
static void
ir_submit_users_except(struct ir_screen *screen, struct pipe_resource *a,
                       struct pipe_resource *b, struct ir_context *exclude)
{
   for (struct ir_context *ctx = *ir_context_list(screen); ctx; ctx = ctx->next) {
      struct ir_frame *frame = &ctx->frames[ctx->current_frame];
      if (ctx == exclude || frame->fence)
         continue;
      util_dynarray_foreach(&frame->resources, struct pipe_resource *, res) {
         if (ir_resource_alias(*res, a) || ir_resource_alias(*res, b)) {
            ir_submit(ctx, NULL);
            break;
         }
      }
   }
}

static void
ir_submit_users(struct ir_screen *screen, struct pipe_resource *a,
                struct pipe_resource *b)
{
   ir_submit_users_except(screen, a, b, NULL);
}

static void
ir_flush_resource(struct pipe_context *pipe, struct pipe_resource *resource)
{
   struct ir_screen *screen = ir_screen(pipe->screen);
   simple_mtx_lock(screen->submit_mutex);
   ir_submit_users(screen, resource, NULL);
   simple_mtx_unlock(screen->submit_mutex);
}

/* Reuse MesaGLInteropEGLExportObject's versioned driver-data channel. */
static uint32_t
ir_interop_export(struct pipe_screen *pscreen, struct pipe_resource *pres,
                  uint32_t size, void *data, bool *need_export_dmabuf)
{
   if (size < sizeof(struct instinct_interop) || !data)
      return 0;
   struct instinct_interop *interop = data;
   if (interop->version != INSTINCT_INTEROP_VERSION)
      return 0;
   *need_export_dmabuf = false;
   interop->status = -1;
   struct ir_resource *res = ir_resource(pres);
   struct ir_screen *screen = ir_screen(pscreen);
   if (!res->memory || interop->operation > INSTINCT_INTEROP_RELEASE ||
       interop->level > pres->last_level || interop->reserved ||
       res->layer[interop->level] > UINT32_MAX)
      return sizeof(*interop);
   void *stream = (void *)(uintptr_t)interop->stream;
   if (interop->operation != INSTINCT_INTEROP_QUERY &&
       !ir_hip_stream_valid(screen->hip, stream,
                            (void *)(uintptr_t)interop->runtime))
      return sizeof(*interop);
   simple_mtx_lock(screen->submit_mutex);
   if (ir_hip_device_reset(screen->hip)) goto out;
   if (interop->operation != INSTINCT_INTEROP_QUERY) {
      ir_submit_users(screen, pres, NULL);
      if (!ir_hip_external_stream(screen->hip, stream,
                                  interop->operation == INSTINCT_INTEROP_ACQUIRE))
         goto out;
   }
   interop->allocation_offset = res->memory_offset + res->offset[interop->level];
   interop->size = (uint64_t)res->layer[interop->level] *
      MAX2(pres->array_size, u_minify(pres->depth0, interop->level));
   interop->row_stride = res->stride[interop->level];
   interop->layer_stride = res->layer[interop->level];
   interop->sample_count = MAX2(pres->nr_samples, 1);
   interop->status = 0;
out:
   simple_mtx_unlock(screen->submit_mutex);
   return sizeof(*interop);
}

static bool
ir_resource_get_handle(struct pipe_screen *pscreen, struct pipe_context *pipe,
                        struct pipe_resource *pres, struct winsys_handle *handle,
                        unsigned usage)
{
   struct ir_resource *res = ir_resource(pres);
   if (!res->memory || handle->type != WINSYS_HANDLE_TYPE_FD ||
       handle->plane || handle->layer || res->memory_offset > UINT_MAX ||
       res->layer[0] > UINT32_MAX)
      return false;
   struct ir_screen *screen = ir_screen(pscreen);
   simple_mtx_lock(screen->submit_mutex);
   ir_submit_users(screen, pres, NULL);
   int fd = ir_hip_memory_export(res->memory->memory);
   simple_mtx_unlock(screen->submit_mutex);
   if (fd < 0)
      return false;
   handle->handle = fd;
   handle->offset = res->memory_offset;
   handle->stride = res->stride[0];
   handle->array_stride = res->layer[0];
   size_t allocation_size;
   ir_hip_memory_address(res->memory->memory, &allocation_size);
   handle->size = allocation_size;
   handle->modifier = 0; /* DRM_FORMAT_MOD_LINEAR */
   return true;
}

static bool ir_check_render_condition(struct pipe_context *pipe);

static void
ir_record_clear(struct pipe_context *pipe, struct pipe_resource *pres,
                unsigned level, const struct pipe_box *box,
                const void *value, const void *mask)
{
   if (!pres || box->width <= 0 || box->height <= 0 || box->depth <= 0)
      return;
   struct ir_screen *screen = ir_screen(pipe->screen);
   simple_mtx_lock(screen->submit_mutex);
   if (ir_context_device_lost(ir_context(pipe))) {
      simple_mtx_unlock(screen->submit_mutex);
      return;
   }
   struct ir_frame *frame = ir_recording_frame(ir_context(pipe));
   int64_t record_start = frame->profile.enabled ? os_time_get_nano() : 0;
   struct ir_resource *res = ir_resource(pres);
   unsigned bytes = ir_bytes_per_element(pres);
   struct ir_hip_clear_cmd clear = {
      .dst = (uint8_t *)res->device + res->offset[level],
      .row_stride = res->stride[level], .layer_stride = res->layer[level],
      .x = box->x, .y = box->y, .z = box->z,
      .width = box->width, .height = box->height, .depth = box->depth,
      .element_bytes = bytes,
      .sample_count = MAX2(pres->nr_samples, 1),
   };
   memcpy(clear.value, value, bytes);
   if (mask)
      memcpy(clear.mask, mask, bytes);
   else
      memset(clear.mask, 0xff, bytes);
   struct ir_hip_clear_cmd *cmd =
      util_dynarray_grow(&frame->clears, struct ir_hip_clear_cmd, 1);
   if (!cmd)
      ir_reject("clear record allocation");
   *cmd = clear;
   ir_frame_reference(frame, pres);
   if (frame->profile.enabled) {
      frame->profile.clears++;
      frame->profile.record_ns += os_time_get_nano() - record_start;
   }
   simple_mtx_unlock(screen->submit_mutex);
}

/*
 * Bits of a packed depth/stencil value that a clear touches.  A float depth
 * value uses every bit, not just the representation of 1.0.
 */
static uint64_t
ir_zs_clear_mask(enum pipe_format format, unsigned buffers,
                 uint8_t stencil_mask)
{
   uint64_t mask = 0;

   if (buffers & PIPE_CLEAR_DEPTH) {
      mask |= util_pack64_z_stencil(format, 1.0, 0);
      if (format == PIPE_FORMAT_Z32_FLOAT ||
          format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT)
         mask |= UINT32_MAX;
   }
   if (buffers & PIPE_CLEAR_STENCIL)
      mask |= util_pack64_z_stencil(format, 0.0, stencil_mask);

   return mask;
}

static void
ir_clear_render_target(struct pipe_context *pipe, struct pipe_surface *surf,
                       const union pipe_color_union *color,
                       unsigned dstx, unsigned dsty,
                       unsigned width, unsigned height, bool render_condition)
{
   if (render_condition && !ir_check_render_condition(pipe))
      return;

   union util_color packed;
   struct pipe_box box = {
      .x = dstx,
      .y = dsty,
      .z = surf->first_layer,
      .width = width,
      .height = height,
      .depth = surf->last_layer - surf->first_layer + 1,
   };

   util_pack_color_union(surf->format, &packed, color);
   ir_record_clear(pipe, surf->texture, surf->level, &box, &packed, NULL);
}

static void
ir_clear_depth_stencil(struct pipe_context *pipe, struct pipe_surface *surf,
                       unsigned clear_flags, double depth, unsigned stencil,
                       unsigned dstx, unsigned dsty,
                       unsigned width, unsigned height, bool render_condition)
{
   if (render_condition && !ir_check_render_condition(pipe))
      return;

   uint64_t value = util_pack64_z_stencil(surf->format, depth, stencil);
   uint64_t mask = ir_zs_clear_mask(surf->format, clear_flags, 0xff);
   struct pipe_box box = {
      .x = dstx,
      .y = dsty,
      .z = surf->first_layer,
      .width = width,
      .height = height,
      .depth = surf->last_layer - surf->first_layer + 1,
   };

   ir_record_clear(pipe, surf->texture, surf->level, &box, &value, &mask);
}

static void
ir_clear(struct pipe_context *pipe, unsigned buffers, uint32_t color_mask,
         uint8_t stencil_mask, const struct pipe_scissor_state *scissor,
         const union pipe_color_union *color, double depth, unsigned stencil)
{
   if (!ir_check_render_condition(pipe))
      return;

   struct ir_context *ctx = ir_context(pipe);
   unsigned minx = scissor ? scissor->minx : 0;
   unsigned miny = scissor ? scissor->miny : 0;
   unsigned maxx = scissor ? MIN2(scissor->maxx, ctx->fb.width) : ctx->fb.width;
   unsigned maxy = scissor ? MIN2(scissor->maxy, ctx->fb.height) : ctx->fb.height;

   if (minx >= maxx || miny >= maxy)
      return;

   for (unsigned i = 0; i < ctx->fb.nr_cbufs; i++) {
      struct pipe_surface *surf = &ctx->fb.cbufs[i];
      union util_color packed, mask;
      union pipe_color_union selected = {0};
      struct pipe_box box = {
         .x = minx,
         .y = miny,
         .z = surf->first_layer,
         .width = maxx - minx,
         .height = maxy - miny,
         .depth = surf->last_layer - surf->first_layer + 1,
      };

      if (!(buffers & (PIPE_CLEAR_COLOR0 << i)) || !surf->texture)
         continue;

      /* Per-channel write mask, as all-ones/all-zeros in the packed format. */
      for (unsigned c = 0; c < 4; c++)
         selected.f[c] = (color_mask >> (4 * i + c)) & 1 ? 1.0f : 0.0f;
      util_pack_color_union(surf->format, &packed, color);
      { /* Storage bits, not the encoding of 1 (also covers packed/SNORM). */
         const struct util_format_description *desc = util_format_description(surf->format);
         memset(&mask, 0, sizeof(mask));
         for (unsigned c = 0; c < 4; c++) {
            unsigned channel = desc->swizzle[c];
            if (selected.f[c] && channel < 4) {
               unsigned shift = desc->channel[channel].shift;
               for (unsigned bit = 0; bit < desc->channel[channel].size; bit++)
                  ((uint8_t *)&mask)[(shift + bit) / 8] |= 1u << ((shift + bit) % 8);
            }
         }
      }
      ir_record_clear(pipe, surf->texture, surf->level, &box, &packed, &mask);
   }

   if ((buffers & PIPE_CLEAR_DEPTHSTENCIL) && ctx->fb.zsbuf.texture) {
      struct pipe_surface *surf = &ctx->fb.zsbuf;
      uint64_t value = util_pack64_z_stencil(surf->format, depth, stencil);
      uint64_t mask = ir_zs_clear_mask(surf->format, buffers, stencil_mask);
      struct pipe_box box = {
         .x = minx,
         .y = miny,
         .z = surf->first_layer,
         .width = maxx - minx,
         .height = maxy - miny,
         .depth = surf->last_layer - surf->first_layer + 1,
      };

      ir_record_clear(pipe, surf->texture, surf->level, &box, &value, &mask);
   }
}

/*
 * Transfers
 */

/*
 * Unmap uploads the whole mapped box, so the staging copy must hold the
 * current contents unless the caller promises to overwrite them.  Skipping
 * this for write-only maps clobbers the bytes the caller did not touch with
 * uninitialized pinned memory.
 */
static bool
ir_map_needs_readback(unsigned usage)
{
   if (usage & PIPE_MAP_READ)
      return true;

   return (usage & PIPE_MAP_WRITE) &&
          !(usage & (PIPE_MAP_DISCARD_RANGE |
                     PIPE_MAP_DISCARD_WHOLE_RESOURCE));
}

/* Each slot owns its pinned bytes and any upload destination until completion.
 * Extra slots cover overlapping maps without moving pointers already returned.
 */
static void
ir_staging_finish(struct ir_staging *slot)
{
   if (slot->event) {
      if (!ir_hip_event_ready(slot->event) &&
          !ir_hip_event_wait(slot->event, OS_TIMEOUT_INFINITE) &&
          !ir_hip_event_device_reset(slot->event))
         ir_reject("staging completion failure");
      ir_hip_event_destroy(slot->event);
      slot->event = NULL;
   }
   pipe_resource_reference(&slot->resource, NULL);
}

static struct ir_staging *
ir_staging_acquire(struct ir_context *ctx, size_t bytes)
{
   struct ir_staging *slot = NULL;
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->staging); i++) {
      unsigned index = (ctx->next_staging + i) % ARRAY_SIZE(ctx->staging);
      if (!ctx->staging[index].mapped) {
         slot = &ctx->staging[index];
         ctx->next_staging = (index + 1) % ARRAY_SIZE(ctx->staging);
         break;
      }
   }
   if (ir_context_device_lost(ctx))
      return NULL;
   if (!slot) {
      for (slot = ctx->extra_staging; slot; slot = slot->next) {
         if (!slot->mapped)
            break;
      }
      if (!slot) {
         slot = CALLOC_STRUCT(ir_staging);
         if (!slot)
            return NULL;
         slot->next = ctx->extra_staging;
         ctx->extra_staging = slot;
      }
   }
   ir_staging_finish(slot);
   if (ir_context_device_lost(ctx))
      return NULL;
   if (slot->capacity < bytes) {
      ir_hip_free_pinned_complete(ir_device(&ctx->base), slot->data);
      slot->data = NULL;
      slot->capacity = 0;
      size_t capacity = bytes <= SIZE_MAX / 2 ? MAX2(bytes * 2, 4096) : bytes;
      slot->data = ir_hip_alloc_pinned(ir_device(&ctx->base), capacity);
      if (!slot->data)
         return NULL;
      slot->capacity = capacity;
   }
   slot->mapped = true;
   return slot;
}

static void
ir_staging_destroy(struct ir_hip *hip, struct ir_staging *slot)
{
   ir_staging_finish(slot);
   ir_hip_free_pinned_complete(hip, slot->data);
}

/* Direct transfers retain the resource, never a staging-ring slot. Persistent
 * noncoherent requests deliberately get stronger coherent storage, so explicit
 * range flushes and MAPPED_BUFFER barriers need no copy/cache invalidation.
 */
static void *
ir_transfer_map_coherent(struct pipe_context *pipe, struct pipe_resource *pres,
                         unsigned usage, const struct pipe_box *box,
                         struct pipe_transfer **out_transfer)
{
   struct ir_resource *res = ir_resource(pres);
   if (box->x < 0 || (unsigned)box->x > pres->width0 ||
       (unsigned)box->width > pres->width0 - box->x ||
       box->y || box->z || box->height != 1 || box->depth != 1 ||
       ((usage & PIPE_MAP_DONTBLOCK) && !(usage & PIPE_MAP_UNSYNCHRONIZED)))
      return NULL;
   struct ir_transfer *trans = CALLOC_STRUCT(ir_transfer);
   if (!trans)
      return NULL;
   pipe_resource_reference(&trans->base.resource, pres);
   trans->base.usage = usage;
   trans->base.box = *box;
   trans->base.stride = box->width;
   trans->base.layer_stride = box->width;
   trans->data = (uint8_t *)res->host + box->x;

   struct ir_screen *screen = ir_screen(pipe->screen);
   simple_mtx_lock(screen->submit_mutex);
   bool ready = !ir_hip_device_reset(screen->hip);
   if (ready && !(usage & PIPE_MAP_UNSYNCHRONIZED)) {
      ir_submit_users(screen, pres, NULL);
      /* Submission alone orders GPU copies, but does not make CPU access safe.
       * Wait even for write/discard: the allocation cannot be renamed while
       * persistent pointers exist. Stream completion also covers prior copies.
       */
      ready = !ir_hip_device_reset(screen->hip) &&
              ir_hip_synchronize(screen->hip);
      if (ready)
         ir_check_completed(screen);
   }
   ready = ready && !ir_hip_device_reset(screen->hip);
   simple_mtx_unlock(screen->submit_mutex);
   if (!ready) {
      pipe_resource_reference(&trans->base.resource, NULL);
      FREE(trans);
      return NULL;
   }
   atomic_thread_fence(memory_order_seq_cst);
   *out_transfer = &trans->base;
   return trans->data;
}

static void *
ir_transfer_map(struct pipe_context *pipe, struct pipe_resource *pres,
                unsigned level, unsigned usage, const struct pipe_box *box,
                struct pipe_transfer **out_transfer)
{
   if (ir_context_device_lost(ir_context(pipe)))
      return NULL;
   struct ir_resource *res = ir_resource(pres);
   struct ir_transfer *trans;
   unsigned bpp = ir_bytes_per_element(pres);
   if (pres->nr_samples > 1 || box->width <= 0 || box->height <= 0 || box->depth <= 0)
      return NULL;
   if (((usage & PIPE_MAP_PERSISTENT) &&
        (!(pres->flags & PIPE_RESOURCE_FLAG_MAP_PERSISTENT) || !res->host)) ||
       ((usage & PIPE_MAP_COHERENT) &&
        !(pres->flags & PIPE_RESOURCE_FLAG_MAP_COHERENT)))
      return NULL;
   if (res->host) {
      if (level)
         return NULL;
      return ir_transfer_map_coherent(pipe, pres, usage, box, out_transfer);
   }
   if (usage & PIPE_MAP_DONTBLOCK)
      return NULL;
   size_t stride = (size_t)box->width * bpp;
   if (!stride || stride > UINT_MAX || (size_t)box->height > SIZE_MAX / stride)
      return NULL;
   size_t layer_stride = stride * box->height;
   if ((size_t)box->depth > SIZE_MAX / layer_stride)
      return NULL;

   trans = CALLOC_STRUCT(ir_transfer);
   if (!trans)
      return NULL;

   pipe_resource_reference(&trans->base.resource, pres);
   trans->base.level = level;
   trans->base.usage = usage;
   trans->base.box = *box;
   trans->base.stride = stride;
   trans->base.layer_stride = layer_stride;

   size_t bytes = layer_stride * box->depth;
   unsigned alignment = MAX2(pipe->screen->caps.min_map_buffer_alignment, 1);
   unsigned padding = pres->target == PIPE_BUFFER ? box->x % alignment : 0;
   if (bytes > SIZE_MAX - padding) {
      pipe_resource_reference(&trans->base.resource, NULL);
      FREE(trans);
      return NULL;
   }
   trans->staging = ir_staging_acquire(ir_context(pipe), bytes + padding);
   if (!trans->staging) {
      pipe_resource_reference(&trans->base.resource, NULL);
      FREE(trans);
      return NULL;
   }

   trans->data = (uint8_t *)trans->staging->data + padding;
   struct ir_screen *screen = ir_screen(pipe->screen);
#define IR_MAP_FAIL(message) do {    if (ir_context_device_lost(ir_context(pipe))) goto device_lost_locked;    ir_reject(message); } while (0)
   simple_mtx_lock(screen->submit_mutex);
   struct ir_hip_event *read_done = NULL;
   if (!(usage & PIPE_MAP_UNSYNCHRONIZED))
      ir_submit_users(screen, pres, NULL);
   if (ir_context_device_lost(ir_context(pipe))) goto device_lost_locked;
   if (ir_map_needs_readback(usage)) {
      for (int z = 0; z < box->depth; z++) {
         size_t offset = ir_resource_offset(res, level, box->x, box->y,
                                            box->z + z);

         if (!ir_hip_copy2d_d2h_async(ir_device(pipe),
                                     (uint8_t *)trans->data +
                                        z * trans->base.layer_stride,
                                     trans->base.stride,
                                     (uint8_t *)res->device + offset,
                                     res->stride[level], trans->base.stride,
                                     box->height))
            IR_MAP_FAIL("readback failure");
      }
      read_done = ir_hip_event_record(ir_device(pipe));
      if (!read_done)
         IR_MAP_FAIL("readback completion event");
   }
   simple_mtx_unlock(screen->submit_mutex);
   if (read_done) {
      if (!ir_hip_event_wait(read_done, OS_TIMEOUT_INFINITE)) {
         if (ir_context_device_lost(ir_context(pipe))) goto device_lost;
         ir_reject("readback completion failure");
      }
      ir_hip_event_destroy(read_done);
      read_done = NULL;
   }
   simple_mtx_lock(screen->submit_mutex);
   ir_check_completed(screen);
   simple_mtx_unlock(screen->submit_mutex);

   if (ir_context_device_lost(ir_context(pipe))) goto device_lost;
   *out_transfer = &trans->base;
   return trans->data;
device_lost_locked:
   simple_mtx_unlock(screen->submit_mutex);
device_lost:
   ir_hip_event_destroy(read_done);
   pipe_resource_reference(&trans->base.resource, NULL);
   trans->staging->mapped = false;
   FREE(trans);
#undef IR_MAP_FAIL
   return NULL;
}

/* Flush must publish CPU staging writes before u_transfer_helper blits its
 * single-sample staging resource back into a multisample texture.
 */
static void
ir_transfer_upload(struct pipe_context *pipe, struct pipe_transfer *ptrans,
                   const struct pipe_box *box, bool wait)
{
   struct ir_transfer *trans = ir_transfer(ptrans);
   struct ir_resource *res = ir_resource(ptrans->resource);
   if (!trans->staging) {
      atomic_thread_fence(memory_order_seq_cst);
      return;
   }
   struct ir_screen *screen = ir_screen(pipe->screen);
   simple_mtx_lock(screen->submit_mutex);
   if (!(ptrans->usage & PIPE_MAP_UNSYNCHRONIZED))
      ir_submit_users(screen, ptrans->resource, NULL);
   if ((ptrans->usage & PIPE_MAP_WRITE) && !ir_context_device_lost(ir_context(pipe))) {
      pipe_resource_reference(&trans->staging->resource, ptrans->resource);
      size_t row_bytes = (size_t)box->width * ir_bytes_per_element(ptrans->resource);
      for (int z = 0; z < box->depth; z++) {
         size_t offset = ir_resource_offset(res, ptrans->level,
                                            ptrans->box.x + box->x,
                                            ptrans->box.y + box->y,
                                            ptrans->box.z + box->z + z);
         size_t source_offset = (size_t)(box->z + z) * ptrans->layer_stride +
                                (size_t)box->y * ptrans->stride +
                                (size_t)box->x * ir_bytes_per_element(ptrans->resource);
         if (!ir_hip_copy2d_h2d_async(ir_device(pipe),
                                     (uint8_t *)res->device + offset,
                                     res->stride[ptrans->level],
                                     (uint8_t *)trans->data + source_offset,
                                     ptrans->stride, row_bytes, box->height)) {
            if (ir_context_device_lost(ir_context(pipe))) goto device_lost_locked;
            ir_reject("upload failure");
         }
      }
      ir_hip_event_destroy(trans->staging->event);
      trans->staging->event = ir_hip_event_record(ir_device(pipe));
      if (!trans->staging->event && !ir_context_device_lost(ir_context(pipe)))
         ir_reject("upload completion event");
   }
device_lost_locked:
   simple_mtx_unlock(screen->submit_mutex);
   /* A flush returns while the transfer stays mapped; the caller may change
    * its CPU bytes again, so complete the copy before returning.
    */
   if (wait)
      ir_staging_finish(trans->staging);
}

static void
ir_transfer_flush_region(struct pipe_context *pipe, struct pipe_transfer *ptrans,
                         const struct pipe_box *box)
{
   ir_transfer_upload(pipe, ptrans, box, true);
}

static void
ir_transfer_unmap(struct pipe_context *pipe, struct pipe_transfer *ptrans)
{
   struct ir_transfer *trans = ir_transfer(ptrans);
   struct pipe_box box = ptrans->box;
   box.x = box.y = box.z = 0;
   ir_transfer_upload(pipe, ptrans, &box, false);
   pipe_resource_reference(&ptrans->resource, NULL);
   if (trans->staging)
      trans->staging->mapped = false;
   FREE(trans);
}

static const struct u_transfer_vtbl ir_transfer_vtbl = {
   .resource_create = ir_resource_create,
   .resource_destroy = ir_resource_destroy,
   .transfer_map = ir_transfer_map,
   .transfer_flush_region = ir_transfer_flush_region,
   .transfer_unmap = ir_transfer_unmap,
};

static void
ir_resource_copy_region(struct pipe_context *pipe, struct pipe_resource *dst,
                        unsigned dst_level, unsigned dstx, unsigned dsty,
                        unsigned dstz, struct pipe_resource *src,
                        unsigned src_level, const struct pipe_box *src_box)
{
   if (ir_context_device_lost(ir_context(pipe)))
      return;
   struct ir_resource *dres = ir_resource(dst);
   struct ir_resource *sres = ir_resource(src);
   unsigned bpp = ir_bytes_per_element(src);

   unsigned samples = MAX2(src->nr_samples, 1);
   if (samples != MAX2(dst->nr_samples, 1) ||
       samples != MAX2(src->nr_storage_samples, 1) ||
       samples != MAX2(dst->nr_storage_samples, 1) ||
       (samples != 1 && samples != 2 && samples != 4 && samples != 8))
      ir_reject("resource copy sample count");
   if (src_level > src->last_level || dst_level > dst->last_level ||
       src_box->x < 0 || src_box->y < 0 || src_box->z < 0 ||
       src_box->width < 0 || src_box->height < 0 || src_box->depth < 0)
      ir_reject("resource copy level or signed bounds");
   unsigned sw = u_minify(src->width0, src_level),
            sh = u_minify(src->height0, src_level),
            sd = src->target == PIPE_TEXTURE_3D ? u_minify(src->depth0, src_level) : MAX2(src->array_size, 1),
            dw = u_minify(dst->width0, dst_level),
            dh = u_minify(dst->height0, dst_level),
            dd = dst->target == PIPE_TEXTURE_3D ? u_minify(dst->depth0, dst_level) : MAX2(dst->array_size, 1);
   if ((unsigned)src_box->x > sw || (unsigned)src_box->width > sw - src_box->x ||
       (unsigned)src_box->y > sh || (unsigned)src_box->height > sh - src_box->y ||
       (unsigned)src_box->z > sd || (unsigned)src_box->depth > sd - src_box->z ||
       dstx > dw || (unsigned)src_box->width > dw - dstx ||
       dsty > dh || (unsigned)src_box->height > dh - dsty ||
       dstz > dd || (unsigned)src_box->depth > dd - dstz)
      ir_reject("resource copy bounds");
   if (!src_box->width || !src_box->height || !src_box->depth)
      return;

   struct ir_screen *screen = ir_screen(pipe->screen);
   simple_mtx_lock(screen->submit_mutex);
   ir_submit_users(screen, dst, src);
   if (ir_context_device_lost(ir_context(pipe))) goto device_lost_locked;

   if (bpp != ir_bytes_per_element(dst))
      ir_reject("incompatible resource copy");

   for (int z = 0; z < src_box->depth; z++) {
      for (int y = 0; y < src_box->height; y++) {
         size_t soff = ir_resource_offset(sres, src_level, src_box->x,
                                          src_box->y + y, src_box->z + z);
         size_t doff = ir_resource_offset(dres, dst_level, dstx, dsty + y,
                                          dstz + z);

         if (!ir_hip_copy_d2d_async(ir_device(pipe),
                                    (uint8_t *)dres->device + doff,
                                    (uint8_t *)sres->device + soff,
                                    (size_t)src_box->width * bpp * samples))
            {
               if (ir_context_device_lost(ir_context(pipe))) goto device_lost_locked;
               ir_reject("device copy");
            }
      }
   }
device_lost_locked:
   simple_mtx_unlock(screen->submit_mutex);
}

static int
ir_stencil_offset(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_S8_UINT: return 0;
   case PIPE_FORMAT_Z24_UNORM_S8_UINT: return 3;
   case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT: return 4;
   default: return -1;
   }
}

/* Copy just the stencil byte, preserving destination depth and padding. */
static void
ir_blit_stencil(struct pipe_context *pipe, const struct pipe_blit_info *info)
{
   struct ir_screen *screen = ir_screen(pipe->screen);
   struct ir_resource *src = ir_resource(info->src.resource);
   struct ir_resource *dst = ir_resource(info->dst.resource);
   const struct pipe_box *sb = &info->src.box, *db = &info->dst.box;
   /* Clip work, not rectangles: retain Mesa's original pixel-center map. */
   int x0 = MAX2(0ll, MIN2(db->x, (int64_t)db->x + db->width));
   int y0 = MAX2(0ll, MIN2(db->y, (int64_t)db->y + db->height));
   int x1 = MIN2(u_minify(dst->base.width0, info->dst.level),
                 MAX2(db->x, (int64_t)db->x + db->width));
   int y1 = MIN2(u_minify(dst->base.height0, info->dst.level),
                 MAX2(db->y, (int64_t)db->y + db->height));
   if (info->scissor_enable) {
      x0 = MAX2(x0, (int)info->scissor.minx);
      y0 = MAX2(y0, (int)info->scissor.miny);
      x1 = MIN2(x1, (int)info->scissor.maxx);
      y1 = MIN2(y1, (int)info->scissor.maxy);
   }
   if (x0 >= x1 || y0 >= y1)
      return;
   struct ir_hip_stencil_blit blit = {
      .src = (uintptr_t)src->device + ir_resource_offset(src, info->src.level, 0, 0, sb->z) +
             ir_stencil_offset(info->src.format),
      .dst = (uintptr_t)dst->device + ir_resource_offset(dst, info->dst.level, 0, 0, db->z) +
             ir_stencil_offset(info->dst.format),
      .src_row = src->stride[info->src.level], .dst_row = dst->stride[info->dst.level],
      .src_layer = src->layer[info->src.level], .dst_layer = dst->layer[info->dst.level],
      .src_x = sb->x, .src_y = sb->y, .src_width = sb->width, .src_height = sb->height,
      .dst_x = db->x, .dst_y = db->y, .dst_width = db->width, .dst_height = db->height,
      .x = x0, .y = y0, .width = x1 - x0, .height = y1 - y0, .depth = db->depth,
      .src_bound_width = u_minify(src->base.width0, info->src.level),
      .src_bound_height = u_minify(src->base.height0, info->src.level),
      .src_bytes = ir_bytes_per_element(&src->base),
      .dst_bytes = ir_bytes_per_element(&dst->base),
      .src_samples = MAX2(src->base.nr_samples, 1),
      .dst_samples = MAX2(dst->base.nr_samples, 1),
   };
   simple_mtx_lock(screen->submit_mutex);
   ir_submit_users(screen, info->src.resource, info->dst.resource);
   if (!ir_hip_blit_stencil(screen->hip, &blit) && !ir_hip_device_reset(screen->hip))
      ir_reject("stencil blit");
   simple_mtx_unlock(screen->submit_mutex);
}

static void
ir_blit(struct pipe_context *pipe, const struct pipe_blit_info *info)
{
   if (ir_context_device_lost(ir_context(pipe)))
      return;
   if (info->render_condition_enable && !ir_check_render_condition(pipe))
      return;
   /* Match util_blitter: channels absent from the destination are a no-op. */
   if (!(info->mask & util_format_get_mask(info->dst.format)))
      return;

   struct ir_context *ctx = ir_context(pipe);
   unsigned src_samples = MAX2(info->src.resource->nr_samples, 1);
   unsigned dst_samples = MAX2(info->dst.resource->nr_samples, 1);
   if (src_samples == 1 && dst_samples == 1 && !(info->mask & PIPE_MASK_S) &&
       util_try_blit_via_copy_region(pipe, info, false))
      return;

   if (info->mask & PIPE_MASK_S) {
      if ((info->mask & ~PIPE_MASK_ZS) ||
          (src_samples != 1 && src_samples != 2 && src_samples != 4 && src_samples != 8) ||
          (dst_samples != 1 && dst_samples != 2 && dst_samples != 4 && dst_samples != 8) ||
          (src_samples > 1 && dst_samples > 1 && src_samples != dst_samples) ||
          info->filter != PIPE_TEX_FILTER_NEAREST || info->num_window_rectangles ||
          !info->src.box.width || !info->src.box.height ||
          !info->dst.box.width || !info->dst.box.height ||
          info->src.box.depth <= 0 || info->src.box.depth != info->dst.box.depth ||
          ir_stencil_offset(info->src.format) < 0 ||
          ir_stencil_offset(info->dst.format) < 0)
         ir_reject("unsupported stencil blit");
      const struct pipe_resource *resources[] = {info->src.resource, info->dst.resource};
      const struct pipe_box *boxes[] = {&info->src.box, &info->dst.box};
      unsigned levels[] = {info->src.level, info->dst.level};
      enum pipe_format formats[] = {info->src.format, info->dst.format};
      for (unsigned i = 0; i < 2; i++) {
         const struct pipe_resource *res = resources[i];
         const struct pipe_box *box = boxes[i];
         if (levels[i] > res->last_level || formats[i] != res->format ||
             res->target == PIPE_BUFFER ||
             (res->nr_samples > 1 &&
              ((res->target != PIPE_TEXTURE_2D && res->target != PIPE_TEXTURE_2D_ARRAY) || levels[i])) ||
             box->z < 0 ||
             (uint64_t)box->z + box->depth > MAX2(res->array_size, u_minify(res->depth0, levels[i])))
            ir_reject("stencil blit bounds or format");
      }
      const struct pipe_box *sb = &info->src.box, *db = &info->dst.box;
      /* Distinct imported views may share storage with different layouts. */
      if (ir_resource_alias(info->src.resource, info->dst.resource) &&
          (info->src.resource != info->dst.resource ||
           (info->src.level == info->dst.level &&
            sb->z < db->z + db->depth && db->z < sb->z + sb->depth &&
            MIN2(sb->x, (int64_t)sb->x + sb->width) < MAX2(db->x, (int64_t)db->x + db->width) &&
            MIN2(db->x, (int64_t)db->x + db->width) < MAX2(sb->x, (int64_t)sb->x + sb->width) &&
            MIN2(sb->y, (int64_t)sb->y + sb->height) < MAX2(db->y, (int64_t)db->y + db->height) &&
            MIN2(db->y, (int64_t)db->y + db->height) < MAX2(sb->y, (int64_t)sb->y + sb->height))))
         ir_reject("overlapping stencil blit");
      if (info->mask & PIPE_MASK_Z) {
         struct pipe_blit_info depth = *info;
         depth.mask = PIPE_MASK_Z;
         depth.render_condition_enable = false;
         ir_blit(pipe, &depth);
      }
      ir_blit_stencil(pipe, info);
      return;
   }

   /* Mesa's blitter checks source sampling and destination rendering support. */
   bool color = !(info->mask & ~PIPE_MASK_RGBA) &&
      !util_format_is_depth_or_stencil(info->src.format) &&
      !util_format_is_depth_or_stencil(info->dst.format);
   /* util_gen_mipmap uses linear depth blits for array textures. The Mesa
    * blitter samples depth and writes it through its existing depth shader.
    * API restrictions on framebuffer depth blits belong to the frontend.
    */
   bool depth = info->mask == PIPE_MASK_Z &&
      util_format_has_depth(util_format_description(info->src.format)) &&
      util_format_has_depth(util_format_description(info->dst.format));
   if ((!color && !depth) ||
       (src_samples != 1 && src_samples != 2 && src_samples != 4 && src_samples != 8) ||
       (dst_samples != 1 && dst_samples != 2 && dst_samples != 4 && dst_samples != 8) ||
       (src_samples > 1 && ((info->src.resource->target != PIPE_TEXTURE_2D &&
                            info->src.resource->target != PIPE_TEXTURE_2D_ARRAY) || info->src.level)) ||
       (dst_samples > 1 && ((info->dst.resource->target != PIPE_TEXTURE_2D &&
                            info->dst.resource->target != PIPE_TEXTURE_2D_ARRAY) || info->dst.level)) ||
       (info->src.resource->target != PIPE_TEXTURE_1D &&
        info->src.resource->target != PIPE_TEXTURE_2D &&
        info->src.resource->target != PIPE_TEXTURE_3D &&
        info->src.resource->target != PIPE_TEXTURE_RECT &&
        info->src.resource->target != PIPE_TEXTURE_1D_ARRAY &&
        info->src.resource->target != PIPE_TEXTURE_2D_ARRAY &&
        info->src.resource->target != PIPE_TEXTURE_CUBE &&
        info->src.resource->target != PIPE_TEXTURE_CUBE_ARRAY) ||
       (info->dst.resource->target != PIPE_TEXTURE_1D &&
        info->dst.resource->target != PIPE_TEXTURE_2D &&
        info->dst.resource->target != PIPE_TEXTURE_3D &&
        info->dst.resource->target != PIPE_TEXTURE_RECT &&
        info->dst.resource->target != PIPE_TEXTURE_1D_ARRAY &&
        info->dst.resource->target != PIPE_TEXTURE_2D_ARRAY &&
        info->dst.resource->target != PIPE_TEXTURE_CUBE &&
        info->dst.resource->target != PIPE_TEXTURE_CUBE_ARRAY) ||
       info->src.box.depth <= 0 || info->dst.box.depth <= 0 ||
       !util_blitter_is_blit_supported(ctx->blitter, info))
      ir_reject("unsupported blit");

   /* Bind callbacks copy these objects into ctx, so save independent copies. */
   struct pipe_blend_state blend = ctx->blend;
   struct pipe_depth_stencil_alpha_state dsa = ctx->dsa;
   struct pipe_rasterizer_state rasterizer = ctx->rasterizer;
   struct pipe_sampler_state samplers[IR_MAX_SAMPLERS];
   void *sampler_states[IR_MAX_SAMPLERS];
   memcpy(samplers, ctx->samplers[IR_STAGE_FRAGMENT], sizeof(samplers));
   for (unsigned i = 0; i < IR_MAX_SAMPLERS; i++)
      sampler_states[i] = ctx->sampler_mask[IR_STAGE_FRAGMENT] & (1u << i) ?
         &samplers[i] : NULL;

   util_blitter_save_vertex_buffers(ctx->blitter, ctx->vb, ctx->num_vb);
   util_blitter_save_vertex_elements(ctx->blitter, ctx->elements);
   util_blitter_save_vertex_shader(ctx->blitter, ctx->vs);
   util_blitter_save_geometry_shader(ctx->blitter, ctx->gs);
   util_blitter_save_tessctrl_shader(ctx->blitter, ctx->tcs);
   util_blitter_save_tesseval_shader(ctx->blitter, ctx->tes);
   util_blitter_save_so_targets(ctx->blitter, ctx->num_so_targets,
                                ctx->so_targets, ctx->so_output_prim);
   util_blitter_save_rasterizer(ctx->blitter, &rasterizer);
   util_blitter_save_fragment_shader(ctx->blitter, ctx->fs);
   util_blitter_save_blend(ctx->blitter, &blend);
   util_blitter_save_depth_stencil_alpha(ctx->blitter, &dsa);
   util_blitter_save_stencil_ref(ctx->blitter, &ctx->stencil_ref);
   util_blitter_save_viewport(ctx->blitter, &ctx->viewport[0]);
   util_blitter_save_scissor(ctx->blitter, &ctx->scissor[0]);
   util_blitter_save_sample_mask(ctx->blitter, ctx->sample_mask, 0);
   util_blitter_save_framebuffer(ctx->blitter, &ctx->fb);
   util_blitter_save_fragment_sampler_states(ctx->blitter, IR_MAX_SAMPLERS,
                                             sampler_states);
   util_blitter_save_fragment_sampler_views(ctx->blitter, IR_MAX_SAMPLERS,
                                            ctx->views[IR_STAGE_FRAGMENT]);
   util_blitter_save_render_condition(ctx->blitter, ctx->render_cond_query,
                                      ctx->render_cond_condition, ctx->render_cond_mode);
   /* The condition was resolved above. Internal draws must not re-evaluate
    * it or accidentally condition a blit whose enable flag is false.
    */
   struct pipe_blit_info unconditional = *info;
   unconditional.render_condition_enable = false;
   util_blitter_blit(ctx->blitter, &unconditional, NULL);
}

struct ir_so_target {
   struct pipe_stream_output_target base;
   struct pipe_resource *offset;
   unsigned stride;
};

static struct pipe_stream_output_target *
ir_create_so_target(struct pipe_context *pipe, struct pipe_resource *buffer,
                     unsigned offset, unsigned size)
{
   if (ir_context_device_lost(ir_context(pipe)) ||
       offset > buffer->width0 || size > buffer->width0 - offset)
      return NULL;
   struct ir_so_target *target = CALLOC_STRUCT(ir_so_target);
   if (!target)
      return NULL;
   pipe_reference_init(&target->base.reference, 1);
   target->base.context = pipe;
   target->base.buffer_offset = offset;
   target->base.buffer_size = size;
   pipe_resource_reference(&target->base.buffer, buffer);
   target->offset = pipe_buffer_create(pipe->screen, 0, PIPE_USAGE_DEFAULT,
                                       sizeof(uint64_t));
   if (!target->offset) {
      pipe_resource_reference(&target->base.buffer, NULL);
      FREE(target);
      return NULL;
   }
   uint64_t zero = 0;
   if (!ir_hip_copy_h2d(ir_device(pipe), ir_resource(target->offset)->device,
                        &zero, sizeof(zero))) {
      if (!ir_context_device_lost(ir_context(pipe)))
         ir_reject("stream output offset initialization");
      pipe_resource_reference(&target->base.buffer, NULL);
      pipe_resource_reference(&target->offset, NULL);
      FREE(target);
      return NULL;
   }
   return &target->base;
}

static void
ir_so_target_destroy(struct pipe_context *pipe, struct pipe_stream_output_target *base)
{
   struct ir_so_target *target = (struct ir_so_target *)base;
   pipe_resource_reference(&target->base.buffer, NULL);
   pipe_resource_reference(&target->offset, NULL);
   FREE(target);
}

static void
ir_set_so_targets(struct pipe_context *pipe, unsigned count,
                   struct pipe_stream_output_target **targets,
                   const unsigned *offsets, enum mesa_prim output_prim)
{
   struct ir_context *ctx = ir_context(pipe);
   struct ir_screen *screen = ir_screen(pipe->screen);
   simple_mtx_lock(screen->submit_mutex);
   if (ir_context_device_lost(ctx)) goto device_lost_locked;
   for (unsigned i = 0; i < PIPE_MAX_SO_BUFFERS; i++) {
      struct pipe_stream_output_target *base = i < count ? targets[i] : NULL;
      if (base && offsets[i] != UINT_MAX) {
         struct ir_so_target *target = (struct ir_so_target *)base;
         ir_submit_users(screen, target->offset, NULL);
         uint64_t offset = offsets[i];
         if (offset > base->buffer_size ||
             !ir_hip_copy_h2d(screen->hip, ir_resource(target->offset)->device,
                               &offset, sizeof(offset)))
            {
               if (ir_context_device_lost(ctx)) goto device_lost_locked;
               ir_reject("stream output offset reset");
            }
      }
      pipe_so_target_reference(&ctx->so_targets[i], base);
   }
   ctx->num_so_targets = count;
   ctx->so_output_prim = output_prim;
device_lost_locked:
   simple_mtx_unlock(screen->submit_mutex);
}

static uint32_t
ir_so_target_offset(struct pipe_stream_output_target *base)
{
   struct ir_so_target *target = (struct ir_so_target *)base;
   struct ir_screen *screen = ir_screen(base->context->screen);
   uint64_t offset = 0;
   simple_mtx_lock(screen->submit_mutex);
   if (ir_hip_device_reset(screen->hip)) goto device_lost_locked;
   ir_submit_users(screen, target->offset, NULL);
   if (ir_hip_device_reset(screen->hip)) goto device_lost_locked;
   if (!ir_hip_copy_d2h(screen->hip, &offset, ir_resource(target->offset)->device,
                        sizeof(offset)))
      {
         if (ir_hip_device_reset(screen->hip)) goto device_lost_locked;
         ir_reject("stream output offset readback");
      }
   ir_check_completed(screen);
device_lost_locked:
   simple_mtx_unlock(screen->submit_mutex);
   return offset;
}

static unsigned
ir_record_stream_output(struct ir_context *ctx, struct ir_frame *frame,
                         const struct pipe_draw_info *info)
{
   const struct ir_shader *shader = ctx->gs ? ctx->gs : ctx->tes ? ctx->tes : ctx->vs;
   const struct pipe_stream_output_info *so = &shader->stream_output;
   if (!ctx->queries_enabled || !ctx->num_so_targets || !so->num_outputs)
      return 0;
   if (so->num_outputs > 64)
      ir_reject("stream output declaration count");
   struct ir_stream_output state = {.num_outputs = so->num_outputs};
   if (ctx->active_primitive_queries) {
      state.written = (uintptr_t)ir_resource(ctx->occlusion)->device + IR_QUERY_WRITTEN * sizeof(uint64_t);
      state.overflow = (uintptr_t)ir_resource(ctx->occlusion)->device + IR_QUERY_OVERFLOW * sizeof(uint64_t);
      state.overflow_any = (uintptr_t)ir_resource(ctx->occlusion)->device + IR_QUERY_OVERFLOW_ANY * sizeof(uint64_t);
   }
   for (unsigned i = 0; i < ctx->num_so_targets; i++) {
      struct ir_so_target *target = (struct ir_so_target *)ctx->so_targets[i];
      if (!target || !so->stride[i])
         continue;
      state.buffer[i] = (uintptr_t)ir_resource(target->base.buffer)->device +
                        target->base.buffer_offset;
      state.offset[i] = (uintptr_t)ir_resource(target->offset)->device;
      state.size[i] = target->base.buffer_size;
      state.stride[i] = so->stride[i] * 4;
      target->stride = state.stride[i];
      ir_frame_reference(frame, target->base.buffer);
      ir_frame_reference(frame, target->offset);
   }
   unsigned assigned_buffers = 0;
   for (unsigned i = 0; i < so->num_outputs; i++) {
      const struct pipe_stream_output *out = &so->output[i];
      if (out->stream >= IR_GS_MAX_STREAMS || out->output_buffer >= PIPE_MAX_SO_BUFFERS ||
          out->register_index >= IR_MAX_SLOTS ||
          out->start_component + out->num_components > 4 ||
          out->dst_offset + out->num_components > so->stride[out->output_buffer])
         ir_reject("stream output layout");
      if ((assigned_buffers & (1u << out->output_buffer)) &&
          state.buffer_stream[out->output_buffer] != out->stream)
         ir_reject("stream output buffer assigned to multiple streams");
      assigned_buffers |= 1u << out->output_buffer;
      state.buffer_stream[out->output_buffer] = out->stream;
      state.output[i] = (struct ir_stream_output_decl) {
         .slot = shader->output_slot[out->register_index],
         .component = out->start_component,
         .components = out->num_components,
         .buffer = out->output_buffer,
         .offset = out->dst_offset * 4, .stream = out->stream,
      };
   }
   return ir_frame_alloc(frame, &state, sizeof(state));
}

struct ir_query {
   unsigned type, index;
   bool active, timestamp_ready;
   uint64_t timestamp;
   uint64_t *samples;
   struct ir_hip_event *start, *end;
};

static bool
ir_query_occlusion(unsigned type)
{
   return type == PIPE_QUERY_OCCLUSION_COUNTER ||
          type == PIPE_QUERY_OCCLUSION_PREDICATE ||
          type == PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE;
}

static bool
ir_query_counter(unsigned type)
{
   return ir_query_occlusion(type) || type == PIPE_QUERY_PRIMITIVES_GENERATED ||
          type == PIPE_QUERY_PRIMITIVES_EMITTED ||
          type == PIPE_QUERY_SO_OVERFLOW_PREDICATE ||
          type == PIPE_QUERY_SO_OVERFLOW_ANY_PREDICATE;
}

static unsigned
ir_query_counter_offset(unsigned type, unsigned index)
{
   unsigned counter = type == PIPE_QUERY_PRIMITIVES_GENERATED ? IR_QUERY_GENERATED + index :
      type == PIPE_QUERY_PRIMITIVES_EMITTED ? IR_QUERY_WRITTEN + index :
      type == PIPE_QUERY_SO_OVERFLOW_PREDICATE ? IR_QUERY_OVERFLOW + index :
      type == PIPE_QUERY_SO_OVERFLOW_ANY_PREDICATE ? IR_QUERY_OVERFLOW_ANY : 0;
   return counter * sizeof(uint64_t);
}

static void
ir_query_reset(struct ir_query *q)
{
   struct ir_hip_event *last = q->end ? q->end : q->start;
   if (last && !ir_hip_event_wait(last, OS_TIMEOUT_INFINITE) && !ir_hip_event_device_reset(last))
      ir_reject("query completion");
   ir_hip_event_destroy(q->start);
   ir_hip_event_destroy(q->end);
   q->start = q->end = NULL;
   q->timestamp_ready = false;
}

static struct pipe_query *
ir_create_query(struct pipe_context *pipe, unsigned type, unsigned index)
{
   if ((type == PIPE_QUERY_TIMESTAMP &&
        !ir_hip_timestamp_supported(ir_device(pipe))) ||
       (index && (index >= IR_GS_MAX_STREAMS ||
                  (type != PIPE_QUERY_PRIMITIVES_GENERATED && type != PIPE_QUERY_PRIMITIVES_EMITTED &&
                   type != PIPE_QUERY_SO_OVERFLOW_PREDICATE))) || (!ir_query_occlusion(type) && type != PIPE_QUERY_TIME_ELAPSED &&
                 type != PIPE_QUERY_TIMESTAMP && type != PIPE_QUERY_GPU_FINISHED &&
                 type != PIPE_QUERY_TIMESTAMP_DISJOINT &&
                 type != PIPE_QUERY_PRIMITIVES_GENERATED &&
                 type != PIPE_QUERY_PRIMITIVES_EMITTED &&
                 type != PIPE_QUERY_SO_OVERFLOW_PREDICATE &&
                 type != PIPE_QUERY_SO_OVERFLOW_ANY_PREDICATE))
      return NULL;
   struct ir_query *q = CALLOC_STRUCT(ir_query);
   if (!q)
      return NULL;
   q->type = type;
   q->index = index;
   if (ir_query_counter(type) || type == PIPE_QUERY_TIMESTAMP) {
      q->samples = type == PIPE_QUERY_TIMESTAMP ?
         ir_hip_timestamp_alloc(ir_device(pipe)) :
         ir_hip_alloc_pinned(ir_device(pipe), 2 * sizeof(uint64_t));
      if (!q->samples) {
         FREE(q);
         return NULL;
      }
   }
   return (struct pipe_query *)q;
}

static void
ir_destroy_query(struct pipe_context *pipe, struct pipe_query *query)
{
   struct ir_query *q = (struct ir_query *)query;
   if (ir_context(pipe)->render_cond_query == query)
      ir_context(pipe)->render_cond_query = NULL;
   if (q->active && ir_query_counter(q->type)) {
      if (ir_query_occlusion(q->type))
         ir_context(pipe)->active_occlusion--;
      else
         ir_context(pipe)->active_primitive_queries--;
   }
   ir_query_reset(q);
   ir_hip_free_pinned(ir_device(pipe), q->samples);
   FREE(q);
}

static bool
ir_begin_query(struct pipe_context *pipe, struct pipe_query *query)
{
   struct ir_query *q = (struct ir_query *)query;
   struct ir_context *ctx = ir_context(pipe);
   struct ir_screen *screen = ir_screen(pipe->screen);
   bool activated = false;
   ir_query_reset(q);
#define IR_QUERY_FAIL(message) do { \
   if (ir_context_device_lost(ctx)) goto device_lost; \
   ir_reject(message); \
} while (0)
   simple_mtx_lock(screen->submit_mutex);
   ir_submit(ctx, NULL);
   if (ir_context_device_lost(ctx)) goto device_lost;
   if (ir_query_counter(q->type)) {
      if (!ctx->occlusion) {
         ctx->occlusion = pipe_buffer_create(pipe->screen, 0, PIPE_USAGE_DEFAULT,
                                             IR_QUERY_COUNTERS * sizeof(uint64_t));
         uint64_t zero[IR_QUERY_COUNTERS] = {0};
         if (!ctx->occlusion || !ir_hip_copy_h2d(screen->hip,
               ir_resource(ctx->occlusion)->device, zero, sizeof(zero)))
            IR_QUERY_FAIL("query counter allocation");
      }
      if (!ir_hip_copy_d2h_async(screen->hip, q->samples,
            (uint8_t *)ir_resource(ctx->occlusion)->device +
               ir_query_counter_offset(q->type, q->index), sizeof(uint64_t)))
         IR_QUERY_FAIL("query start snapshot");
      if (ir_query_occlusion(q->type))
         ctx->active_occlusion++;
      else
         ctx->active_primitive_queries++;
      activated = true;
   }
   q->active = true;
   q->start = q->type == PIPE_QUERY_TIME_ELAPSED ?
      ir_hip_event_record_timed(screen->hip) : ir_hip_event_record(screen->hip);
   if (!q->start)
      IR_QUERY_FAIL("query start event");
   q->active = true;
   simple_mtx_unlock(screen->submit_mutex);
   return true;
device_lost:
   if (activated) {
      if (ir_query_occlusion(q->type))
         ctx->active_occlusion--;
      else
         ctx->active_primitive_queries--;
   }
   q->active = false;
   simple_mtx_unlock(screen->submit_mutex);
#undef IR_QUERY_FAIL
   return false;
}

static bool
ir_end_query(struct pipe_context *pipe, struct pipe_query *query)
{
   struct ir_query *q = (struct ir_query *)query;
   struct ir_context *ctx = ir_context(pipe);
   struct ir_screen *screen = ir_screen(pipe->screen);
   if (q->type == PIPE_QUERY_GPU_FINISHED || q->type == PIPE_QUERY_TIMESTAMP)
      ir_query_reset(q);
#define IR_QUERY_FAIL(message) do { \
   if (ir_context_device_lost(ctx)) goto device_lost; \
   ir_reject(message); \
} while (0)
   simple_mtx_lock(screen->submit_mutex);
   ir_submit(ctx, NULL);
   if (ir_context_device_lost(ctx)) goto device_lost;
   if (ir_query_counter(q->type)) {
      if (!ir_hip_copy_d2h_async(screen->hip, q->samples + 1,
            (uint8_t *)ir_resource(ctx->occlusion)->device +
               ir_query_counter_offset(q->type, q->index), sizeof(uint64_t)))
         IR_QUERY_FAIL("query end snapshot");
      if (ir_query_occlusion(q->type))
         ctx->active_occlusion--;
      else
         ctx->active_primitive_queries--;
      q->active = false;
   }
   if (q->type == PIPE_QUERY_TIMESTAMP &&
       !ir_hip_timestamp_record(screen->hip, q->samples))
      IR_QUERY_FAIL("query timestamp snapshot");
   q->end = q->type == PIPE_QUERY_TIME_ELAPSED ?
      ir_hip_event_record_timed(screen->hip) : ir_hip_event_record(screen->hip);
   if (!q->end)
      IR_QUERY_FAIL("query end event");
   q->active = false;
   simple_mtx_unlock(screen->submit_mutex);
   return true;
device_lost:
   if (q->active && ir_query_counter(q->type)) {
      if (ir_query_occlusion(q->type))
         ctx->active_occlusion--;
      else
         ctx->active_primitive_queries--;
   }
   q->active = false;
   simple_mtx_unlock(screen->submit_mutex);
#undef IR_QUERY_FAIL
   return false;
}

static bool
ir_get_query_result(struct pipe_context *pipe, struct pipe_query *query,
                     bool wait, union pipe_query_result *result)
{
   struct ir_query *q = (struct ir_query *)query;
   if (ir_context_device_lost(ir_context(pipe)))
      return false;
   if (!q->end || !(wait ? ir_hip_event_wait(q->end, OS_TIMEOUT_INFINITE) :
                          ir_hip_event_ready(q->end)))
      return false;
   struct ir_screen *screen = ir_screen(pipe->screen);
   simple_mtx_lock(screen->submit_mutex);
   ir_check_completed(screen);
   simple_mtx_unlock(screen->submit_mutex);
   if (ir_context_device_lost(ir_context(pipe)))
      return false;
   memset(result, 0, sizeof(*result));
   if (ir_query_counter(q->type)) {
      uint64_t samples = q->samples[1] - q->samples[0];
      if (q->type == PIPE_QUERY_OCCLUSION_COUNTER ||
          q->type == PIPE_QUERY_PRIMITIVES_GENERATED ||
          q->type == PIPE_QUERY_PRIMITIVES_EMITTED)
         result->u64 = samples;
      else
         result->b = samples != 0;
   } else if (q->type == PIPE_QUERY_TIME_ELAPSED) {
      if (!ir_hip_event_elapsed(q->start, q->end, &result->u64)) {
         if (ir_context_device_lost(ir_context(pipe))) return false;
         ir_reject("query elapsed time");
      }
   } else if (q->type == PIPE_QUERY_TIMESTAMP) {
      /* Convert and retain the completed GPU counter in the screen's units. */
      if (!q->timestamp_ready) {
         if (!ir_hip_timestamp_result(screen->hip, *q->samples, &q->timestamp))
            ir_reject("query timestamp conversion");
         q->timestamp_ready = true;
      }
      result->u64 = q->timestamp;
   } else if (q->type == PIPE_QUERY_TIMESTAMP_DISJOINT) {
      result->timestamp_disjoint.frequency = 1000000000;
      result->timestamp_disjoint.disjoint = false;
   } else if (q->type == PIPE_QUERY_GPU_FINISHED) {
      result->b = true;
   }
   return true;
}

/* Query API conversion remains host-side; the captured bounded value is
 * queued to GPU storage. NO_WAIT never overwrites an unavailable result.
 */
static void
ir_get_query_result_resource(struct pipe_context *pipe, struct pipe_query *query,
                             enum pipe_query_flags flags,
                             enum pipe_query_value_type result_type, int index,
                             struct pipe_resource *resource, unsigned offset)
{
   struct ir_context *ctx = ir_context(pipe);
   if (ir_context_device_lost(ctx)) return;
   if ((result_type != PIPE_QUERY_TYPE_I32 && result_type != PIPE_QUERY_TYPE_U32 &&
        result_type != PIPE_QUERY_TYPE_I64 && result_type != PIPE_QUERY_TYPE_U64))
      ir_reject("query result resource type");
   unsigned bytes = result_type == PIPE_QUERY_TYPE_I64 ||
                    result_type == PIPE_QUERY_TYPE_U64 ? 8 : 4;
   if (!resource || resource->target != PIPE_BUFFER || offset > resource->width0 ||
       bytes > resource->width0 - offset || index < -1 || index > 0)
      ir_reject("query result resource bounds or index");
   struct ir_screen *screen = ir_screen(pipe->screen);
   if (ir_hip_device_reset(screen->hip))
      return;
   union pipe_query_result result;
   bool ready = ir_get_query_result(pipe, query, flags & PIPE_QUERY_WAIT, &result);
   if (index != -1 && !ready)
      return;
   struct ir_query *q = (struct ir_query *)query;
   uint64_t value = index == -1 ? ready :
      (q->type == PIPE_QUERY_OCCLUSION_PREDICATE ||
       q->type == PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE ||
       q->type == PIPE_QUERY_SO_OVERFLOW_PREDICATE ||
       q->type == PIPE_QUERY_SO_OVERFLOW_ANY_PREDICATE ||
       q->type == PIPE_QUERY_GPU_FINISHED) ? result.b : result.u64;
   uint64_t packed = value;
   if (result_type == PIPE_QUERY_TYPE_I32)
      packed = MIN2(value, INT32_MAX);
   else if (result_type == PIPE_QUERY_TYPE_U32)
      packed = MIN2(value, UINT32_MAX);

   /* One typed element avoids signed pipe_box offsets and captures all bytes
    * together. The resource reference retains storage until GPU completion.
    */
   simple_mtx_lock(screen->submit_mutex);
   ir_submit_users(screen, resource, NULL);
   if (ir_hip_device_reset(screen->hip)) {
      simple_mtx_unlock(screen->submit_mutex);
      return;
   }
   struct ir_frame *frame = ir_recording_frame(ir_context(pipe));
   struct ir_hip_clear_cmd *cmd =
      util_dynarray_grow(&frame->clears, struct ir_hip_clear_cmd, 1);
   if (!cmd)
      ir_reject("query result record allocation");
   *cmd = (struct ir_hip_clear_cmd) {
      .dst = (uint8_t *)ir_resource(resource)->device + (uint64_t)offset,
      .row_stride = bytes, .layer_stride = bytes,
      .width = 1, .height = 1, .depth = 1,
      .element_bytes = bytes, .sample_count = 1,
   };
   memcpy(cmd->value, &packed, bytes);
   memset(cmd->mask, 0xff, bytes);
   ir_frame_reference(frame, resource);
   simple_mtx_unlock(screen->submit_mutex);
}

static void
ir_render_condition(struct pipe_context *pipe, struct pipe_query *query,
                     bool condition, enum pipe_render_cond_flag mode)
{
   struct ir_context *ctx = ir_context(pipe);
   ctx->render_cond_query = query;
   ctx->render_cond_condition = condition;
   ctx->render_cond_mode = mode;
}

static bool
ir_check_render_condition(struct pipe_context *pipe)
{
   struct ir_context *ctx = ir_context(pipe);
   if (!ctx->render_cond_query)
      return true;
   bool wait = ctx->render_cond_mode == PIPE_RENDER_COND_WAIT ||
               ctx->render_cond_mode == PIPE_RENDER_COND_BY_REGION_WAIT;
   union pipe_query_result result;
   /* NO_WAIT is allowed to draw when the predicate is not yet available.
    * WAIT resolves on the CPU before recording: no queued draw retains a
    * pointer to the query and deleting/reusing it cannot change recorded work.
    * BY_REGION conservatively uses the whole-query predicate.
    */
   if (!ir_get_query_result(pipe, ctx->render_cond_query, wait, &result))
      return true;
   struct ir_query *q = (struct ir_query *)ctx->render_cond_query;
   bool nonzero = q->type == PIPE_QUERY_OCCLUSION_COUNTER ? result.u64 != 0 : result.b;
   return nonzero != ctx->render_cond_condition;
}

static void
ir_set_active_query_state(struct pipe_context *pipe, bool enable)
{
   ir_context(pipe)->queries_enabled = enable;
}

static void
ir_memory_barrier(struct pipe_context *pipe, unsigned flags)
{
   ir_flush(pipe, NULL, 0);
   ir_hip_synchronize(ir_device(pipe));
}

/*
 * State objects
 */

static void *
ir_create_state(struct pipe_context *pipe, const void *state, size_t size)
{
   return mem_dup(state, size);
}

static void *
ir_create_blend_state(struct pipe_context *pipe,
                      const struct pipe_blend_state *state)
{
   return ir_create_state(pipe, state, sizeof(*state));
}

static void *
ir_create_rasterizer_state(struct pipe_context *pipe,
                           const struct pipe_rasterizer_state *state)
{
   return ir_create_state(pipe, state, sizeof(*state));
}

static void *
ir_create_dsa_state(struct pipe_context *pipe,
                    const struct pipe_depth_stencil_alpha_state *state)
{
   return ir_create_state(pipe, state, sizeof(*state));
}

static void *
ir_create_sampler_state(struct pipe_context *pipe,
                        const struct pipe_sampler_state *state)
{
   return ir_create_state(pipe, state, sizeof(*state));
}

static void
ir_delete_state(struct pipe_context *pipe, void *state)
{
   FREE(state);
}

/* Binding copies the state; NULL restores the zeroed defaults. */
static void
ir_bind_blend_state(struct pipe_context *pipe, void *state)
{
   struct ir_context *ctx = ir_context(pipe);

   if (state)
      ctx->blend = *(struct pipe_blend_state *)state;
   else
      memset(&ctx->blend, 0, sizeof(ctx->blend));
}

static void
ir_bind_rasterizer_state(struct pipe_context *pipe, void *state)
{
   struct ir_context *ctx = ir_context(pipe);

   if (state)
      ctx->rasterizer = *(struct pipe_rasterizer_state *)state;
   else
      memset(&ctx->rasterizer, 0, sizeof(ctx->rasterizer));
}

static void
ir_bind_dsa_state(struct pipe_context *pipe, void *state)
{
   struct ir_context *ctx = ir_context(pipe);

   if (state)
      ctx->dsa = *(struct pipe_depth_stencil_alpha_state *)state;
   else
      memset(&ctx->dsa, 0, sizeof(ctx->dsa));
}

static void
ir_bind_sampler_states(struct pipe_context *pipe, mesa_shader_stage shader,
                       unsigned start, unsigned count, void **states)
{
   struct ir_context *ctx = ir_context(pipe);
   unsigned s = ir_stage_index(shader);

   if (start > IR_MAX_SAMPLERS || count > IR_MAX_SAMPLERS - start)
      ir_reject("sampler binding range");
   for (unsigned i = 0; i < count; i++) {
      unsigned slot = start + i;
      if (states && states[i]) {
         ctx->samplers[s][slot] = *(struct pipe_sampler_state *)states[i];
         ctx->sampler_mask[s] |= 1u << slot;
      } else {
         ctx->sampler_mask[s] &= ~(1u << slot);
      }
   }
}

static void
ir_set_sampler_views(struct pipe_context *pipe, mesa_shader_stage shader,
                     unsigned start, unsigned count,
                     unsigned unbind_num_trailing_slots,
                     struct pipe_sampler_view **views)
{
   struct ir_context *ctx = ir_context(pipe);
   unsigned s = ir_stage_index(shader);

   if (start > IR_MAX_SAMPLERS || count > IR_MAX_SAMPLERS - start ||
       unbind_num_trailing_slots > IR_MAX_SAMPLERS - start - count)
      ir_reject("sampler view binding range");
   for (unsigned i = 0; i < count; i++)
      pipe_sampler_view_reference(&ctx->views[s][start + i],
                                  views ? views[i] : NULL);
   for (unsigned i = 0; i < unbind_num_trailing_slots; i++)
      pipe_sampler_view_reference(&ctx->views[s][start + count + i], NULL);
}

/* Texture views reinterpret dimensionality within each compatible family;
 * mip storage, pitches and captured resource lifetime stay unchanged.
 */
static unsigned
ir_texture_view_family(enum pipe_texture_target target)
{
   switch (target) {
   case PIPE_TEXTURE_1D:
   case PIPE_TEXTURE_1D_ARRAY: return 1;
   case PIPE_TEXTURE_2D:
   case PIPE_TEXTURE_2D_ARRAY:
   case PIPE_TEXTURE_CUBE:
   case PIPE_TEXTURE_CUBE_ARRAY: return 2;
   case PIPE_TEXTURE_3D: return 3;
   case PIPE_TEXTURE_RECT: return 4;
   default: return 0;
   }
}

static struct pipe_sampler_view *
ir_create_sampler_view(struct pipe_context *pipe, struct pipe_resource *pres,
                       const struct pipe_sampler_view *templ)
{
   struct pipe_sampler_view *view = CALLOC_STRUCT(pipe_sampler_view);

   if (!view)
      return NULL;

   *view = *templ;
   pipe_reference_init(&view->reference, 1);
   view->texture = NULL;
   pipe_resource_reference(&view->texture, pres);
   view->context = pipe;
   return view;
}

static void
ir_sampler_view_destroy(struct pipe_context *pipe,
                        struct pipe_sampler_view *view)
{
   pipe_resource_reference(&view->texture, NULL);
   FREE(view);
}

static void
ir_set_blend_color(struct pipe_context *pipe, const struct pipe_blend_color *color)
{
   ir_context(pipe)->blend_color = *color;
}

static void
ir_set_stencil_ref(struct pipe_context *pipe, const struct pipe_stencil_ref ref)
{
   ir_context(pipe)->stencil_ref = ref;
}

static void
ir_get_sample_position(struct pipe_context *pipe, unsigned sample_count,
                       unsigned sample_index, float *out_value)
{
   static const float positions[][2] = IR_SAMPLE_POSITIONS;
   unsigned index = sample_count - 1 + sample_index;
   if ((sample_count == 1 || sample_count == 2 || sample_count == 4 || sample_count == 8) &&
       sample_index < sample_count) {
      out_value[0] = positions[index][0];
      out_value[1] = positions[index][1];
   } else {
      out_value[0] = out_value[1] = .5f;
   }
}

static void
ir_set_min_samples(struct pipe_context *pipe, unsigned min_samples)
{
   ir_context(pipe)->min_samples = min_samples;
}

static void
ir_set_sample_mask(struct pipe_context *pipe, unsigned sample_mask)
{
   ir_context(pipe)->sample_mask = sample_mask;
}

static void
ir_set_clip_state(struct pipe_context *pipe, const struct pipe_clip_state *clip)
{
}

static void
ir_set_polygon_stipple(struct pipe_context *pipe,
                       const struct pipe_poly_stipple *stipple)
{
   ir_context(pipe)->polygon_stipple = *stipple;
}

static void
ir_set_framebuffer_state(struct pipe_context *pipe,
                         const struct pipe_framebuffer_state *fb)
{
   util_copy_framebuffer_state(&ir_context(pipe)->fb, fb);
}

static void
ir_set_viewport_states(struct pipe_context *pipe, unsigned start_slot,
                       unsigned num_viewports,
                       const struct pipe_viewport_state *viewport)
{
   if (start_slot > IR_MAX_VIEWPORTS || num_viewports > IR_MAX_VIEWPORTS - start_slot)
      ir_reject("viewport state range");
   if (num_viewports)
      memcpy(&ir_context(pipe)->viewport[start_slot], viewport,
             num_viewports * sizeof(*viewport));
}

static void
ir_set_scissor_states(struct pipe_context *pipe, unsigned start_slot,
                      unsigned num_scissors,
                      const struct pipe_scissor_state *scissor)
{
   if (start_slot > IR_MAX_VIEWPORTS || num_scissors > IR_MAX_VIEWPORTS - start_slot)
      ir_reject("scissor state range");
   if (num_scissors)
      memcpy(&ir_context(pipe)->scissor[start_slot], scissor,
             num_scissors * sizeof(*scissor));
}

static void
ir_set_constant_buffer(struct pipe_context *pipe, mesa_shader_stage shader,
                       unsigned index, const struct pipe_constant_buffer *buf)
{
   struct ir_context *ctx = ir_context(pipe);

   if (index >= IR_MAX_CONST_BUFFERS ||
       (shader != MESA_SHADER_VERTEX && shader != MESA_SHADER_FRAGMENT &&
        shader != MESA_SHADER_COMPUTE && shader != MESA_SHADER_GEOMETRY &&
        shader != MESA_SHADER_TESS_CTRL && shader != MESA_SHADER_TESS_EVAL))
      return;

   util_copy_constant_buffer(&ctx->cb[ir_stage_index(shader)][index], buf);
}

static void *
ir_create_vertex_elements_state(struct pipe_context *pipe, unsigned count,
                                const struct pipe_vertex_element *elements)
{
   struct ir_elements *state;

   if (count > PIPE_MAX_ATTRIBS)
      return NULL;

   state = CALLOC_STRUCT(ir_elements);
   if (!state)
      return NULL;

   state->count = count;
   memcpy(state->element, elements, count * sizeof(*elements));
   return state;
}

static void
ir_bind_vertex_elements_state(struct pipe_context *pipe, void *state)
{
   ir_context(pipe)->elements = state;
}

static void
ir_set_vertex_buffers(struct pipe_context *pipe, unsigned count,
                      const struct pipe_vertex_buffer *buffers)
{
   struct ir_context *ctx = ir_context(pipe);

   if (count > PIPE_MAX_ATTRIBS)
      ir_reject("too many vertex buffers");

   /* Takes and drops resource references; user buffers are not referenced. */
   util_set_vertex_buffers_count(ctx->vb, &ctx->num_vb, buffers, count);
}

/*
 * Shaders
 */

static void ir_shader_emit_execute(void *data, void *gdata, int index);
static void ir_shader_emit_cleanup(void *data, void *gdata, int index);

static void *
ir_create_shader_state(struct pipe_context *pipe,
                       const struct pipe_shader_state *templ)
{
   struct ir_shader *shader;

   if (templ->type != PIPE_SHADER_IR_NIR && templ->type != PIPE_SHADER_IR_TGSI)
      ir_reject("shader IR");

   shader = CALLOC_STRUCT(ir_shader);
   if (!shader)
      return NULL;

   /* util_blitter supplies TGSI; both paths use the same owned NIR compiler. */
   shader->nir = templ->type == PIPE_SHADER_IR_NIR ? templ->ir.nir :
      tgsi_to_nir(templ->tokens, pipe->screen, false);
   if (!shader->nir) {
      FREE(shader);
      return NULL;
   }
   const struct pipe_caps image_caps = {0};
   gl_nir_lower_images(shader->nir, &image_caps, false);
   atomic_init(&shader->refs, 1);
   atomic_init(&shader->emitted, false);
   util_queue_fence_init(&shader->emit_fence);
   shader->stream_output = templ->stream_output;
   uint64_t outputs = shader->nir->info.outputs_written;
   unsigned index = 0;
   while (outputs) {
      unsigned slot = u_bit_scan64(&outputs);
      shader->output_slot[index++] = slot;
   }

   /* Vertex elements map to inputs by index unless the NIR says otherwise. */
   for (unsigned i = 0; i < IR_MAX_SLOTS; i++)
      shader->input_slot[i] = i;

   nir_foreach_shader_in_variable(var, shader->nir) {
      unsigned slot = var->data.location;
      unsigned driver = var->data.driver_location;

      const struct glsl_type *type =
          (shader->nir->info.stage == MESA_SHADER_GEOMETRY ||
           ((shader->nir->info.stage == MESA_SHADER_TESS_CTRL ||
             shader->nir->info.stage == MESA_SHADER_TESS_EVAL) &&
            !var->data.patch))
              ? glsl_get_array_element(var->type)
              : var->type;
      if (var->data.patch)
         continue;
      unsigned count = glsl_count_attribute_slots(type, false);
      bool dual = shader->nir->info.stage == MESA_SHADER_VERTEX &&
                  glsl_type_is_dual_slot(glsl_without_array(type));
      if (slot >= IR_MAX_SLOTS || count > IR_MAX_SLOTS - slot ||
          driver >= IR_MAX_SLOTS || count > IR_MAX_SLOTS - driver)
         ir_reject("shader input slot range");
      for (unsigned i = 0; i < count; i++) {
         /* Mesa CSO/u_vbuf already split native64 attributes into raw32
          * elements. Each pair supplies one low/high dvec2 input.
          */
         shader->input_slot[driver + i] = slot + (dual ? i / 2 : i) +
                                        (dual && (i & 1) ? IR_VERTEX_HIGH_SLOTS : 0);
         shader->inputs |= UINT64_C(1) << (slot + i);
      }
   }

   struct ir_screen *screen = ir_screen(pipe->screen);
   unsigned pending = atomic_load(&screen->shader_jobs);
   while (pending < IR_COMPILE_JOBS && util_queue_is_initialized(&screen->shader_queue)) {
      if (atomic_compare_exchange_weak(&screen->shader_jobs, &pending, pending + 1)) {
         shader->emit_screen = screen;
         shader->emit_queued = true;
         atomic_fetch_add(&shader->refs, 1);
         util_queue_add_job(&screen->shader_queue, shader, &shader->emit_fence,
                            ir_shader_emit_execute, ir_shader_emit_cleanup, 0);
         break;
      }
   }
   return shader;
}

static void
ir_shader_release(struct ir_shader *shader)
{
   if (atomic_fetch_sub(&shader->refs, 1) != 1)
      return;
   util_queue_fence_destroy(&shader->emit_fence);
   free(shader->emit_error);
   ralloc_free(shader->nir);
   free(shader->source);
   free(shader->generic);
   FREE(shader);
}

static void
ir_program_release(struct ir_program *program)
{
   if (--program->refs)
      return;
   ir_shader_release(program->vs);
   ir_shader_release(program->fs);
   if (program->gs)
      ir_shader_release(program->gs);
   if (program->tcs)
      ir_shader_release(program->tcs);
   if (program->tes)
      ir_shader_release(program->tes);
   FREE(program);
}

static void
ir_delete_shader_state(struct pipe_context *pipe, void *state)
{
   struct ir_context *ctx = ir_context(pipe);
   struct ir_shader *shader = state;
   if (!shader)
      return;
   struct ir_screen *screen = ir_screen(pipe->screen);
   simple_mtx_lock(screen->submit_mutex);
   struct ir_program **link = &ctx->programs;
   while (*link) {
      struct ir_program *program = *link;
      if (program->vs == shader || program->fs == shader ||
          program->gs == shader || program->tcs == shader ||
          program->tes == shader) {
         *link = program->next;
         ir_program_release(program);
      } else {
         link = &program->next;
      }
   }
   if (ctx->vs == shader)
      ctx->vs = NULL;
   if (ctx->fs == shader)
      ctx->fs = NULL;
   if (ctx->cs == shader)
      ctx->cs = NULL;
   if (ctx->gs == shader)
      ctx->gs = NULL;
   if (ctx->tcs == shader)
      ctx->tcs = NULL;
   if (ctx->tes == shader)
      ctx->tes = NULL;
   ir_shader_release(shader);
   simple_mtx_unlock(screen->submit_mutex);
}

static void
ir_bind_vs_state(struct pipe_context *pipe, void *state)
{
   ir_context(pipe)->vs = state;
   ir_prewarm(ir_context(pipe), false);
}

static void
ir_bind_fs_state(struct pipe_context *pipe, void *state)
{
   ir_context(pipe)->fs = state;
   ir_prewarm(ir_context(pipe), false);
}

static void ir_set_patch_vertices(struct pipe_context *pipe, uint8_t n)
{
   ir_context(pipe)->patch_vertices = n;
}
static void ir_bind_tcs_state(struct pipe_context *pipe, void *state)
{
   ir_context(pipe)->tcs = state;
}
static void ir_bind_tes_state(struct pipe_context *pipe, void *state)
{
   ir_context(pipe)->tes = state;
}
static void ir_set_tess_state(struct pipe_context *pipe, const float *outer,
                              const float *inner)
{
   memcpy(ir_context(pipe)->tess_outer, outer, 16);
   memcpy(ir_context(pipe)->tess_inner, inner, 8);
}

static void
ir_bind_gs_state(struct pipe_context *pipe, void *state)
{
   ir_context(pipe)->gs = state;
   ir_prewarm(ir_context(pipe), false);
}

/* Worker owns a shader ref. NIR is immutable and ir_nir_emit clones it. Errors
 * are published, not fatal on the worker: unused unsupported shaders may die. */
static void
ir_shader_emit_execute(void *data, void *gdata, int index)
{
   struct ir_shader *shader = data;
   const char *name =
       shader->nir->info.stage == MESA_SHADER_VERTEX      ? "ir_vs"
       : shader->nir->info.stage == MESA_SHADER_FRAGMENT  ? "ir_fs"
       : shader->nir->info.stage == MESA_SHADER_GEOMETRY  ? "ir_gs"
       : shader->nir->info.stage == MESA_SHADER_TESS_CTRL ? "ir_tcs"
       : shader->nir->info.stage == MESA_SHADER_TESS_EVAL ? "ir_tes"
                                                          : "ir_cs";
   shader->source = ir_nir_emit(shader->nir, name, &shader->resources, &shader->emit_error);
   if (shader->source) {
      unsigned char digest[BLAKE3_OUT_LEN];
      char hex[BLAKE3_HEX_LEN];
      _mesa_blake3_compute(shader->source, strlen(shader->source), digest);
      _mesa_blake3_format(hex, digest);
      snprintf(shader->name, sizeof(shader->name), "%s_%s", name, hex);
      free(shader->source);
      shader->source = ir_nir_emit_with_generic(shader->nir, shader->name, &shader->resources,
                                   &shader->generic, &shader->emit_error);
   }
   atomic_store_explicit(&shader->emitted, true, memory_order_release);
}

static void
ir_shader_emit_cleanup(void *data, void *gdata, int index)
{
   struct ir_shader *shader = data;
   atomic_fetch_sub(&shader->emit_screen->shader_jobs, 1);
   ir_shader_release(shader);
}

static void
ir_shader_emit(struct ir_shader *shader, const char *name, const char *label,
               const char *reject)
{
   if (shader->emit_queued)
      util_queue_fence_wait(&shader->emit_fence);
   else if (!atomic_load_explicit(&shader->emitted, memory_order_acquire))
      ir_shader_emit_execute(shader, NULL, -1);
   atomic_load_explicit(&shader->emitted, memory_order_acquire);
   if (!shader->source) {
      fprintf(stderr, "instinct %s: %s\n", label,
              shader->emit_error ? shader->emit_error : "out of memory");
      ir_reject(reject);
   }
}

static void *
ir_create_compute_state(struct pipe_context *pipe, const struct pipe_compute_state *templ)
{
   if (templ->ir_type != PIPE_SHADER_IR_NIR)
      ir_reject("compute shader IR");
   struct pipe_shader_state shader = {.type = PIPE_SHADER_IR_NIR};
   shader.ir.nir = (nir_shader *)templ->prog;
   return ir_create_shader_state(pipe, &shader);
}

static void
ir_bind_compute_state(struct pipe_context *pipe, void *state)
{
   ir_context(pipe)->cs = state;
   ir_prewarm(ir_context(pipe), true);
}

static void
ir_get_compute_state_info(struct pipe_context *pipe, void *state,
                          struct pipe_compute_state_object_info *info)
{
   *info = (struct pipe_compute_state_object_info){
      .max_threads = 1024, .preferred_simd_size = 64,
   };
}

static void
ir_set_shader_buffers(struct pipe_context *pipe, mesa_shader_stage stage,
                      unsigned start, unsigned count,
                      const struct pipe_shader_buffer *buffers, unsigned writable)
{
   if ((stage != MESA_SHADER_COMPUTE && stage != MESA_SHADER_FRAGMENT &&
        stage != MESA_SHADER_VERTEX) || start > IR_MAX_SHADER_BUFFERS ||
       count > IR_MAX_SHADER_BUFFERS - start)
      ir_reject("shader buffer binding");
   struct ir_context *ctx = ir_context(pipe);
   for (unsigned i = 0; i < count; i++) {
      struct pipe_shader_buffer *dst = &ctx->buffers[ir_stage_index(stage)][start + i];
      util_copy_shader_buffer(dst, buffers ? &buffers[i] : NULL);
   }
}

static void
ir_set_shader_images(struct pipe_context *pipe, mesa_shader_stage stage,
                     unsigned start, unsigned count, unsigned unbind,
                     const struct pipe_image_view *images)
{
   if ((stage != MESA_SHADER_COMPUTE && stage != MESA_SHADER_FRAGMENT) || start > IR_MAX_IMAGES ||
       count > IR_MAX_IMAGES - start || unbind > IR_MAX_IMAGES - start - count)
      ir_reject("images require compute-only binding within image limits");
   struct ir_context *ctx = ir_context(pipe);
   for (unsigned i = 0; i < count + unbind; i++) {
      struct pipe_image_view *dst = &ctx->images[ir_stage_index(stage)][start + i];
      const struct pipe_image_view *src = i < count && images ? &images[i] : NULL;
      util_copy_image_view(dst, src);
   }
}

static unsigned
ir_record_shader_resources(struct ir_context *ctx, struct ir_frame *frame, unsigned stage,
                           const struct ir_shader *shader, unsigned *needs_quads);

static unsigned
ir_record_uniforms(struct ir_context *ctx, struct ir_frame *frame, unsigned stage)
{
   STATIC_ASSERT(offsetof(struct ir_ubo_table, sizes) ==
                 IR_MAX_CONST_BUFFERS * sizeof(void *));
   struct ir_ubo_table table = {0};
   unsigned offsets[IR_MAX_CONST_BUFFERS] = {0};
   for (unsigned i = 0; i < IR_MAX_CONST_BUFFERS; i++) {
      const struct pipe_constant_buffer *cb = &ctx->cb[stage][i];
      if (cb->buffer && cb->buffer_offset < cb->buffer->width0) {
         ir_frame_reference(frame, cb->buffer);
         table.buffers[i] = (uint8_t *)ir_resource(cb->buffer)->device + cb->buffer_offset;
         table.sizes[i] = MIN2(cb->buffer_size, cb->buffer->width0 - cb->buffer_offset);
      } else if (cb->user_buffer && cb->buffer_size) {
         offsets[i] = ir_frame_alloc(frame, cb->user_buffer, cb->buffer_size);
         table.sizes[i] = cb->buffer_size;
      }
   }
   unsigned offset = ir_frame_alloc(frame, &table, sizeof(table));
   for (unsigned i = 0; i < IR_MAX_CONST_BUFFERS; i++) {
      if (offsets[i])
         ir_frame_relocate(frame, offset + i * sizeof(void *), offsets[i]);
   }
   return offset;
}

static void
ir_launch_grid(struct pipe_context *pipe, const struct pipe_grid_info *info)
{
   struct ir_context *ctx = ir_context(pipe);
   if (ir_context_device_lost(ctx) || !ir_check_render_condition(pipe))
      return;
   if (!ctx->cs || info->variable_shared_mem)
      ir_reject("missing shader or variable-memory compute dispatch");
   unsigned threads = 1;
   for (unsigned i = 0; i < 3; i++) {
      if (!info->block[i] || info->block[i] > (i == 2 ? 64 : 1024) ||
          (!info->indirect && info->grid[i] > 65535) || info->last_block[i])
         ir_reject("compute grid limits");
      if (!info->indirect && !info->grid[i])
         return;
      if (!ctx->cs->nir->info.workgroup_size_variable &&
          info->block[i] != ctx->cs->nir->info.workgroup_size[i])
         ir_reject("compute local size mismatch");
      threads *= info->block[i];
   }
   if (threads > 1024)
      ir_reject("compute block size");
   ir_shader_emit(ctx->cs, "ir_cs", "CS", "compute shader compilation");
   ir_prewarm(ctx, true);
   if (ctx->cs->resources.shared_size > 32768)
      ir_reject("compute shared memory limit");

   struct ir_screen *screen = ir_screen(pipe->screen);
   simple_mtx_lock(screen->submit_mutex);
   /* A dispatch is a write boundary for every bound SSBO, including other
    * contexts' deferred users. Ordered epochs handle subsequent local work.
    */
   for (unsigned i = 0; i < IR_MAX_SHADER_BUFFERS; i++) {
      if (ctx->buffers[IR_STAGE_COMPUTE][i].buffer)
         ir_submit_users_except(screen, ctx->buffers[IR_STAGE_COMPUTE][i].buffer, NULL, ctx);
   }
   for (unsigned i = 0; i < IR_MAX_IMAGES; i++) {
      if (ctx->images[IR_STAGE_COMPUTE][i].resource)
         ir_submit_users_except(screen, ctx->images[IR_STAGE_COMPUTE][i].resource, NULL, ctx);
   }
   if (info->indirect)
      ir_submit_users_except(screen, info->indirect, NULL, ctx);
   if (ir_context_device_lost(ctx)) {
      simple_mtx_unlock(screen->submit_mutex);
      return;
   }
   struct ir_frame *frame = ir_recording_frame(ctx);
   ir_finish_clears(frame);
   struct ir_compute cs = {.shader = ctx->cs};
   cs.ubos = ir_record_uniforms(ctx, frame, IR_STAGE_COMPUTE);
   unsigned needs_quads = 0;
   cs.resources = ir_record_shader_resources(ctx, frame, IR_STAGE_COMPUTE, ctx->cs, &needs_quads);
   struct ir_shader_resources *resources =
      (void *)((uint8_t *)frame->upload.data + cs.resources);
   memcpy(resources->grid_base, info->grid_base, sizeof(resources->grid_base));
   if (info->indirect) {
      struct ir_resource *res = ir_resource(info->indirect);
      if (info->indirect->target != PIPE_BUFFER || (info->indirect_offset & 3) ||
          info->indirect_offset > res->size || res->size - info->indirect_offset < 12)
         ir_reject("indirect compute argument bounds/alignment");
      resources->indirect_grid = (struct ir_shader_buffer){
         .address = (uintptr_t)res->device + info->indirect_offset, .size = 12,
      };
      ir_frame_reference(frame, info->indirect);
   }
   memcpy(cs.block, info->block, sizeof(cs.block));
   if (info->indirect) {
      /* Bounded physical launch; GPU scheduler covers every logical group. */
      cs.grid[0] = 256;
      cs.grid[1] = cs.grid[2] = 1;
   } else {
      memcpy(cs.grid, info->grid, sizeof(cs.grid));
   }
   struct ir_command *cmd = util_dynarray_grow(&frame->commands, struct ir_command, 1);
   if (!cmd)
      ir_reject("compute command allocation");
   *cmd = (struct ir_command){.compute = true, .cs = cs};
   cs.shader->refs++;
   if (frame->profile.enabled)
      frame->profile.dispatches++;
   simple_mtx_unlock(screen->submit_mutex);
}

/* Find or build the module for the currently bound shader pair. */
static struct ir_program *
ir_get_program(struct ir_context *ctx)
{
   struct ir_program *program;

   if (!ctx->vs || !ctx->fs)
      ir_reject("draw without shaders");

   for (program = ctx->programs; program; program = program->next) {
      if (program->vs == ctx->vs && program->fs == ctx->fs &&
          program->gs == ctx->gs && program->tcs == ctx->tcs &&
          program->tes == ctx->tes)
         return program;
   }

   ir_shader_emit(ctx->vs, "ir_vs", "VS", "vertex shader compilation");
   ir_shader_emit(ctx->fs, "ir_fs", "FS", "fragment shader compilation");
   if (ctx->gs)
      ir_shader_emit(ctx->gs, "ir_gs", "GS", "geometry shader compilation");
   if (ctx->tcs)
      ir_shader_emit(ctx->tcs, "ir_tcs", "TCS", "tess control compilation");
   if (ctx->tes)
      ir_shader_emit(ctx->tes, "ir_tes", "TES", "tess eval compilation");
   program = CALLOC_STRUCT(ir_program);
   if (!program)
      ir_reject("program allocation");

   ir_prewarm(ctx, false);
   program->refs = 1;
   ctx->vs->refs++;
   ctx->fs->refs++;
   program->vs = ctx->vs;
   program->fs = ctx->fs;
   program->gs = ctx->gs;
   program->tcs = ctx->tcs;
   program->tes = ctx->tes;
   if (ctx->tcs)
      ctx->tcs->refs++;
   if (ctx->tes)
      ctx->tes->refs++;
   if (ctx->gs)
      ctx->gs->refs++;
   program->next = ctx->programs;
   ctx->programs = program;
   return program;
}

/*
 * Draw
 */

static bool
ir_prim_is_supported(unsigned mode)
{
   return mode <= MESA_PRIM_TRIANGLE_STRIP_ADJACENCY || mode == MESA_PRIM_PATCHES;
}

static unsigned
ir_triangle_count(unsigned mode, unsigned count)
{
   uint64_t triangles = mode == MESA_PRIM_LINE_LOOP ? (count >= 2 ? count : 0) :
                        u_prims_for_vertices(mode, count);
   if (mode == MESA_PRIM_QUADS || mode == MESA_PRIM_QUAD_STRIP)
      triangles *= 2;
   if (triangles > UINT32_MAX / 3)
      ir_reject("converted index count overflow");
   return triangles;
}

/* Metadata-only instantiation: no draw context, vertex access, or shading.
 * Draw's LAST quad-strip decomposition has the same diagonal as u_indices.
 * For FIRST, reverse each triangle pair and rotate its second output so the
 * dense index order and provoking vertex remain exactly u_indices' contract.
 */
static void
ir_polygon_triangle(unsigned mode, bool first, unsigned *triangle,
                    unsigned flags, unsigned a, unsigned b, unsigned c,
                    uint32_t *indices, unsigned char *masks)
{
   unsigned t = (*triangle)++;
   unsigned mask = flags & DRAW_PIPE_EDGE_FLAG_ALL;
   if (mode == MESA_PRIM_QUAD_STRIP && first) {
      t ^= 1;
      if (t & 1) {
         unsigned old = a;
         a = b; b = c; c = old;
         mask = (mask >> 1) | ((mask & 1) << 2);
      }
   }
   indices[t * 3] = a;
   indices[t * 3 + 1] = b;
   indices[t * 3 + 2] = c;
   if (masks)
      masks[t] = mask;
}

#define FUNC ir_decompose_polygon
#define FUNC_VARS unsigned prim, unsigned count, bool flatshade_first, uint32_t *indices, unsigned char *masks
#define LOCAL_VARS unsigned triangle = 0; const unsigned prim_flags = 0; \
   const bool quads_flatshade_last = false; \
   const bool last_vertex_last = !flatshade_first || prim == MESA_PRIM_QUAD_STRIP;
#define GET_ELT(i) (i)
#define POINT(a) do { ir_reject("polygon metadata only"); } while (0)
#define LINE(flags, a, b) do { ir_reject("polygon metadata only"); } while (0)
#define TRIANGLE(flags, a, b, c) \
   ir_polygon_triangle(prim, flatshade_first, &triangle, flags, a, b, c, indices, masks)
#include "draw/draw_decompose_tmp.h"

/* Indices address dense fetched vertices, even for an indexed API draw. */
static void
ir_build_triangles(unsigned mode, unsigned count, unsigned num_triangles,
                   bool flatshade_first, uint32_t *indices, unsigned char *masks)
{
   if (mode == MESA_PRIM_QUADS || mode == MESA_PRIM_QUAD_STRIP || mode == MESA_PRIM_POLYGON) {
      ir_decompose_polygon(mode, count, flatshade_first, indices, masks);
      return;
   }
   static util_once_flag once = UTIL_ONCE_FLAG_INIT;
   enum mesa_prim out_prim;
   unsigned index_size, out_count;
   unsigned pv = flatshade_first ? PV_FIRST : PV_LAST;
   u_generate_func generate;

   if (mode >= MESA_PRIM_LINES_ADJACENCY &&
       mode <= MESA_PRIM_TRIANGLE_STRIP_ADJACENCY) {
      bool line = mode == MESA_PRIM_LINES_ADJACENCY ||
                  mode == MESA_PRIM_LINE_STRIP_ADJACENCY;
      for (unsigned prim = 0; prim < num_triangles; prim++) {
         for (unsigned v = 0; v < 3; v++) {
            /* Mesa's full topology templates preserve strip winding and
             * provoking vertices; adjacency-only vertices do not rasterize.
             */
            unsigned core = line ? (v ? 2 : 1) : v * 2;
            indices[prim * 3 + v] = poly_vertex_id_for_topology(
               mode, flatshade_first, prim, core, num_triangles);
         }
      }
      return;
   }

   /* Mesa's generated index tables have process-wide initialization. */
   util_call_once(&once, u_index_init);
   u_trim_pipe_prim(mode, &count);
   unsigned output_mode = (mode < MESA_PRIM_TRIANGLES ||
                           mode == MESA_PRIM_LINES_ADJACENCY ||
                           mode == MESA_PRIM_LINE_STRIP_ADJACENCY) ?
      (mode == MESA_PRIM_POINTS ? MESA_PRIM_POINTS : MESA_PRIM_LINES) :
      MESA_PRIM_TRIANGLES;
   unsigned vertices = output_mode == MESA_PRIM_POINTS ? 1 :
                       output_mode == MESA_PRIM_LINES ? 2 : 3;
   u_index_generator(BITFIELD_BIT(output_mode), mode, 0, count,
                     pv, pv, &out_prim, &index_size, &out_count, &generate);
   assert(out_prim == output_mode && out_count == num_triangles * vertices);
   generate(0, out_count, indices);

   /* The raster ABI uses uint32 indices. Widen the small-index result in place. */
   if (index_size == 2) {
      for (unsigned i = out_count; i > 0; i--) {
         uint16_t index;
         memcpy(&index, (uint8_t *)indices + (i - 1) * sizeof(index),
                sizeof(index));
         indices[i - 1] = index;
      }
   }
   if (vertices < 3) {
      for (unsigned i = num_triangles; i > 0; i--) {
         unsigned a = indices[(i - 1) * vertices];
         unsigned b = indices[(i - 1) * vertices + vertices - 1];
         indices[(i - 1) * 3] = a;
         indices[(i - 1) * 3 + 1] = b;
         indices[(i - 1) * 3 + 2] = b;
      }
   }
}

/* Interpolation mode of one fragment shader input. */
static unsigned
ir_input_interp(const struct pipe_rasterizer_state *rast,
                const nir_variable *var)
{
   switch (var->data.interpolation) {
   case INTERP_MODE_FLAT:
      return IR_RASTER_INTERP_FLAT;
   case INTERP_MODE_NOPERSPECTIVE:
      return IR_RASTER_INTERP_LINEAR;
   case INTERP_MODE_NONE:
      /*
       * Integers cannot be interpolated.  Legacy colors follow the shade
       * model: the frontend leaves them as NONE and sets rasterizer.flatshade
       * because caps.flatshade is true.
       */
      if (glsl_base_type_is_integer(glsl_get_base_type(glsl_without_array(var->type))))
         return IR_RASTER_INTERP_FLAT;
      if (rast->flatshade &&
          (var->data.location == VARYING_SLOT_COL0 ||
           var->data.location == VARYING_SLOT_COL1 ||
           var->data.location == VARYING_SLOT_BFC0 ||
           var->data.location == VARYING_SLOT_BFC1))
         return IR_RASTER_INTERP_FLAT;
      return IR_RASTER_INTERP_SMOOTH;
   default:
      return IR_RASTER_INTERP_SMOOTH;
   }
}

/* Only depth formats the raster kernel can store are mapped. */
static unsigned
ir_raster_depth_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_Z16_UNORM:
      return IR_RASTER_DEPTH_Z16;
   case PIPE_FORMAT_Z32_FLOAT:
      return IR_RASTER_DEPTH_Z32F;
   case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
      return IR_RASTER_DEPTH_Z32FS8;
   case PIPE_FORMAT_Z24_UNORM_S8_UINT:
   case PIPE_FORMAT_Z24X8_UNORM:
      return IR_RASTER_DEPTH_Z24S8;
   default:
      /* Stencil-only (S8_UINT) has no depth; never treat it as Z24. */
      return IR_RASTER_DEPTH_NONE;
   }
}

static bool
ir_blend_factor_supported(unsigned factor)
{
   switch (factor) {
   case PIPE_BLENDFACTOR_ONE:
   case PIPE_BLENDFACTOR_ZERO:
   case PIPE_BLENDFACTOR_SRC_COLOR:
   case PIPE_BLENDFACTOR_INV_SRC_COLOR:
   case PIPE_BLENDFACTOR_DST_COLOR:
   case PIPE_BLENDFACTOR_INV_DST_COLOR:
   case PIPE_BLENDFACTOR_SRC_ALPHA:
   case PIPE_BLENDFACTOR_INV_SRC_ALPHA:
   case PIPE_BLENDFACTOR_DST_ALPHA:
   case PIPE_BLENDFACTOR_INV_DST_ALPHA:
   case PIPE_BLENDFACTOR_CONST_COLOR:
   case PIPE_BLENDFACTOR_INV_CONST_COLOR:
   case PIPE_BLENDFACTOR_CONST_ALPHA:
   case PIPE_BLENDFACTOR_INV_CONST_ALPHA:
   case PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE:
   case PIPE_BLENDFACTOR_SRC1_COLOR:
   case PIPE_BLENDFACTOR_INV_SRC1_COLOR:
   case PIPE_BLENDFACTOR_SRC1_ALPHA:
   case PIPE_BLENDFACTOR_INV_SRC1_ALPHA:
      return true;
   default:
      return false;
   }
}

static void
ir_fill_raster_state(struct ir_context *ctx, struct ir_raster_state *state,
                     void **depth)
{
   const struct pipe_rasterizer_state *rast = &ctx->rasterizer;
   uint64_t inputs = ctx->fs->inputs;

   memset(state, 0, sizeof(*state));
   *depth = NULL;

   state->view_index = ctx->view_index;
   state->sample_count = util_framebuffer_get_num_samples(&ctx->fb);
   state->sample_mask = ctx->sample_mask;
   state->multisample = rast->multisample;
   state->per_sample = ctx->min_samples > 1 || rast->force_persample_interp ||
                       ctx->fs->resources.per_sample || ctx->fs->nir->info.fs.uses_sample_shading;
   state->alpha_to_coverage = ctx->blend.alpha_to_coverage;
   state->alpha_to_coverage_dither = ctx->blend.alpha_to_coverage_dither;
   state->alpha_to_one = ctx->blend.alpha_to_one;
   state->width = rast->rasterizer_discard ? MAX2(ctx->fb.width, 1) : ctx->fb.width;
   state->height = rast->rasterizer_discard ? MAX2(ctx->fb.height, 1) : ctx->fb.height;
   state->position_slot = VARYING_SLOT_POS;
   if (ctx->gs)
      state->primitive_id_slot = VARYING_SLOT_PRIMITIVE_ID + 1;
   state->nr_cbufs = ctx->fb.nr_cbufs;
   state->layers = MAX2(util_framebuffer_get_num_layers(&ctx->fb), 1);
   state->layered = ctx->fb.layers > 0;
   if (state->layers > 2048)
      ir_reject("framebuffer layer count");
   if (ctx->gs && (ctx->gs->nir->info.outputs_written & VARYING_BIT_LAYER))
      state->layer_slot = VARYING_SLOT_LAYER + 1;
   if (ctx->gs && (ctx->gs->nir->info.outputs_written & VARYING_BIT_VIEWPORT))
      state->viewport_slot = VARYING_SLOT_VIEWPORT + 1;
   if (state->nr_cbufs > IR_MAX_RENDER_TARGETS)
      ir_reject("render target count");
   uint64_t outputs = ctx->fs->nir->info.outputs_written;
   state->color_outputs = (outputs & BITFIELD64_BIT(FRAG_RESULT_COLOR)) ? 0xff :
      (outputs >> FRAG_RESULT_DATA0) & 0xff;
   if (outputs & BITFIELD64_BIT(FRAG_RESULT_DUAL_SRC_BLEND))
      state->color_outputs |= 1u;

   memcpy(state->viewport_scale, ctx->viewport[0].scale, sizeof(state->viewport_scale));
   memcpy(state->viewport_translate, ctx->viewport[0].translate,
          sizeof(state->viewport_translate));

   state->logicop_enable = ctx->blend.logicop_enable;
   state->logicop_func = ctx->blend.logicop_func;
   if (state->logicop_enable && state->logicop_func > PIPE_LOGICOP_SET)
      ir_reject("logic operation");
   for (unsigned rt = 0; rt < state->nr_cbufs; rt++) {
      const struct pipe_rt_blend_state *blend =
         &ctx->blend.rt[ctx->blend.independent_blend_enable ? rt : 0];
      struct ir_color_state *color = &state->cbufs[rt];
      color->mask = blend->colormask;
      bool floating = ctx->fb.cbufs[rt].texture &&
                      util_format_is_float(ctx->fb.cbufs[rt].format);
      /* Mesa supplies advanced blending through the global mode, not the
       * standard rt[].blend_enable bit. The frontend validates its one-RT use.
       */
      color->blend_enable = (blend->blend_enable || ctx->blend.advanced_blend_func) &&
                            (!state->logicop_enable || floating);
      if (!color->blend_enable)
         continue;
      color->advanced_blend = state->logicop_enable ? 0 : ctx->blend.advanced_blend_func;
      if (color->advanced_blend) {
         if (color->advanced_blend > PIPE_ADVANCED_BLEND_HSL_LUMINOSITY)
            ir_reject("advanced blend equation");
         continue;
      }
      color->blend_func[0] = blend->rgb_func;
      color->blend_func[1] = blend->alpha_func;
      color->blend_src[0] = blend->rgb_src_factor;
      color->blend_src[1] = blend->alpha_src_factor;
      color->blend_dst[0] = blend->rgb_dst_factor;
      color->blend_dst[1] = blend->alpha_dst_factor;
      for (unsigned i = 0; i < 2; i++) {
         if (color->blend_func[i] > PIPE_BLEND_MAX)
            ir_reject("blend equation");
         if (color->blend_func[i] == PIPE_BLEND_MIN || color->blend_func[i] == PIPE_BLEND_MAX)
            color->blend_src[i] = color->blend_dst[i] = PIPE_BLENDFACTOR_ONE;
         else if (!ir_blend_factor_supported(color->blend_src[i]) ||
                  !ir_blend_factor_supported(color->blend_dst[i]))
            ir_reject("blend factor");
      }
   }
   for (unsigned i = 0; i < 4; i++)
      state->blend_color[i] = ctx->blend_color.color[i];
   state->depth_test = ctx->dsa.depth_enabled;
   state->depth_write = ctx->dsa.depth_writemask;
   state->depth_func = ctx->dsa.depth_func;
   if (ctx->fs->nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_STENCIL))
      ir_reject("shader stencil reference export");
   state->alpha_enable = ctx->dsa.alpha_enabled;
   state->alpha_func = ctx->dsa.alpha_func;
   state->alpha_ref = ctx->dsa.alpha_ref_value;
   state->stencil_enable = ctx->dsa.stencil[0].enabled;
   for (unsigned face = 0; face < 2; face++) {
      unsigned index = face && ctx->dsa.stencil[1].enabled ? 1 : 0;
      const struct pipe_stencil_state *stencil = &ctx->dsa.stencil[index];
      state->stencil[face] = (struct ir_stencil_state) {
         .func = stencil->func,
         .fail_op = stencil->fail_op,
         .zfail_op = stencil->zfail_op,
         .zpass_op = stencil->zpass_op,
         .value_mask = stencil->valuemask,
         .write_mask = stencil->writemask,
         .ref = ctx->stencil_ref.ref_value[index],
      };
   }
   if (ctx->fs->nir->info.fs.early_and_late_fragment_tests)
      ir_reject("combined early and late fragment tests");
   state->early_fragment_tests = ctx->fs->nir->info.fs.early_fragment_tests;
   if (!state->early_fragment_tests && (ctx->fs->nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH)))
      state->depth_output = FRAG_RESULT_DEPTH + 1;

   state->cull_face = rast->cull_face;
   /* Gallium defines winding in Y-down coordinates; our edge sign is Y-up. */
   state->front_ccw = !rast->front_ccw;
   state->face_slot = VARYING_SLOT_FACE;
   state->point_quad = rast->point_quad_rasterization;
   state->point_bottom_edge = rast->bottom_edge_rule;
   state->sprite_upper_left = rast->sprite_coord_mode == PIPE_SPRITE_COORD_UPPER_LEFT;
   if (rast->point_size_per_vertex &&
       ((ctx->gs ? ctx->gs : ctx->tes ? ctx->tes : ctx->vs)->nir->info.outputs_written & VARYING_BIT_PSIZ))
      state->point_size_slot = VARYING_SLOT_PSIZ + 1;
   if (state->point_quad) {
      for (unsigned slot = 0; slot < IR_MAX_SLOTS; slot++) {
         if (slot >= VARYING_SLOT_TEX0 && slot <= VARYING_SLOT_TEX7) {
            unsigned index = slot - VARYING_SLOT_TEX0;
            if (index < 16 && (rast->sprite_coord_enable & (1u << index)))
               state->sprite_inputs[slot / 32] |= 1u << (slot % 32);
         }
      }
      state->sprite_inputs[VARYING_SLOT_PNTC / 32] |=
         1u << (VARYING_SLOT_PNTC % 32);
   }
   state->fill_front = rast->fill_front;
   state->fill_back = rast->fill_back;
   state->polygon_line_width = rast->line_width;
   state->polygon_point_size = CLAMP(rast->point_size, 1.0f, 8.0f);
   const struct ir_shader *edge_producer = ctx->gs ? ctx->gs : ctx->tes ? ctx->tes : ctx->vs;
   state->edgeflag_slot = edge_producer->nir->info.outputs_written & VARYING_BIT_EDGE ? VARYING_SLOT_EDGE + 1 : 0;
   state->polygon_offset_mask = (rast->offset_tri ? 1u : 0u) | (rast->offset_line ? 2u : 0u) | (rast->offset_point ? 4u : 0u);
   state->flatshade_first = rast->flatshade_first;
   state->clip_halfz = rast->clip_halfz;
   state->depth_clip_near = rast->depth_clip_near;
   state->depth_clip_far = rast->depth_clip_far;
   state->depth_clamp = rast->depth_clamp;
   state->clip_plane_enable = rast->clip_plane_enable;
   state->polygon_stipple_enable = rast->poly_stipple_enable;
   memcpy(state->polygon_stipple, ctx->polygon_stipple.stipple, sizeof(state->polygon_stipple));
   state->clip_distance_slot = VARYING_SLOT_CLIP_DIST0;
   const struct ir_shader *producer = ctx->gs ? ctx->gs : ctx->tes ? ctx->tes : ctx->vs;
   state->cull_distance_start = producer->nir->info.clip_distance_array_size;
   state->cull_distance_count = producer->nir->info.cull_distance_array_size;
   if (state->cull_distance_start + state->cull_distance_count > 8)
      ir_reject("combined clip/cull distance size");

   state->scissor_enable = rast->scissor;

   state->needs_quads = ctx->fs->resources.needs_quads;
   state->writes_memory = ctx->fs->resources.writes_memory ||
                          ctx->vs->resources.writes_memory;
   state->active_inputs[0] = (uint32_t)inputs;
   state->active_inputs[1] = inputs >> 32;
   nir_foreach_shader_in_variable(var, ctx->fs->nir) {
      unsigned count = glsl_count_attribute_slots(var->type, false);
      for (unsigned i = 0; i < count; i++) {
         unsigned slot = var->data.location + i;
         state->interpolation[slot] = ir_input_interp(rast, var);
         if (var->data.sample)
            state->per_sample = true;
         if (var->data.centroid)
            state->centroid_inputs[slot / 32] |= 1u << (slot % 32);
      }
   }

   for (unsigned rt = 0; rt < state->nr_cbufs; rt++) {
      struct pipe_surface *surf = &ctx->fb.cbufs[rt];
      if (!surf->texture)
         continue;
      struct ir_color_state *color = &state->cbufs[rt];
      struct ir_resource *res = ir_resource(surf->texture);
      if (surf->level > res->base.last_level || surf->first_layer > surf->last_layer ||
          surf->last_layer >= MAX2(res->base.array_size, u_minify(res->base.depth0, surf->level)))
         ir_reject("color attachment layer view");
      color->layers = surf->last_layer - surf->first_layer + 1;
      color->layer_stride = res->layer[surf->level];

      color->bytes = util_format_get_blocksize(surf->format);
      color->srgb = util_format_is_srgb(surf->format);
      switch (util_format_linear(surf->format)) {
      case PIPE_FORMAT_R8G8B8A8_UNORM:
         color->format = IR_COLOR_RGBA8;
         break;
      case PIPE_FORMAT_B8G8R8A8_UNORM:
         color->format = IR_COLOR_BGRA8;
         break;
      case PIPE_FORMAT_R8G8B8X8_UNORM:
         color->format = IR_COLOR_RGBX8;
         break;
      case PIPE_FORMAT_B8G8R8X8_UNORM:
         color->format = IR_COLOR_BGRX8;
         break;
      case PIPE_FORMAT_B5G6R5_UNORM:
         color->format = IR_COLOR_B5G6R5;
         break;
      case PIPE_FORMAT_B4G4R4A4_UNORM:
         color->format = IR_COLOR_B4G4R4A4;
         break;
      case PIPE_FORMAT_B5G5R5A1_UNORM:
         color->format = IR_COLOR_B5G5R5A1;
         break;
      default:
         color->format = ir_buffer_texture_format(surf->format);
         if (!color->format)
            color->format = ir_added_color_format(surf->format);
         if (!color->format)
            ir_reject("draw color format");
         if (util_format_is_pure_integer(surf->format))
            color->blend_enable = false;
         break;
      }

      color->address = (uintptr_t)res->device +
               ir_resource_offset(res, surf->level, 0, 0, surf->first_layer);
      color->stride = res->stride[surf->level];
      if (rt == 0)
         state->alpha_unorm8 = util_format_is_rgba8_variant(
            util_format_description(util_format_linear(surf->format)));
   }

   if (ctx->fb.zsbuf.texture) {
      struct pipe_surface *surf = &ctx->fb.zsbuf;
      struct ir_resource *res = ir_resource(surf->texture);
      if (surf->level > res->base.last_level || surf->first_layer > surf->last_layer ||
          surf->last_layer >= MAX2(res->base.array_size, u_minify(res->base.depth0, surf->level)))
         ir_reject("depth/stencil attachment layer view");
      state->depth_layers = surf->last_layer - surf->first_layer + 1;
      state->depth_layer_stride = res->layer[surf->level];

      state->depth_format = ir_raster_depth_format(surf->format);
      if (surf->format == PIPE_FORMAT_Z24_UNORM_S8_UINT)
         state->stencil_bytes = 4;
      else if (surf->format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT)
         state->stencil_bytes = 8;
      else if (surf->format == PIPE_FORMAT_S8_UINT)
         state->stencil_bytes = 1;
      if (state->depth_format != IR_RASTER_DEPTH_NONE || state->stencil_bytes) {
         *depth = (uint8_t *)res->device +
                  ir_resource_offset(res, surf->level, 0, 0, surf->first_layer);
         state->depth_stride = res->stride[surf->level];
      }
   }

   if (rast->offset_tri || rast->offset_line || rast->offset_point) {
      state->offset_scale = rast->offset_scale;
      state->offset_clamp = rast->offset_clamp;
      state->offset_units = rast->offset_units;
      state->offset_float = !rast->offset_units_unscaled &&
         (state->depth_format == IR_RASTER_DEPTH_Z32F ||
          state->depth_format == IR_RASTER_DEPTH_Z32FS8);
      if (!rast->offset_units_unscaled && !state->offset_float &&
          rast->offset_units != 0.0f) {
         /* Match llvmpipe's rounding adjustment for normalized depth. */
         double maximum = state->depth_format == IR_RASTER_DEPTH_Z16 ?
                          65535.0 : 16777215.0;
         float adjustment = rast->offset_units > 0.0f ? 0.5f : -0.5f;
         state->offset_units = (rast->offset_units + adjustment) / maximum;
      }
   }
}

static unsigned
ir_texture_wrap(unsigned wrap)
{
   switch (wrap) {
   case PIPE_TEX_WRAP_REPEAT:
      return IR_WRAP_REPEAT;
   case PIPE_TEX_WRAP_CLAMP:
      return IR_WRAP_CLAMP;
   case PIPE_TEX_WRAP_CLAMP_TO_EDGE:
      return IR_WRAP_EDGE;
   case PIPE_TEX_WRAP_CLAMP_TO_BORDER:
      return IR_WRAP_BORDER;
   case PIPE_TEX_WRAP_MIRROR_REPEAT:
      return IR_WRAP_MIRROR;
   case PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE:
      return IR_WRAP_MIRROR_EDGE;
   default:
      ir_reject("texture wrap mode");
   }
}

static void
ir_record_image(struct ir_frame *frame, const struct pipe_image_view *view,
                unsigned max_buffer_elements,
                struct ir_texture *image)
{
   struct pipe_resource *pres = view->resource;
   if (!pres)
      return;
   image->format = ir_image_format(view->format);
   image->bytes = util_format_get_blocksize(view->format);
   unsigned samples = MAX2(pres->nr_samples, 1);
   if (!image->format || MAX2(pres->nr_storage_samples, 1) != samples ||
       (samples != 1 && samples != 2 && samples != 4 && samples != 8) ||
       (view->access & PIPE_IMAGE_ACCESS_TEX2D_FROM_BUFFER))
      ir_reject("image format or sample-count/tex2d-from-buffer view outside bounded scope");
   image->sample_count = samples;
   struct ir_resource *res = ir_resource(pres);
   if (pres->target == PIPE_BUFFER) {
      if (view->u.buf.offset > res->size || view->u.buf.size > res->size - view->u.buf.offset)
         ir_reject("image buffer bounds");
      image->dimension = image->layers = 1;
      image->levels[0] = (struct ir_texture_level){
         .address = (uintptr_t)res->device + view->u.buf.offset,
         .width = MIN2(view->u.buf.size / image->bytes, max_buffer_elements),
         .height = 1, .depth = 1,
      };
   } else {
      unsigned level = view->u.tex.level;
      if (level > pres->last_level || image->bytes != util_format_get_blocksize(pres->format) ||
          (samples > 1 && (level || (pres->target != PIPE_TEXTURE_2D && pres->target != PIPE_TEXTURE_2D_ARRAY))) ||
          (pres->target != PIPE_TEXTURE_1D && pres->target != PIPE_TEXTURE_1D_ARRAY &&
           pres->target != PIPE_TEXTURE_2D && pres->target != PIPE_TEXTURE_2D_ARRAY &&
           pres->target != PIPE_TEXTURE_3D && pres->target != PIPE_TEXTURE_CUBE &&
           pres->target != PIPE_TEXTURE_CUBE_ARRAY && pres->target != PIPE_TEXTURE_RECT))
         ir_reject("image texture level/format/target");
      unsigned depth = pres->target == PIPE_TEXTURE_3D ? u_minify(pres->depth0, level) : MAX2(pres->array_size, 1);
      unsigned first = view->u.tex.first_layer, last = view->u.tex.last_layer;
      if (first > last || last >= depth || (view->u.tex.single_layer_view && first != last))
         ir_reject("image layer bounds");
      image->dimension = pres->target == PIPE_TEXTURE_3D && !view->u.tex.single_layer_view &&
                         !view->u.tex.is_2d_view_of_3d ? 3 :
                         (pres->target == PIPE_TEXTURE_1D || pres->target == PIPE_TEXTURE_1D_ARRAY) ? 1 : 2;
      image->layers = last - first + 1;
      image->levels[0] = (struct ir_texture_level){
         .address = (uintptr_t)res->device + res->offset[level] + (size_t)first * res->layer[level],
         .width = u_minify(pres->width0, level), .height = u_minify(pres->height0, level),
         .stride = res->stride[level], .layer_stride = res->layer[level],
         .depth = image->dimension == 3 ? image->layers : 1,
      };
   }
   ir_frame_reference(frame, pres);
}

static unsigned
ir_record_shader_resources(struct ir_context *ctx, struct ir_frame *frame, unsigned stage,
                            const struct ir_shader *shader, unsigned *needs_quads)
{
   struct ir_shader_resources resources = {0};

   if (stage != IR_STAGE_COMPUTE && !shader->resources.textures && !shader->resources.samplers &&
       !shader->resources.buffers && !shader->resources.images && !shader->generic)
      return 0;
   for (unsigned i = 0; i < IR_MAX_SAMPLERS; i++) {
      if (shader->resources.samplers & (1u << i)) {
         const struct pipe_sampler_state *state = &ctx->samplers[stage][i];
         if (!(ctx->sampler_mask[stage] & (1u << i)) ||
             (state->min_mip_filter != PIPE_TEX_MIPFILTER_NONE &&
              state->min_mip_filter != PIPE_TEX_MIPFILTER_NEAREST &&
              state->min_mip_filter != PIPE_TEX_MIPFILTER_LINEAR) ||
             (state->mag_img_filter != PIPE_TEX_FILTER_NEAREST &&
              state->mag_img_filter != PIPE_TEX_FILTER_LINEAR) ||
             (state->min_img_filter != PIPE_TEX_FILTER_NEAREST &&
              state->min_img_filter != PIPE_TEX_FILTER_LINEAR) ||
             (state->compare_mode != PIPE_TEX_COMPARE_NONE &&
              state->compare_mode != PIPE_TEX_COMPARE_R_TO_TEXTURE) ||
             state->compare_func > PIPE_FUNC_ALWAYS ||
             state->max_anisotropy > 1 ||
             state->reduction_mode != PIPE_TEX_REDUCTION_WEIGHTED_AVERAGE ||
             !isfinite(state->lod_bias) ||
             !isfinite(state->min_lod) || !isfinite(state->max_lod))
            ir_reject("texture sampler state");

         if ((shader->resources.cube_samplers & (1u << i)) &&
             state->unnormalized_coords)
            ir_reject("unnormalized cube sampling");
         struct ir_sampler *sampler = &resources.samplers[i];
         sampler->seamless_cube = state->seamless_cube_map &&
            (shader->resources.cube_samplers & (1u << i));
         sampler->wrap_s = ir_texture_wrap(state->wrap_s);
         sampler->wrap_t = ir_texture_wrap(state->wrap_t);
         if (shader->resources.volume_samplers & (1u << i)) {
            if (state->unnormalized_coords)
               ir_reject("unnormalized 3D sampling");
            sampler->wrap_r = ir_texture_wrap(state->wrap_r);
         }
         sampler->unnormalized = state->unnormalized_coords;
         sampler->compare = state->compare_mode == PIPE_TEX_COMPARE_R_TO_TEXTURE;
         sampler->compare_func = state->compare_func;
         unsigned mip_filter = state->min_mip_filter;
         /* Gather always reads the base level, irrespective of the mip
          * filter. Gallium may retain NEAREST for integer rectangle gathers.
          */
         if (sampler->unnormalized &&
             !(shader->resources.filtered_samplers & (1u << i)))
            mip_filter = PIPE_TEX_MIPFILTER_NONE;
         /* st_convert_sampler forces NEAREST mip selection for integer
          * formats, including single-level rectangle views. Restore the
          * rectangle's no-mipmap state without weakening other validation. */
         const struct pipe_sampler_view *sampler_view = ctx->views[stage][i];
         if (sampler->unnormalized && mip_filter == PIPE_TEX_MIPFILTER_NEAREST &&
             sampler_view && sampler_view->target == PIPE_TEXTURE_RECT &&
             util_format_is_pure_integer(sampler_view->format))
            mip_filter = PIPE_TEX_MIPFILTER_NONE;
         /* util_blitter's rectangle sampler uses NEAREST with LOD fixed at 0. */
         if (sampler->unnormalized && mip_filter == PIPE_TEX_MIPFILTER_NEAREST &&
             state->min_lod == 0.0f && state->max_lod == 0.0f)
            mip_filter = PIPE_TEX_MIPFILTER_NONE;
         if (sampler->unnormalized &&
             (mip_filter != PIPE_TEX_MIPFILTER_NONE ||
              sampler->wrap_s == IR_WRAP_REPEAT || sampler->wrap_s == IR_WRAP_MIRROR ||
              sampler->wrap_t == IR_WRAP_REPEAT || sampler->wrap_t == IR_WRAP_MIRROR))
            ir_reject("rectangle sampler state");
         sampler->min_linear = state->min_img_filter == PIPE_TEX_FILTER_LINEAR;
         sampler->mag_linear = state->mag_img_filter == PIPE_TEX_FILTER_LINEAR;
         sampler->mip_filter = mip_filter == PIPE_TEX_MIPFILTER_NONE ?
            IR_MIP_NONE : mip_filter == PIPE_TEX_MIPFILTER_NEAREST ?
            IR_MIP_NEAREST : IR_MIP_LINEAR;
         sampler->lod_bias = state->lod_bias;
         sampler->min_lod = state->min_lod;
         sampler->max_lod = state->max_lod;
         if ((shader->resources.implicit_samplers & (1u << i)) &&
             (sampler->mip_filter != IR_MIP_NONE ||
              sampler->min_linear != sampler->mag_linear))
            resources.needs_texture_gradients |= 1u << i;
         memcpy(sampler->border, &state->border_color, sizeof(sampler->border));
      }
      if (shader->resources.textures & (1u << i)) {
         const struct pipe_sampler_view *view = ctx->views[stage][i];
         if (!view && (shader->resources.buffer_textures & (1u << i))) {
            /* Mesa supplies NULL for an incomplete buffer texture. A zero
             * extent makes the shared texel-fetch bounds return raw zeros,
             * and textureSize reports zero, without decoding any storage.
             */
            resources.textures[i].sample_count = 1;
            resources.textures[i].layers = 1;
            resources.textures[i].dimension = 1;
            continue;
         }
         if (view && view->target == PIPE_BUFFER) {
            struct ir_texture *texture = &resources.textures[i];
            texture->format = ir_buffer_texture_format(view->format);
            texture->bytes = util_format_get_blocksize(view->format);
            if (!texture->format || view->texture->target != PIPE_BUFFER ||
                view->is_tex2d_from_buf || view->texture->nr_samples > 1 ||
                view->u.buf.offset > view->texture->width0 ||
                view->u.buf.size > view->texture->width0 - view->u.buf.offset)
               ir_reject("buffer texture view");
            ir_frame_reference(frame, view->texture);
            texture->sample_count = texture->layers = texture->dimension = 1;
            texture->swizzle[0] = view->swizzle_r;
            texture->swizzle[1] = view->swizzle_g;
            texture->swizzle[2] = view->swizzle_b;
            texture->swizzle[3] = view->swizzle_a;
            for (unsigned c = 0; c < 4; c++) {
               if (texture->swizzle[c] > PIPE_SWIZZLE_1)
                  ir_reject("buffer texture swizzle");
               if (texture->swizzle[c] < PIPE_SWIZZLE_0)
                  texture->swizzle[c] = util_format_description(view->format)->swizzle[texture->swizzle[c]];
            }
            texture->levels[0] = (struct ir_texture_level) {
               .address = (uintptr_t)ir_resource(view->texture)->device + view->u.buf.offset,
               .width = MIN2(view->u.buf.size / texture->bytes,
                             ctx->base.screen->caps.max_texel_buffer_elements),
               .height = 1, .depth = 1,
            };
            continue;
         }
         if (!view || (view->target != PIPE_TEXTURE_1D &&
                       view->target != PIPE_TEXTURE_1D_ARRAY &&
                       view->target != PIPE_TEXTURE_2D &&
                       view->target != PIPE_TEXTURE_2D_ARRAY &&
                       view->target != PIPE_TEXTURE_3D &&
                       view->target != PIPE_TEXTURE_CUBE &&
                       view->target != PIPE_TEXTURE_CUBE_ARRAY &&
                       view->target != PIPE_TEXTURE_RECT) || view->is_tex2d_from_buf ||
             ir_texture_view_family(view->texture->target) != ir_texture_view_family(view->target) ||
             (view->target == PIPE_TEXTURE_RECT &&
              (view->u.tex.first_level || view->u.tex.last_level)) ||
             (view->target == PIPE_TEXTURE_3D ?
              (view->u.tex.first_layer ||
               (view->u.tex.last_layer && view->u.tex.last_layer !=
                u_minify(view->texture->depth0, view->u.tex.first_level) - 1)) :
              (view->u.tex.first_layer > view->u.tex.last_layer ||
               view->u.tex.last_layer >= MAX2(view->texture->array_size, 1) ||
               (view->target != PIPE_TEXTURE_2D_ARRAY &&
                view->target != PIPE_TEXTURE_1D_ARRAY &&
                view->target != PIPE_TEXTURE_CUBE &&
                view->target != PIPE_TEXTURE_CUBE_ARRAY &&
                view->u.tex.first_layer != view->u.tex.last_layer))) ||
             view->u.tex.first_level > view->u.tex.last_level ||
             view->u.tex.last_level > view->texture->last_level ||
             view->u.tex.min_lod_clamp != 0.0f)
            ir_reject("texture view state");

         if ((view->target == PIPE_TEXTURE_CUBE || view->target == PIPE_TEXTURE_CUBE_ARRAY) &&
             ((view->u.tex.last_layer - view->u.tex.first_layer + 1) % 6 ||
              (view->target == PIPE_TEXTURE_CUBE &&
               view->u.tex.last_layer - view->u.tex.first_layer != 5) ||
              view->texture->width0 != view->texture->height0))
            ir_reject("cube texture view");
         ir_frame_reference(frame, view->texture);
         struct ir_texture *texture = &resources.textures[i];
         texture->sample_count = MAX2(view->texture->nr_samples, 1);
         if (texture->sample_count != MAX2(view->texture->nr_storage_samples, 1) ||
             (texture->sample_count != 1 && texture->sample_count != 2 && texture->sample_count != 4 && texture->sample_count != 8) ||
             (texture->sample_count > 1 &&
              ((view->target != PIPE_TEXTURE_2D && view->target != PIPE_TEXTURE_2D_ARRAY) ||
               view->u.tex.first_level ||
               view->u.tex.last_level)))
            ir_reject("multisample texture view");
         texture->srgb = util_format_is_srgb(view->format);
         switch (util_format_linear(view->format)) {
         case PIPE_FORMAT_R8G8B8A8_UNORM:
            texture->format = IR_TEXTURE_RGBA8;
            break;
         case PIPE_FORMAT_B8G8R8A8_UNORM:
            texture->format = IR_TEXTURE_BGRA8;
            break;
         case PIPE_FORMAT_R8G8B8X8_UNORM:
            texture->format = IR_TEXTURE_RGBX8;
            break;
         case PIPE_FORMAT_B8G8R8X8_UNORM:
            texture->format = IR_TEXTURE_BGRX8;
            break;
         case PIPE_FORMAT_B5G6R5_UNORM:
            texture->format = IR_TEXTURE_B5G6R5;
            break;
         case PIPE_FORMAT_B4G4R4A4_UNORM:
            texture->format = IR_TEXTURE_B4G4R4A4;
            break;
         case PIPE_FORMAT_B5G5R5A1_UNORM:
            texture->format = IR_TEXTURE_B5G5R5A1;
            break;
         case PIPE_FORMAT_S8_UINT:
         case PIPE_FORMAT_S8X24_UINT:
            texture->format = IR_TEXTURE_STENCIL;
            break;
         case PIPE_FORMAT_X24S8_UINT:
            texture->format = IR_TEXTURE_STENCIL | 3u;
            break;
         case PIPE_FORMAT_X32_S8X24_UINT:
            texture->format = IR_TEXTURE_STENCIL | 4u;
            break;
         case PIPE_FORMAT_Z16_UNORM:
            texture->format = IR_TEXTURE_Z16;
            break;
         case PIPE_FORMAT_Z24X8_UNORM:
         case PIPE_FORMAT_Z24_UNORM_S8_UINT:
            texture->format = IR_TEXTURE_Z24;
            break;
         case PIPE_FORMAT_Z32_FLOAT:
         case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
            texture->format = IR_TEXTURE_Z32F;
            break;
         default:
            texture->format = ir_buffer_texture_format(view->format);
            if (!texture->format)
               texture->format = ir_added_color_format(view->format);
            /* Mesa's BPTC float fallback has RGB half channels in eight-byte
             * RGBX storage; alpha is supplied by the view swizzle.
             */
            if (view->format == PIPE_FORMAT_R16G16B16X16_FLOAT)
               texture->format = ir_buffer_texture_format(PIPE_FORMAT_R16G16B16_FLOAT);
            if (!texture->format)
               ir_reject("texture view format");
            break;
         }
         texture->bytes = util_format_get_blocksize(view->format);
         if (util_format_get_blocksize(view->texture->format) != texture->bytes)
            ir_reject("texture storage format");
         texture->swizzle[0] = view->swizzle_r;
         texture->swizzle[1] = view->swizzle_g;
         texture->swizzle[2] = view->swizzle_b;
         texture->swizzle[3] = view->swizzle_a;
         for (unsigned c = 0; c < 4; c++) {
            if (texture->swizzle[c] > PIPE_SWIZZLE_1)
               ir_reject("texture swizzle");
         }
         struct ir_resource *res = ir_resource(view->texture);
         texture->last_level = view->u.tex.last_level - view->u.tex.first_level;
         texture->layers = view->u.tex.last_layer - view->u.tex.first_layer + 1;
         texture->cube = view->target == PIPE_TEXTURE_CUBE ||
                         view->target == PIPE_TEXTURE_CUBE_ARRAY;
         texture->dimension = (view->target == PIPE_TEXTURE_1D ||
                               view->target == PIPE_TEXTURE_1D_ARRAY) ? 1 :
                              view->target == PIPE_TEXTURE_3D ? 3 : 2;
         if (texture->last_level >= IR_MAX_TEXTURE_LEVELS)
            ir_reject("texture mip level count");
         for (unsigned l = 0; l <= texture->last_level; l++) {
            unsigned level = view->u.tex.first_level + l;
            texture->levels[l] = (struct ir_texture_level) {
               .address = (uintptr_t)res->device + res->offset[level] +
                          (size_t)view->u.tex.first_layer * res->layer[level],
               .width = u_minify(view->texture->width0, level),
               .height = u_minify(view->texture->height0, level),
               .stride = res->stride[level],
               .layer_stride = res->layer[level],
               .depth = view->target == PIPE_TEXTURE_3D ?
                        u_minify(view->texture->depth0, level) : 1,
            };
         }
      }
   }
   if (stage == IR_STAGE_COMPUTE || stage == IR_STAGE_FRAGMENT || stage == IR_STAGE_VERTEX) {
      for (unsigned i = 0; i < IR_MAX_SHADER_BUFFERS; i++) {
         const struct pipe_shader_buffer *buf = &ctx->buffers[stage][i];
         if (!buf->buffer || !(shader->resources.buffers & (1u << i)))
            continue;
         struct ir_resource *res = ir_resource(buf->buffer);
         if (buf->buffer->target != PIPE_BUFFER || buf->buffer_offset > res->size ||
             buf->buffer_size > res->size - buf->buffer_offset)
            ir_reject("shader buffer bounds");
         unsigned bytes = buf->buffer_size;
         if (ctx->robust)
            bytes = buf->buffer_offset <= buf->buffer->width0 ?
               MIN2(bytes, buf->buffer->width0 - buf->buffer_offset) : 0;
         resources.buffers[i] = (struct ir_shader_buffer){
            .address = bytes ? (uintptr_t)res->device + buf->buffer_offset : 0, .size = bytes,
         };
         ir_frame_reference(frame, buf->buffer);
      }
   }
   if (stage == IR_STAGE_COMPUTE || stage == IR_STAGE_FRAGMENT) {
      for (unsigned i = 0; i < IR_MAX_IMAGES; i++) {
         if (shader->resources.images & (1u << i))
            ir_record_image(frame, &ctx->images[stage][i], ctx->base.screen->caps.max_texel_buffer_elements,
                            &resources.images[i]);
      }
   }
   if (resources.needs_texture_gradients & shader->resources.divergent_implicit_samplers)
      ir_reject("implicit texture derivatives in control flow");
   *needs_quads |= resources.needs_texture_gradients;
   /* Upload each generic program once per frame and the table only when it
    * changes; the device pointer is patched in by relocation at submit. */
   unsigned code = 0;
   if (shader->generic) {
      if (frame->last_generic[stage] != shader->generic) {
         frame->last_generic[stage] = shader->generic;
         frame->last_generic_code[stage] = ir_frame_alloc(frame, shader->generic,
            sizeof(*shader->generic) + shader->generic->instructions * sizeof(shader->generic->code[0]));
      }
      code = frame->last_generic_code[stage];
      resources.generic_shader = code;
   }
   unsigned last = frame->last_resources[stage];
   unsigned offset = ir_frame_alloc_shared(frame, &frame->last_resources[stage], &resources,
                                           sizeof(resources));
   if (shader->generic && offset != last)
      ir_frame_relocate(frame, offset + offsetof(struct ir_shader_resources, generic_shader), code);
   return offset;
}

static unsigned
ir_record_vertex_state(struct ir_context *ctx, struct ir_frame *frame,
                       const struct pipe_draw_info *info,
                       const struct pipe_draw_start_count_bias *range)
{
   struct ir_vertex_state state = {
      .start = range->start,
      .count = range->count,
      .index_size = info->index_size,
      .base_vertex = range->index_bias,
      .base_instance = info->start_instance,
      .view_index = ctx->view_index,
      .restart = info->primitive_restart && info->index_size,
      .restart_index = info->restart_index,
      .mode = info->mode,
      .num_elements = ctx->elements->count,
   };
   if (range->count > UINT32_MAX - range->start ||
       (info->index_size && info->index_size != 1 &&
        info->index_size != 2 && info->index_size != 4) ||
       state.num_elements > IR_VERTEX_MAX_ELEMENTS)
      ir_reject("vertex fetch range");

   unsigned user_offset = 0;
   if (info->index_size) {
      if (info->has_user_indices) {
         size_t bytes = (size_t)range->count * info->index_size;
         const uint8_t *src = (const uint8_t *)info->index.user +
                             (size_t)range->start * info->index_size;
         user_offset = ir_frame_alloc(frame, src, bytes);
         state.index_bytes = bytes;
         state.start = 0;
      } else {
         struct ir_resource *res = ir_resource(info->index.resource);
         ir_frame_reference(frame, info->index.resource);
         state.indices = (uintptr_t)res->device;
         state.index_bytes = ctx->robust ? res->base.width0 : res->size;
      }
   }
   for (unsigned a = 0; a < state.num_elements; a++) {
      const struct pipe_vertex_element *src = &ctx->elements->element[a];
      struct ir_vertex_element *dst = &state.elements[a];
      if (ctx->vs->input_slot[a] >= IR_VERTEX_INPUT_SLOTS ||
          !ir_vertex_format_supported(src->src_format))
         ir_reject("vertex input format or binding");
      dst->slot = ctx->vs->input_slot[a];
      /* An enabled but unbound array has undefined values, not a host fault. */
      if (src->vertex_buffer_index >= ctx->num_vb)
         continue;
      const struct pipe_vertex_buffer *vb = &ctx->vb[src->vertex_buffer_index];
      if (vb->is_user_buffer)
         ir_reject("unstaged user vertex buffer");
      if (!vb->buffer.resource)
         continue;
      ir_frame_reference(frame, vb->buffer.resource);
      const struct ir_resource *res = ir_resource(vb->buffer.resource);
      size_t offset = (size_t)vb->buffer_offset + src->src_offset;
      size_t size = ctx->robust ? res->base.width0 : res->size;
      if (offset > size && !ctx->robust)
         ir_reject("vertex input offset");
      dst->address = offset <= size ? (uintptr_t)res->device + offset : 0;
      dst->size = offset <= size ? size - offset : 0;
      dst->stride = src->src_stride;
      dst->divisor = src->instance_divisor;
      dst->slot = ctx->vs->input_slot[a];
      dst->bytes = util_format_get_blocksize(src->src_format);
      dst->pure_integer = util_format_is_pure_integer(src->src_format);
      const struct util_format_description *desc =
         util_format_description(src->src_format);
      for (unsigned c = 0; c < 4; c++) {
         const struct util_format_channel_description *ch = &desc->channel[c];
         dst->channel[c] = (struct ir_vertex_channel) {
            .type = ch->type == UTIL_FORMAT_TYPE_FLOAT ? IR_VERTEX_FLOAT :
                    ch->type == UTIL_FORMAT_TYPE_SIGNED ? IR_VERTEX_SINT :
                    ch->type == UTIL_FORMAT_TYPE_UNSIGNED ? IR_VERTEX_UINT :
                    IR_VERTEX_VOID,
            .size = ch->size,
            .shift = ch->shift,
            .normalized = ch->normalized,
            .pure_integer = ch->pure_integer,
         };
         dst->swizzle[c] = desc->swizzle[c] == PIPE_SWIZZLE_NONE ? PIPE_SWIZZLE_0 :
                           desc->swizzle[c];
      }
   }
   unsigned offset = ir_frame_alloc(frame, &state, sizeof(state));
   if (user_offset)
      ir_frame_relocate(frame, offset + offsetof(struct ir_vertex_state, indices), user_offset);
   return offset;
}

static void
ir_record_draw(struct ir_context *ctx, struct ir_program *program,
               const struct pipe_draw_info *info,
               const struct pipe_draw_start_count_bias *range,
               unsigned num_triangles,
               const struct pipe_draw_indirect_info *indirect)
{
   if (ir_context_device_lost(ctx))
      return;
   struct ir_frame *frame = ir_recording_frame(ctx);
   int64_t record_start = frame->profile.enabled ? os_time_get_nano() : 0;
   ir_finish_clears(frame);
   struct ir_command *cmd =
      util_dynarray_grow(&frame->commands, struct ir_command, 1);
   if (!cmd)
      ir_reject("draw record allocation");
   *cmd = (struct ir_command){.draw = true};
   struct ir_draw *d = &cmd->d;
   d->program = program;
   program->refs++;
   d->instances = info->instance_count;
   d->restart = !indirect && info->primitive_restart && info->index_size;
   d->input_vertices = range->count;
   d->tess_input = ctx->patch_vertices;
   memcpy(d->tess_outer, ctx->tess_outer, sizeof(d->tess_outer));
   memcpy(d->tess_inner, ctx->tess_inner, sizeof(d->tess_inner));
   d->input_primitives = num_triangles;
   d->read_start = util_dynarray_num_elements(&frame->resources, struct pipe_resource *);
   /* GS and indirect assembly use Poly on the device with the actual segment
    * count. Only direct, non-tessellated raster draws need dense index uploads.
    */
   /* Point, line and triangle lists index implicitly as t * n + j; other
    * topologies upload Mesa's generated indices. */
   bool implicit = info->mode == MESA_PRIM_POINTS || info->mode == MESA_PRIM_LINES ||
                   info->mode == MESA_PRIM_TRIANGLES;
   if (!ctx->gs && !ctx->tes && !indirect && !implicit) {
      d->indices = ir_frame_alloc(frame, NULL, (size_t)num_triangles * 3 * sizeof(uint32_t));
      uint32_t *indices = (uint32_t *)((uint8_t *)frame->upload.data + d->indices);
      unsigned char *masks = NULL;
      if ((info->mode == MESA_PRIM_QUADS || info->mode == MESA_PRIM_QUAD_STRIP || info->mode == MESA_PRIM_POLYGON) &&
          (ctx->rasterizer.fill_front != PIPE_POLYGON_MODE_FILL || ctx->rasterizer.fill_back != PIPE_POLYGON_MODE_FILL)) {
         masks = malloc(num_triangles);
         if (!masks)
            ir_reject("polygon edge mask allocation");
      }
      ir_build_triangles(info->mode, range->count, num_triangles,
                         ctx->rasterizer.flatshade_first, indices, masks);
      if (masks) {
         d->edge_masks = ir_frame_alloc(frame, masks, num_triangles);
         free(masks);
      }
   }
   d->vertex_state = ir_record_vertex_state(ctx, frame, info, range);
   if (indirect) {
      struct ir_resource *res = ir_resource(indirect->buffer);
      struct ir_indirect args = {
         .address = (uintptr_t)res->device, .bytes = res->size,
         .offset = indirect->offset, .stride = indirect->stride,
         .draw_count = indirect->draw_count,
      };
      ir_frame_reference(frame, indirect->buffer);
      if (indirect->indirect_draw_count) {
         res = ir_resource(indirect->indirect_draw_count);
         if (indirect->indirect_draw_count_offset > res->size ||
             res->size - indirect->indirect_draw_count_offset < 4)
            ir_reject("indirect count range");
         args.count_address = (uintptr_t)res->device + indirect->indirect_draw_count_offset;
         ir_frame_reference(frame, indirect->indirect_draw_count);
      }
      d->indirect = ir_frame_alloc(frame, &args, sizeof(args));
   }
   unsigned needs_quads = 0;
   for (unsigned s = 0; s < IR_NUM_STAGES; s++) {
      struct ir_shader *shader = s == IR_STAGE_VERTEX      ? ctx->vs
                                 : s == IR_STAGE_FRAGMENT  ? ctx->fs
                                 : s == IR_STAGE_GEOMETRY  ? ctx->gs
                                 : s == IR_STAGE_TESS_CTRL ? ctx->tcs
                                 : s == IR_STAGE_TESS_EVAL ? ctx->tes
                                                           : NULL;
      if (!shader)
         continue;
      d->ubos[s] = ir_record_uniforms(ctx, frame, s);
      d->resources[s] = ir_record_shader_resources(ctx, frame, s,
         shader, &needs_quads);
   }
   d->read_end = util_dynarray_num_elements(&frame->resources, struct pipe_resource *);
   for (unsigned rt = 0; rt < ctx->fb.nr_cbufs; rt++)
      d->color_resources[rt] = ctx->fb.cbufs[rt].texture;
   d->depth_resource = ctx->fb.zsbuf.texture;
   ir_fill_raster_state(ctx, &d->state, &d->depth);
   /* Indexed scissors include enable/disable normalization from Mesa. Keep
    * their transforms in the upload arena, not duplicated into each primitive
    * or frameplane. Ordinary draws need only viewport zero.
    */
   struct ir_viewport_state viewports[IR_MAX_VIEWPORTS] = {0};
   unsigned num_viewports = d->state.viewport_slot ? IR_MAX_VIEWPORTS : 1;
   for (unsigned i = 0; i < num_viewports; i++) {
      memcpy(viewports[i].scale, ctx->viewport[i].scale, sizeof(viewports[i].scale));
      memcpy(viewports[i].translate, ctx->viewport[i].translate, sizeof(viewports[i].translate));
      viewports[i].minx = ctx->scissor[i].minx;
      viewports[i].miny = ctx->scissor[i].miny;
      viewports[i].maxx = ctx->scissor[i].maxx;
      viewports[i].maxy = ctx->scissor[i].maxy;
   }
   d->viewports = ir_frame_alloc(frame, viewports, num_viewports * sizeof(*viewports));
   if (ctx->queries_enabled && (ctx->active_occlusion || ctx->active_primitive_queries)) {
      uintptr_t counter = (uintptr_t)ir_resource(ctx->occlusion)->device;
      if (ctx->active_occlusion)
         d->state.occlusion = counter;
      if (ctx->active_primitive_queries)
         d->state.generated_primitives = counter + IR_QUERY_GENERATED * sizeof(uint64_t);
      ir_frame_reference(frame, ctx->occlusion);
   }
   d->stream_output = ir_record_stream_output(ctx, frame, info);
   d->state.rasterizer_discard = ctx->rasterizer.rasterizer_discard;
   d->state.needs_quads |= needs_quads;
   d->state.vertex_count = range->count;
   d->state.triangle_count = num_triangles;
   if (ctx->tes) {
      unsigned width =
          ctx->tes->nir->info.tess.point_mode ? 1
          : ctx->tes->nir->info.tess._primitive_mode == TESS_PRIMITIVE_ISOLINES
              ? 2
              : 3;
      d->state.vertex_count = num_triangles * 8192;
      d->state.triangle_count = num_triangles * (24576 / width);
   }
   d->state.primitive_kind = info->mode == MESA_PRIM_POINTS ? IR_PRIMITIVE_POINT :
      (info->mode < MESA_PRIM_TRIANGLES || info->mode == MESA_PRIM_LINES_ADJACENCY ||
       info->mode == MESA_PRIM_LINE_STRIP_ADJACENCY) ? IR_PRIMITIVE_LINE : IR_PRIMITIVE_TRIANGLE;
   if (ctx->tes)
      d->state.primitive_kind =
          ctx->tes->nir->info.tess.point_mode ? IR_PRIMITIVE_POINT
          : ctx->tes->nir->info.tess._primitive_mode == TESS_PRIMITIVE_ISOLINES
              ? IR_PRIMITIVE_LINE
              : IR_PRIMITIVE_TRIANGLE;
   if (ctx->gs) {
      /* Capacity stays nonzero even when the shader emits no vertices.
       * Keep its declared NIR limit at zero and still run each invocation.
       */
      unsigned vertices = MAX2(ctx->gs->nir->info.gs.vertices_out, 1);
      unsigned invocations = ctx->gs->nir->info.gs.invocations;
      if (vertices > IR_GS_MAX_VERTICES || !invocations ||
          invocations > IR_GS_MAX_INVOCATIONS || num_triangles > UINT_MAX / (vertices * invocations))
         ir_reject("unsupported geometry input draw");
      unsigned input_primitives = num_triangles;
      if (ctx->tes) {
         unsigned width = ctx->tes->nir->info.tess.point_mode ? 1
                          : ctx->tes->nir->info.tess._primitive_mode ==
                                  TESS_PRIMITIVE_ISOLINES
                              ? 2
                              : 3;
         if (input_primitives > UINT_MAX / (24576 / width))
            ir_reject("tessellation geometry primitive capacity overflow");
         input_primitives *= 24576 / width;
      }
      if (input_primitives > UINT_MAX / (vertices * invocations))
         ir_reject("tessellation geometry output capacity overflow");
      d->state.vertex_count = input_primitives * vertices * invocations;
      d->state.triangle_count = d->state.vertex_count;
      d->state.primitive_kind = ctx->gs->nir->info.gs.output_primitive == MESA_PRIM_POINTS ?
         IR_PRIMITIVE_POINT : ctx->gs->nir->info.gs.output_primitive == MESA_PRIM_LINE_STRIP ?
         IR_PRIMITIVE_LINE : IR_PRIMITIVE_TRIANGLE;
   }
   d->state.line_stipple_factor = ctx->rasterizer.line_stipple_enable &&
      ctx->rasterizer.line_stipple_pattern != 0xffff ?
      ctx->rasterizer.line_stipple_factor + 1 : 0;
   d->state.line_stipple_pattern = ctx->rasterizer.line_stipple_pattern;
   d->state.line_stipple_reset = !program->gs &&
      (info->mode == MESA_PRIM_LINES || info->mode == MESA_PRIM_LINES_ADJACENCY);
   d->state.line_rectangular = ctx->rasterizer.line_rectangular;
   d->state.line_smooth = ctx->rasterizer.line_smooth &&
      !(d->state.sample_count > 1 && ctx->rasterizer.multisample);
   d->state.point_smooth = ctx->rasterizer.point_smooth &&
      !(d->state.sample_count > 1 && ctx->rasterizer.multisample);
   d->state.point_line_tri_clip = ctx->rasterizer.point_line_tri_clip;
   d->state.primitive_size = d->state.primitive_kind == IR_PRIMITIVE_LINE ?
      ctx->rasterizer.line_width :
      ctx->rasterizer.point_size_per_vertex ? 1.0f : ctx->rasterizer.point_size;
   if (d->state.primitive_kind == IR_PRIMITIVE_POINT && isfinite(d->state.primitive_size))
      d->state.primitive_size = CLAMP(d->state.primitive_size, 1.0f, 8.0f);
   if (d->state.primitive_kind != IR_PRIMITIVE_TRIANGLE &&
       (!isfinite(d->state.primitive_size) || d->state.primitive_size < 1.0f ||
        d->state.primitive_size > 8.0f))
      ir_reject("primitive size outside supported range");
   if (d->state.primitive_kind == IR_PRIMITIVE_LINE &&
       ((ctx->rasterizer.line_rectangular && !ctx->rasterizer.multisample && !ctx->rasterizer.line_smooth) ||
        ctx->rasterizer.line_last_pixel))
      ir_reject("non-aliased line state");

   for (unsigned i = 0; i < ctx->fb.nr_cbufs; i++)
      ir_frame_reference(frame, ctx->fb.cbufs[i].texture);
   ir_frame_reference(frame, ctx->fb.zsbuf.texture);

   if (frame->profile.enabled) {
      frame->profile.draws++;
      frame->profile.record_ns += os_time_get_nano() - record_start;
   }
}

/* Match Gallium draw's multiview loop: replay each view, not each instance.
 * Surface ranges already include the application's base-view layer.
 */
static void
ir_record_multiview_draw(struct ir_context *ctx, struct ir_program *program,
                        const struct pipe_draw_info *info,
                        const struct pipe_draw_start_count_bias *range,
                        unsigned triangles, const struct pipe_draw_indirect_info *indirect)
{
   if (!ctx->fb.viewmask) {
      ir_record_draw(ctx, program, info, range, triangles, indirect);
      return;
   }
   struct pipe_framebuffer_state saved = ctx->fb;
   unsigned saved_view = ctx->view_index;
   unsigned mask = saved.viewmask;
   while (mask) {
      unsigned view = u_bit_scan(&mask);
      ctx->fb = saved;
      ctx->fb.viewmask = 0;
      ctx->fb.layers = 0;
      for (unsigned rt = 0; rt < ctx->fb.nr_cbufs; rt++) {
         struct pipe_surface *surface = &ctx->fb.cbufs[rt];
         if (surface->texture) {
            surface->first_layer += view;
            surface->last_layer = surface->first_layer;
         }
      }
      if (ctx->fb.zsbuf.texture) {
         ctx->fb.zsbuf.first_layer += view;
         ctx->fb.zsbuf.last_layer = ctx->fb.zsbuf.first_layer;
      }
      ctx->view_index = view;
      ir_record_draw(ctx, program, info, range, triangles, indirect);
   }
   ctx->fb = saved;
   ctx->view_index = saved_view;
}

static void
ir_draw_vbo(struct pipe_context *pipe, const struct pipe_draw_info *info,
            unsigned drawid_offset,
            const struct pipe_draw_indirect_info *indirect,
            const struct pipe_draw_start_count_bias *draws,
            unsigned num_draws)
{
   struct ir_context *ctx = ir_context(pipe);
   if (ir_context_device_lost(ctx) || !ir_check_render_condition(pipe))
      return;

   struct ir_program *program;

   struct pipe_draw_start_count_bias stream_draw;
   if (indirect && indirect->count_from_stream_output) {
      struct ir_so_target *target = (struct ir_so_target *)indirect->count_from_stream_output;
      if (num_draws != 1 || info->index_size)
         ir_reject("stream output draw count");
      stream_draw = draws[0];
      /* A newly bound target can end capture without recording any draw. */
      stream_draw.count = target->stride ?
         ir_so_target_offset(&target->base) / target->stride : 0;
      draws = &stream_draw;
      indirect = NULL;
   }
   if (indirect && (!indirect->buffer || info->has_user_indices))
      ir_reject("indirect stream output or user indices");
   if (!ctx->elements)
      ir_reject("missing vertex elements");
   if (ctx->dsa.depth_bounds_test)
      ir_reject("depth bounds test");

   if ((!ctx->fb.width || !ctx->fb.height) && !ctx->rasterizer.rasterizer_discard)
      return;

   struct ir_screen *screen = ir_screen(pipe->screen);
   simple_mtx_lock(screen->submit_mutex);
   program = ir_get_program(ctx);
   const unsigned buffer_stages[] = {IR_STAGE_VERTEX, IR_STAGE_FRAGMENT};
   for (unsigned s = 0; s < ARRAY_SIZE(buffer_stages); s++) {
      for (unsigned i = 0; i < IR_MAX_SHADER_BUFFERS; i++) {
         struct pipe_resource *buffer = ctx->buffers[buffer_stages[s]][i].buffer;
         if (buffer)
            ir_submit_users_except(screen, buffer, NULL, ctx);
      }
   }
   for (unsigned i = 0; i < IR_MAX_IMAGES; i++) {
      if (ctx->images[IR_STAGE_FRAGMENT][i].resource)
         ir_submit_users_except(screen, ctx->images[IR_STAGE_FRAGMENT][i].resource, NULL, ctx);
   }

   if (indirect) {
      if (ctx->tes) {
         if (info->mode != MESA_PRIM_PATCHES || !ctx->patch_vertices || ctx->patch_vertices > 32)
            ir_reject("indirect tessellation requires patches of 1..32 vertices");
         enum mesa_prim input = ctx->tes->nir->info.tess.point_mode ? MESA_PRIM_POINTS :
            ctx->tes->nir->info.tess._primitive_mode == TESS_PRIMITIVE_ISOLINES ? MESA_PRIM_LINES : MESA_PRIM_TRIANGLES;
         if (ctx->gs && input != ctx->gs->nir->info.gs.input_primitive)
            ir_reject("indirect tessellation geometry topology mismatch");
      }
      if ((!ctx->gs && !ir_prim_is_supported(info->mode)) ||
          (ctx->gs && !ctx->tes &&
           (info->mode > MESA_PRIM_TRIANGLE_STRIP_ADJACENCY ||
            (info->mode >= MESA_PRIM_QUADS &&
             info->mode <= MESA_PRIM_POLYGON))))
         ir_reject("indirect primitive topology");
      if (ctx->gs && !ctx->tes) {
         enum mesa_prim input = u_decomposed_prim(info->mode);
         if (input != ctx->gs->nir->info.gs.input_primitive)
            ir_reject("geometry indirect input topology mismatch");
      }
      ir_submit(ctx, NULL);
      struct pipe_draw_info direct = *info;
      direct.instance_count = 1;
      struct pipe_draw_start_count_bias range = {
          .count =
              IR_INDIRECT_BATCH * (ctx->tes  ? ctx->patch_vertices
                                   : ctx->gs ? ctx->gs->nir->info.gs.vertices_in
                                             : 3)};
      ir_record_multiview_draw(ctx, program, &direct, &range, IR_INDIRECT_BATCH, indirect);
      ir_submit(ctx, NULL);
      simple_mtx_unlock(screen->submit_mutex);
      return;
   }
   for (unsigned i = 0; i < num_draws; i++) {
      unsigned num_triangles;

      if (!draws[i].count || !info->instance_count)
         continue;
      if (ctx->tes) {
         if (info->mode != MESA_PRIM_PATCHES || !ctx->patch_vertices ||
             ctx->patch_vertices > 32 || indirect)
            ir_reject("tessellation requires direct patches of 1..32 vertices "
                      "without indirect");
         num_triangles = draws[i].count / ctx->patch_vertices;
         if (num_triangles > UINT_MAX / 24576)
            ir_reject("tessellation draw index capacity overflow");
         if (ctx->gs) {
            enum mesa_prim input = ctx->tes->nir->info.tess.point_mode
                                       ? MESA_PRIM_POINTS
                                   : ctx->tes->nir->info.tess._primitive_mode ==
                                           TESS_PRIMITIVE_ISOLINES
                                       ? MESA_PRIM_LINES
                                       : MESA_PRIM_TRIANGLES;
            if (input != ctx->gs->nir->info.gs.input_primitive)
               ir_reject("tessellation geometry input topology mismatch");
         }
      } else if (ctx->gs && !ctx->tes) {
         enum mesa_prim input = u_decomposed_prim(info->mode);
         if (input != ctx->gs->nir->info.gs.input_primitive ||
             (input != MESA_PRIM_POINTS && input != MESA_PRIM_LINES &&
              input != MESA_PRIM_TRIANGLES && input != MESA_PRIM_LINES_ADJACENCY &&
              input != MESA_PRIM_TRIANGLES_ADJACENCY))
            ir_reject("geometry input topology mismatch");
         num_triangles = ir_triangle_count(info->mode, draws[i].count);
      } else {
         if (!ir_prim_is_supported(info->mode))
            ir_reject("unsupported primitive topology");
         num_triangles = ir_triangle_count(info->mode, draws[i].count);
      }
      if (!num_triangles)
         continue;

      ir_record_multiview_draw(ctx, program, info, &draws[i], num_triangles, NULL);
   }
   simple_mtx_unlock(screen->submit_mutex);
}

/*
 * Context
 */

static void
ir_context_destroy(struct pipe_context *pipe)
{
   struct ir_context *ctx = ir_context(pipe);

   struct ir_screen *screen = ir_screen(pipe->screen);
   simple_mtx_lock(screen->submit_mutex);
   ir_submit(ctx, NULL);
   if (!ir_hip_synchronize(screen->hip) && !ir_context_device_lost(ctx))
      ir_reject("context completion");
   ir_check_completed(screen);
   struct ir_context **link = ir_context_list(screen);
   while (*link != ctx)
      link = &(*link)->next;
   *link = ctx->next;
   simple_mtx_unlock(screen->submit_mutex);

   pipe_resource_reference(&ctx->occlusion, NULL);
   for (unsigned i = 0; i < PIPE_MAX_SO_BUFFERS; i++)
      pipe_so_target_reference(&ctx->so_targets[i], NULL);
   util_blitter_destroy(ctx->blitter);
   util_unreference_framebuffer_state(&ctx->fb);
   util_set_vertex_buffers_count(ctx->vb, &ctx->num_vb, NULL, 0);
   for (unsigned s = 0; s < IR_NUM_STAGES; s++) {
      for (unsigned i = 0; i < IR_MAX_CONST_BUFFERS; i++)
         pipe_resource_reference(&ctx->cb[s][i].buffer, NULL);
      for (unsigned i = 0; i < IR_MAX_SAMPLERS; i++)
         pipe_sampler_view_reference(&ctx->views[s][i], NULL);
   }

   while (ctx->programs) {
      struct ir_program *program = ctx->programs;

      ctx->programs = program->next;
      ir_program_release(program);
   }

   if (pipe->stream_uploader)
      u_upload_destroy(pipe->stream_uploader);

   for (unsigned i = 0; i < ARRAY_SIZE(ctx->frames); i++) {
      ir_frame_recycle(pipe->screen, &ctx->frames[i]);
      util_dynarray_fini(&ctx->frames[i].commands);
      util_dynarray_fini(&ctx->frames[i].clears);
      util_dynarray_fini(&ctx->frames[i].resources);
      util_dynarray_fini(&ctx->frames[i].upload);
      util_dynarray_fini(&ctx->frames[i].relocations);
      ir_frame_graph_discard(&ctx->frames[i]);
      ir_hip_free(ir_device(pipe), ctx->frames[i].device);
      ir_hip_free(ir_device(pipe), ctx->frames[i].scratch);
      ir_hip_module_destroy_complete(ctx->frames[i].module);
      ir_hip_free_pinned(ir_device(pipe), ctx->frames[i].host);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->staging); i++)
      ir_staging_destroy(ir_device(pipe), &ctx->staging[i]);
   while (ctx->extra_staging) {
      struct ir_staging *slot = ctx->extra_staging;
      ctx->extra_staging = slot->next;
      ir_staging_destroy(ir_device(pipe), slot);
      FREE(slot);
   }
   for (unsigned s = 0; s < IR_NUM_STAGES; s++) {
      for (unsigned i = 0; i < IR_MAX_SHADER_BUFFERS; i++)
         pipe_resource_reference(&ctx->buffers[s][i].buffer, NULL);
      for (unsigned i = 0; i < IR_MAX_IMAGES; i++)
         pipe_resource_reference(&ctx->images[s][i].resource, NULL);
   }
   FREE(ctx);
}

static enum pipe_reset_status
ir_get_device_reset_status(struct pipe_context *pipe)
{
   /* The HIP device/queue is screen-shared; a device fault cannot reliably be
    * attributed to an individual context, so report UNKNOWN, never GUILTY.
    */
   return ir_hip_poll_reset(ir_device(pipe)) ? PIPE_UNKNOWN_CONTEXT_RESET : PIPE_NO_RESET;
}

static struct pipe_context *
ir_context_create(struct pipe_screen *pscreen, void *priv, unsigned flags)
{
   if (ir_hip_poll_reset(ir_screen(pscreen)->hip))
      return NULL;
   struct ir_context *ctx = CALLOC_STRUCT(ir_context);
   struct pipe_context *pipe;

   if (!ctx)
      return NULL;

   ctx->robust = (flags & PIPE_CONTEXT_ROBUST_BUFFER_ACCESS) != 0;
   ctx->sample_mask = ~0u;
   ctx->queries_enabled = true;
   ctx->profile_enabled = debug_get_bool_option("INSTINCT_PROFILE", false);
   ctx->graph_enabled = debug_get_bool_option("INSTINCT_GRAPH", false);
   pipe = &ctx->base;
   pipe->screen = pscreen;
   pipe->priv = priv;
   pipe->destroy = ir_context_destroy;
   pipe->get_device_reset_status = ir_get_device_reset_status;

   pipe->flush = ir_flush;
   pipe->memory_barrier = ir_memory_barrier;
   pipe->texture_barrier = ir_memory_barrier;
   pipe->draw_vbo = ir_draw_vbo;

   pipe->clear = ir_clear;
   pipe->clear_render_target = ir_clear_render_target;
   pipe->clear_depth_stencil = ir_clear_depth_stencil;

   pipe->buffer_map = ir_transfer_map;
   pipe->texture_map = u_transfer_helper_transfer_map;
   pipe->buffer_unmap = ir_transfer_unmap;
   pipe->texture_unmap = u_transfer_helper_transfer_unmap;
   pipe->buffer_subdata = u_default_buffer_subdata;
   pipe->texture_subdata = u_default_texture_subdata;
   pipe->transfer_flush_region = u_transfer_helper_transfer_flush_region;
   pipe->resource_release = u_default_resource_release;
   pipe->flush_resource = ir_flush_resource;
   pipe->resource_copy_region = ir_resource_copy_region;
   pipe->blit = ir_blit;
   pipe->set_active_query_state = ir_set_active_query_state;
   pipe->create_stream_output_target = ir_create_so_target;
   pipe->stream_output_target_destroy = ir_so_target_destroy;
   pipe->set_stream_output_targets = ir_set_so_targets;
   pipe->stream_output_target_offset = ir_so_target_offset;
   pipe->create_query = ir_create_query;
   pipe->destroy_query = ir_destroy_query;
   pipe->begin_query = ir_begin_query;
   pipe->end_query = ir_end_query;
   pipe->get_query_result = ir_get_query_result;
   pipe->get_query_result_resource = ir_get_query_result_resource;
   pipe->render_condition = ir_render_condition;

   pipe->set_framebuffer_state = ir_set_framebuffer_state;
   pipe->set_viewport_states = ir_set_viewport_states;
   pipe->set_scissor_states = ir_set_scissor_states;
   pipe->set_constant_buffer = ir_set_constant_buffer;
   pipe->set_vertex_buffers = ir_set_vertex_buffers;
   pipe->set_blend_color = ir_set_blend_color;
   pipe->set_stencil_ref = ir_set_stencil_ref;
   pipe->set_sample_mask = ir_set_sample_mask;
   pipe->set_min_samples = ir_set_min_samples;
   pipe->get_sample_position = ir_get_sample_position;
   pipe->set_clip_state = ir_set_clip_state;
   pipe->set_polygon_stipple = ir_set_polygon_stipple;

   pipe->create_blend_state = ir_create_blend_state;
   pipe->bind_blend_state = ir_bind_blend_state;
   pipe->delete_blend_state = ir_delete_state;
   pipe->create_rasterizer_state = ir_create_rasterizer_state;
   pipe->bind_rasterizer_state = ir_bind_rasterizer_state;
   pipe->delete_rasterizer_state = ir_delete_state;
   pipe->create_depth_stencil_alpha_state = ir_create_dsa_state;
   pipe->bind_depth_stencil_alpha_state = ir_bind_dsa_state;
   pipe->delete_depth_stencil_alpha_state = ir_delete_state;
   pipe->create_vertex_elements_state = ir_create_vertex_elements_state;
   pipe->bind_vertex_elements_state = ir_bind_vertex_elements_state;
   pipe->delete_vertex_elements_state = ir_delete_state;

   pipe->create_sampler_state = ir_create_sampler_state;
   pipe->bind_sampler_states = ir_bind_sampler_states;
   pipe->delete_sampler_state = ir_delete_state;
   pipe->create_sampler_view = ir_create_sampler_view;
   pipe->set_sampler_views = ir_set_sampler_views;
   pipe->sampler_view_destroy = ir_sampler_view_destroy;
   pipe->sampler_view_release = u_default_sampler_view_release;

   pipe->create_compute_state = ir_create_compute_state;
   pipe->bind_compute_state = ir_bind_compute_state;
   pipe->delete_compute_state = ir_delete_shader_state;
   pipe->launch_grid = ir_launch_grid;
   pipe->set_shader_buffers = ir_set_shader_buffers;
   pipe->set_shader_images = ir_set_shader_images;
   pipe->get_compute_state_info = ir_get_compute_state_info;

   pipe->create_vs_state = ir_create_shader_state;
   pipe->bind_vs_state = ir_bind_vs_state;
   pipe->delete_vs_state = ir_delete_shader_state;
   pipe->create_tcs_state = ir_create_shader_state;
   pipe->bind_tcs_state = ir_bind_tcs_state;
   pipe->delete_tcs_state = ir_delete_shader_state;
   pipe->create_tes_state = ir_create_shader_state;
   pipe->bind_tes_state = ir_bind_tes_state;
   pipe->delete_tes_state = ir_delete_shader_state;
   pipe->set_patch_vertices = ir_set_patch_vertices;
   pipe->set_tess_state = ir_set_tess_state;
   pipe->create_gs_state = ir_create_shader_state;
   pipe->bind_gs_state = ir_bind_gs_state;
   pipe->delete_gs_state = ir_delete_shader_state;
   pipe->create_fs_state = ir_create_shader_state;
   pipe->bind_fs_state = ir_bind_fs_state;
   pipe->delete_fs_state = ir_delete_shader_state;

   pipe->stream_uploader = u_upload_create_default(pipe);
   if (!pipe->stream_uploader) {
      FREE(ctx);
      return NULL;
   }
   pipe->const_uploader = pipe->stream_uploader;
   ctx->blitter = util_blitter_create(pipe);
   if (!ctx->blitter) {
      u_upload_destroy(pipe->stream_uploader);
      FREE(ctx);
      return NULL;
   }
   /* Internal resolve shaders can fetch samples without exposing the full API. */
   util_blitter_set_texture_multisample(ctx->blitter, true);
   struct ir_screen *screen = ir_screen(pscreen);
   simple_mtx_lock(screen->submit_mutex);
   ctx->next = *ir_context_list(screen);
   *ir_context_list(screen) = ctx;
   simple_mtx_unlock(screen->submit_mutex);
   return pipe;
}

/*
 * Screen creation
 */

static uint64_t
ir_get_timestamp(struct pipe_screen *screen)
{
   return ir_hip_safe_timestamp(ir_screen(screen)->hip);
}

static const nir_shader_compiler_options ir_nir_options = {
   .float_mul_add32 = nir_float_muladd_support_has_ffma,
   .float_mul_add64 = nir_float_muladd_support_has_ffma,
   .lower_uniforms_to_ubo = true,
   .io_options = nir_io_use_frag_result_dual_src_blend,
   .support_indirect_outputs = BITFIELD_BIT(MESA_SHADER_TESS_CTRL),
   .lower_fdph = true,
   .lower_iabs = true,
   .lower_isign = true,
   .lower_bitfield_extract = true,
   .lower_bitfield_insert = true,
   .lower_insert_byte = true,
   .lower_insert_word = true,
   .lower_flrp32 = true,
   .lower_flrp64 = true,
   .lower_fmod = true,
   .lower_ffract = true,
   .lower_scmp = true,
   .lower_pack_unorm_2x16 = true,
   .lower_pack_unorm_4x8 = true,
   .lower_pack_snorm_2x16 = true,
   .lower_pack_snorm_4x8 = true,
   .lower_unpack_unorm_2x16 = true,
   .lower_unpack_unorm_4x8 = true,
   .lower_unpack_snorm_2x16 = true,
   .lower_unpack_snorm_4x8 = true,
   .lower_pack_half_2x16 = true,
};

struct pipe_screen *
instinct_create_screen(struct sw_winsys *winsys)
{
   struct ir_screen *screen = CALLOC_STRUCT(ir_screen);
   struct pipe_screen *pscreen;
   struct pipe_caps *caps;

   if (!screen)
      return NULL;

   screen->base.transfer_helper =
      u_transfer_helper_create(&ir_transfer_vtbl, U_TRANSFER_HELPER_MSAA_MAP);

   screen->hip = ir_hip_create();
   if (!screen->hip) {
      u_transfer_helper_destroy(screen->base.transfer_helper);
      FREE(screen);
      return NULL;
   }

   screen->winsys = winsys;
   screen->submit_mutex = ir_hip_submission_mutex(screen->hip);
   mtx_init(&screen->compile_mutex, mtx_plain);
   atomic_init(&screen->shader_jobs, 0);
   util_queue_init(&screen->shader_queue, "ir_emit", IR_COMPILE_JOBS, 1,
                   UTIL_QUEUE_INIT_USE_MINIMUM_PRIORITY, NULL);
   util_queue_init(&screen->compile_queue, "ir_compile", IR_COMPILE_JOBS, 1,
                   UTIL_QUEUE_INIT_USE_MINIMUM_PRIORITY, NULL);
   /* The fixed generic executor is compiled at screen startup, not on first
    * shader demand. Disk-cache hits still use normal compiler identity keys. */
   char *generic_error = NULL;
   screen->blend_source = ir_nir_blend_source(&generic_error);
   if (!screen->blend_source)
      ir_reject(generic_error ? generic_error : "advanced blend source allocation");
   char *generic = ir_nir_generic_source(&generic_error);
   if (generic) {
      struct util_dynarray empty = UTIL_DYNARRAY_INIT;
      size_t bytes;
      char *source = ir_module_source(screen, &empty, &bytes, generic);
      screen->generic_module = ir_hip_compile(screen->hip, source, &generic_error);
      free(source);
      free(generic);
   }
   if (!screen->generic_module)
      fprintf(stderr, "instinct generic executor unavailable: %s\n", generic_error ? generic_error : "out of memory");
   free(generic_error);
   pscreen = &screen->base;
   pscreen->destroy = ir_screen_destroy;
   pscreen->get_name = ir_get_name;
   pscreen->get_vendor = ir_get_vendor;
   pscreen->get_device_vendor = ir_get_device_vendor;
   pscreen->get_screen_fd = ir_get_screen_fd;
   if (ir_hip_timestamp_supported(screen->hip))
      pscreen->get_timestamp = ir_get_timestamp;
   pscreen->context_create = ir_context_create;
   pscreen->is_format_supported = ir_is_format_supported;
   pscreen->resource_create = ir_resource_create;
   pscreen->can_create_resource = ir_can_create_resource;
   if (ir_hip_memory_supported(screen->hip)) {
      pscreen->memobj_create_from_handle = ir_memobj_create;
      pscreen->memobj_destroy = ir_memobj_destroy;
      pscreen->resource_from_memobj = ir_resource_from_memobj;
      pscreen->resource_get_handle = ir_resource_get_handle;
      pscreen->interop_export_object = ir_interop_export;
      pscreen->get_device_uuid = ir_get_device_uuid;
      pscreen->get_driver_uuid = ir_get_driver_uuid;
   }
   pscreen->resource_destroy = ir_resource_destroy;
   pscreen->flush_frontbuffer = ir_flush_frontbuffer;
   pscreen->fence_reference = ir_fence_reference;
   pscreen->fence_finish = ir_fence_finish;

   u_init_pipe_screen_caps(pscreen, 1);

   caps = (struct pipe_caps *)&pscreen->caps;
   caps->cull_distance = true;
   caps->doubles = true;
   caps->occlusion_query = true;
   caps->framebuffer_no_attachment = true;
   caps->conditional_render = true;
   caps->conditional_render_inverted = true;
   caps->device_reset_status_query = true;
   caps->robust_buffer_access_behavior = true;
   caps->query_time_elapsed = true;
   caps->query_buffer_object = true;
   /* Both immediate and queued timestamps use the verified GPU steady counter. */
   caps->query_timestamp = ir_hip_timestamp_supported(screen->hip);
   caps->query_so_overflow = true;
   caps->stream_output_pause_resume = true;
   caps->stream_output_interleave_buffers = true;
   caps->max_vertex_streams = IR_GS_MAX_STREAMS;
   caps->max_stream_output_buffers = 4;
   caps->max_stream_output_separate_components = 64;
   caps->max_stream_output_interleaved_components = 64;
   caps->memobj = ir_hip_memory_supported(screen->hip);
   caps->linear_image_pitch_alignment = 64;
   caps->linear_image_base_address_alignment = 64;
   caps->user_vertex_buffers = false;
   caps->clear_scissored = true;
   caps->clear_masked = true;
   caps->blend_equation_separate = true;
   caps->blend_equation_advanced = true;
   caps->max_render_targets = IR_MAX_RENDER_TARGETS;
   caps->max_dual_source_render_targets = 1;
   caps->indep_blend_enable = true;
   caps->indep_blend_func = true;
   caps->mixed_framebuffer_sizes = true;
   caps->texture_buffer_objects = true;
   caps->copy_between_compressed_and_plain_formats = true;
   caps->fragment_shader_texture_lod = true;
   caps->max_texture_gather_components = 4;
   caps->min_texture_gather_offset = -32;
   caps->max_texture_gather_offset = 31;
   caps->texture_query_lod = true;
   caps->texture_query_samples = true;
   caps->texture_barrier = true;
   caps->max_texel_buffer_elements = 1u << 27;
   caps->texture_buffer_offset_alignment = 1;
   caps->mixed_color_depth_bits = true;
   caps->texture_transfer_modes = 0;
   /* Probe the actual runtime/device path, not just the optional alias symbol.
    * The allocation is not submitted anywhere and can be freed immediately.
    */
   void *coherent_device = NULL;
   unsigned map_alignment = MAX2(caps->min_map_buffer_alignment, 1);
   void *coherent_host = ir_hip_alloc_coherent(screen->hip, map_alignment,
                                               &coherent_device);
   caps->buffer_map_persistent_coherent = coherent_host && coherent_device &&
      (uintptr_t)coherent_host % map_alignment == 0 &&
      !ir_hip_device_reset(screen->hip);
   ir_hip_free_pinned_complete(screen->hip, coherent_host);
   if (ir_hip_device_reset(screen->hip))
      caps->buffer_map_persistent_coherent = false;
   caps->shareable_shaders = false;
   caps->npot_textures = true;
   caps->texture_swizzle = true;
   caps->vs_instanceid = true;
   caps->start_instance = true;
   caps->vertex_element_instance_divisor = true;
   caps->texture_float_linear = true;
   caps->texture_half_float_linear = true;
   caps->texture_mirror_clamp_to_edge = true;
   /* Mesa selects back colors with the existing two-sided NIR lowering. */
   caps->two_sided_color = false;
   caps->vertex_color_unclamped = true;
   caps->clip_halfz = true;
   caps->depth_clip_disable = true;
   /* Mesa lowers fixed user planes to the same clip-distance outputs as GLSL. */
   caps->clip_planes = 0;
   caps->max_texture_lod_bias = IR_MAX_LOD_BIAS;
   caps->tgsi_texcoord = true;
   caps->max_texture_2d_size = 16384;
   caps->max_texture_3d_levels = 12;
   caps->max_texture_cube_levels = 15;
   caps->cube_map_array = true;
   caps->sample_shading = true;
   caps->shader_array_components = true;
   caps->fs_fine_derivative = true;
   caps->texture_multisample = true;
   caps->multiview = 2;
   caps->sampler_view_target = true;
   caps->seamless_cube_map = true;
   caps->seamless_cube_map_per_texture = true;
   caps->max_texture_array_layers = 2048;
   caps->max_viewports = IR_MAX_VIEWPORTS;
   caps->viewport_subpixel_bits = 8;
   caps->max_constant_buffer_size = 65536;
   caps->constant_buffer_offset_alignment = 4;
   caps->fs_coord_origin_upper_left = true;
   caps->fs_coord_pixel_center_half_integer = true;
   caps->max_geometry_output_vertices = IR_GS_MAX_VERTICES;
   caps->max_geometry_total_output_components = 1024;
   caps->max_gs_invocations = IR_GS_MAX_INVOCATIONS;
   caps->glsl_feature_level = 450;
   caps->glsl_feature_level_compatibility = 450;
   caps->essl_feature_level = 320;
   caps->supported_prim_modes = BITFIELD_BIT(MESA_PRIM_POINTS) |
                                BITFIELD_BIT(MESA_PRIM_LINES) |
                                BITFIELD_BIT(MESA_PRIM_LINE_STRIP) |
                                BITFIELD_BIT(MESA_PRIM_LINE_LOOP) |
                                BITFIELD_BIT(MESA_PRIM_TRIANGLES) |
                                BITFIELD_BIT(MESA_PRIM_TRIANGLE_STRIP) |
                                BITFIELD_BIT(MESA_PRIM_TRIANGLE_FAN) |
                                BITFIELD_BIT(MESA_PRIM_QUADS) |
                                BITFIELD_BIT(MESA_PRIM_QUAD_STRIP) |
                                BITFIELD_BIT(MESA_PRIM_POLYGON) |
                                BITFIELD_BIT(MESA_PRIM_LINES_ADJACENCY) |
                                BITFIELD_BIT(MESA_PRIM_LINE_STRIP_ADJACENCY) |
                                BITFIELD_BIT(MESA_PRIM_TRIANGLES_ADJACENCY) |
                                BITFIELD_BIT(MESA_PRIM_TRIANGLE_STRIP_ADJACENCY);
   caps->draw_indirect = true;
   caps->multi_draw_indirect = true;
   caps->multi_draw_indirect_params = true;
   caps->multi_draw_indirect_partial_stride = true;
   caps->primitive_restart = true;
   caps->primitive_restart_fixed_index = true;
   caps->supported_prim_modes_with_restart =
       caps->supported_prim_modes & ~BITFIELD_BIT(MESA_PRIM_PATCHES);
   caps->quads_follow_provoking_vertex_convention = true;
   caps->dithering = false;
   caps->max_line_width = 8;
   caps->max_line_width_aa = 8;
   caps->min_line_width = 1;
   caps->min_line_width_aa = 1;
   caps->min_point_size_aa = 1;
   caps->max_point_size_aa = 8;
   caps->max_point_size = 8;
   caps->min_point_size = 1;

   /* Generic varyings occupy semantic slots 32..47, separately from builtins. */
   caps->max_varyings = 16;

   for (unsigned s = 0; s <= IR_STAGE_GEOMETRY; s++) {
      mesa_shader_stage stage =
         s == IR_STAGE_GEOMETRY ? MESA_SHADER_GEOMETRY :
         s == IR_STAGE_COMPUTE ? MESA_SHADER_COMPUTE :
         s == IR_STAGE_FRAGMENT ? MESA_SHADER_FRAGMENT : MESA_SHADER_VERTEX;
      struct pipe_shader_caps *scaps =
         (struct pipe_shader_caps *)&pscreen->shader_caps[stage];

      pscreen->nir_options[stage] = &ir_nir_options;
      scaps->integers = true;
      /* Indirect locals are lowered to invocation-local HIP scratch by the
       * emitter. Do not turn them into divergent if trees in the linker.
       */
      scaps->indirect_temp_addr = true;
      scaps->max_instructions = 16384;
      scaps->max_alu_instructions = 16384;
      scaps->max_inputs = stage == MESA_SHADER_FRAGMENT ? 32 : 16;
      /* VS/GS storage retains all 64 semantic slots, including 32 user vec4s. */
      scaps->max_outputs =
         stage == MESA_SHADER_VERTEX || stage == MESA_SHADER_GEOMETRY ? 32 : 16;
      scaps->max_temps = 256;
      scaps->max_const_buffer0_size = 65536;
      scaps->max_const_buffers = IR_MAX_CONST_BUFFERS;
      scaps->indirect_const_addr = true;
      scaps->max_texture_samplers = 16;
      scaps->max_sampler_views = 16;
      scaps->supported_irs = 1 << PIPE_SHADER_IR_NIR;
      if (stage == MESA_SHADER_COMPUTE || stage == MESA_SHADER_FRAGMENT ||
          stage == MESA_SHADER_VERTEX)
         scaps->max_shader_buffers = IR_MAX_SHADER_BUFFERS;
      if (stage == MESA_SHADER_COMPUTE || stage == MESA_SHADER_FRAGMENT) {
         scaps->max_shader_images = IR_MAX_IMAGES;
         scaps->indirect_const_addr = true;
      }
   }

   struct pipe_compute_caps *ccaps = (struct pipe_compute_caps *)&pscreen->compute_caps;
   ccaps->address_bits = 64;
   ccaps->grid_dimension = 3;
   ccaps->max_threads_per_block = 1024;
   ccaps->max_local_size = 32768;
   for (unsigned i = 0; i < 3; i++) {
      ccaps->max_grid_size[i] = 65535;
      ccaps->max_block_size[i] = i == 2 ? 64 : 1024;
   }
   /* Direct and GPU-scheduled indirect compute use bounded buffers/images;
    * fragment memory effects obey helpers and explicit early/late tests.
    * Higher GL/GLSL version gates remain independent of these extensions.
    */
   caps->shader_buffer_offset_alignment = 4;
   caps->image_store_formatted = true;
   caps->compute = true;

   for (mesa_shader_stage stage = MESA_SHADER_TESS_CTRL;
        stage <= MESA_SHADER_TESS_EVAL; stage++) {
      struct pipe_shader_caps *scaps =
         (struct pipe_shader_caps *)&pscreen->shader_caps[stage];
      *scaps = pscreen->shader_caps[MESA_SHADER_VERTEX];
      scaps->max_shader_buffers = 0;
      scaps->max_inputs = 32;
      scaps->max_outputs = 32;
   }
   caps->max_shader_patch_varyings = 30;
   caps->primitive_restart_for_patches = true;
   caps->supported_prim_modes |= BITFIELD_BIT(MESA_PRIM_PATCHES);
   caps->supported_prim_modes_with_restart = caps->supported_prim_modes;

   pscreen->nir_options[MESA_SHADER_GEOMETRY] = &ir_nir_options;
   pscreen->nir_options[MESA_SHADER_TESS_CTRL] =
       pscreen->nir_options[MESA_SHADER_TESS_EVAL] = &ir_nir_options;

   fprintf(stderr, "instinct: experimental HIP backend; "
                   "unsupported rendering fails explicitly\n");
   return pscreen;
}
