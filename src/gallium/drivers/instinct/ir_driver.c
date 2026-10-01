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
#include "util/os_time.h"
#include <stdatomic.h>
#include <sys/stat.h>
#include "ir_hip.h"
#include "ir_nir.h"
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
#include "ir_format_source.h"
#include "ir_vertex.h"
#include "ir_vertex_header.h"
#include "ir_vertex_source.h"

#include "compiler/nir/nir.h"
#include "tgsi/tgsi_from_mesa.h"
#include "nir/tgsi_to_nir.h"
#include "util/u_blitter.h"
#include "indices/u_indices.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "util/format/u_format.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/mesa-blake3.h"
#include "util/simple_mtx.h"
#include "util/u_call_once.h"
#include "util/u_dynarray.h"
#include "util/u_framebuffer.h"
#include "util/u_helpers.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/u_pack_color.h"
#include "util/u_prim.h"
#include "util/u_screen.h"
#include "util/u_surface.h"
#include "util/u_transfer.h"
#include "util/u_upload_mgr.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define IR_MAX_SLOTS IR_RASTER_SLOTS

/* Only the vertex and fragment stages exist. */
enum ir_stage {
   IR_STAGE_VERTEX,
   IR_STAGE_FRAGMENT,
   IR_NUM_STAGES,
};

struct ir_screen {
   struct pipe_screen base;
   struct ir_hip *hip;
   simple_mtx_t *submit_mutex;
};

/* Device memory laid out as levels of (layers x rows x stride) bytes. */
struct ir_resource {
   struct pipe_resource base;
   void *device;
   /* Persistent buffers use coherent pinned host storage instead of HBM.
    * All kernels still access device; host is its stable CPU alias.
    */
   void *host;
   struct ir_memory_object *memory;
   uint64_t memory_offset;
   size_t size;
   size_t offset[PIPE_MAX_TEXTURE_LEVELS];
   unsigned stride[PIPE_MAX_TEXTURE_LEVELS];
   uint64_t layer[PIPE_MAX_TEXTURE_LEVELS];
};

/* Command storage and resource references are recycled only after completion. */
struct ir_frame {
   struct util_dynarray commands;
   struct util_dynarray clears;
   struct util_dynarray resources;
   struct util_dynarray upload;
   struct util_dynarray relocations;
   void *host, *device, *scratch;
   size_t capacity, scratch_capacity, scratch_bytes;
   struct pipe_fence_handle *fence;
   struct ir_hip_module *module;
   unsigned char module_key[BLAKE3_OUT_LEN];
};

struct ir_shader {
   unsigned refs;
   nir_shader *nir;
   char *source;
   char name[BLAKE3_HEX_LEN + 8];
   unsigned input_slot[IR_MAX_SLOTS];
   uint64_t inputs;
   struct ir_nir_resources resources;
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
   struct ir_program *next;
};

struct ir_memory_object {
   struct pipe_memory_object base;
   struct pipe_reference reference;
   struct ir_hip_memory *memory;
   dev_t device;
   ino_t inode;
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
   struct blitter_context *blitter;

   struct ir_shader *vs;
   struct ir_shader *fs;
   struct ir_elements *elements;

   struct pipe_vertex_buffer vb[PIPE_MAX_ATTRIBS];
   unsigned num_vb;
   struct pipe_constant_buffer cb[IR_NUM_STAGES][IR_MAX_CONST_BUFFERS];
   struct pipe_sampler_state samplers[IR_NUM_STAGES][IR_MAX_SAMPLERS];
   uint32_t sampler_mask[IR_NUM_STAGES];
   struct pipe_sampler_view *views[IR_NUM_STAGES][IR_MAX_SAMPLERS];

   struct pipe_viewport_state viewport;
   struct pipe_scissor_state scissor;
   struct pipe_rasterizer_state rasterizer;
   struct pipe_depth_stencil_alpha_state dsa;
   struct pipe_stencil_ref stencil_ref;
   unsigned sample_mask;
   struct pipe_blend_state blend;
   struct pipe_blend_color blend_color;
   struct pipe_framebuffer_state fb;

   struct ir_program *programs;

   struct ir_frame frames[3];
   unsigned current_frame;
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
   void *color, *depth;
   unsigned vertex_state, indices;
   unsigned ubos[IR_NUM_STAGES], resources[IR_NUM_STAGES];
   unsigned instances;
   unsigned read_start, read_end;
   struct pipe_resource *color_resource, *depth_resource;
};

struct ir_command {
   bool draw;
   union {
      struct ir_draw d;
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
   return stage == MESA_SHADER_FRAGMENT ? IR_STAGE_FRAGMENT : IR_STAGE_VERTEX;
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
   const struct util_format_description *desc = util_format_description(format);
   if (desc->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       desc->colorspace != UTIL_FORMAT_COLORSPACE_RGB ||
       !desc->block.bits || desc->block.bits > 128)
      return false;
   for (unsigned c = 0; c < 4; c++) {
      const struct util_format_channel_description *ch = &desc->channel[c];
      if (ch->type == UTIL_FORMAT_TYPE_VOID)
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

static bool
ir_can_create_resource(struct pipe_screen *pscreen,
                       const struct pipe_resource *templ)
{
   struct pipe_resource *resource = ir_resource_layout(pscreen, templ);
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
   if (templ->flags & (PIPE_RESOURCE_FLAG_MAP_PERSISTENT |
                       PIPE_RESOURCE_FLAG_MAP_COHERENT)) {
      if (templ->target != PIPE_BUFFER ||
          !(templ->flags & PIPE_RESOURCE_FLAG_MAP_PERSISTENT)) {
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
   }
}

/* Caller holds the screen lock, so no upload/status storage can be recycled. */
static void
ir_check_completed(struct ir_screen *screen)
{
   for (struct ir_context *ctx = *ir_context_list(screen); ctx; ctx = ctx->next) {
      for (unsigned i = 0; i < ARRAY_SIZE(ctx->frames); i++)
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
   if (!ir_hip_synchronize(screen->hip))
      ir_reject("frontbuffer completion");
   ir_check_completed(screen);
   simple_mtx_unlock(screen->submit_mutex);
}

static void
ir_screen_destroy(struct pipe_screen *pscreen)
{
   ir_hip_destroy(ir_screen(pscreen)->hip);
   FREE(pscreen);
}

/*
 * Flush and clears
 */

static void
ir_program_release(struct ir_program *program);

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

static void
ir_frame_recycle(struct pipe_screen *screen, struct ir_frame *frame)
{
   if (frame->fence) {
      if (!ir_hip_event_wait(frame->fence->event, OS_TIMEOUT_INFINITE))
         ir_reject("frame completion failure");
      ir_check_frame(frame);
      ir_fence_reference(screen, &frame->fence, NULL);
   }
   util_dynarray_foreach(&frame->commands, struct ir_command, cmd) {
      if (cmd->draw)
         ir_program_release(cmd->d.program);
   }
   util_dynarray_foreach(&frame->resources, struct pipe_resource *, res)
      pipe_resource_reference(res, NULL);
   util_dynarray_clear(&frame->resources);
   util_dynarray_clear(&frame->commands);
   util_dynarray_clear(&frame->clears);
   util_dynarray_clear(&frame->upload);
   util_dynarray_clear(&frame->relocations);
   frame->scratch_bytes = 256;
}

static struct ir_frame *
ir_recording_frame(struct ir_context *ctx)
{
   struct ir_frame *frame = &ctx->frames[ctx->current_frame];
   if (frame->fence)
      ir_frame_recycle(ctx->base.screen, frame);
   if (!frame->upload.size) {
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
   struct ir_command *clear;
   unsigned commands, vertex_work, setup_work;
   unsigned vertex_groups, setup_groups, primitives;
   size_t primitive_offset, bin_offsets[7];
   struct ir_bins bins;
};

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

static void
ir_frame_module(struct ir_context *ctx, struct ir_frame *frame,
                struct util_dynarray *variants)
{
   util_dynarray_foreach(&frame->commands, struct ir_command, cmd) {
      if (!cmd->draw)
         continue;
      struct ir_shader *shaders[] = {cmd->d.program->vs, cmd->d.program->fs};
      for (unsigned s = 0; s < 2; s++) {
         struct ir_shader **v = util_dynarray_grow(variants, struct ir_shader *, 1);
         if (!v)
            ir_reject("frame variants");
         *v = shaders[s];
      }
   }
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
   if (!count)
      return;
   blake3_hasher hash;
   unsigned char key[BLAKE3_OUT_LEN];
   _mesa_blake3_init(&hash);
   util_dynarray_foreach(variants, struct ir_shader *, v)
      _mesa_blake3_update(&hash, (*v)->name, strlen((*v)->name) + 1);
   _mesa_blake3_final(&hash, key);
   if (frame->module && !memcmp(key, frame->module_key, sizeof(key)))
      return;

   struct util_dynarray source = UTIL_DYNARRAY_INIT;
   ir_source_append(&source, ir_raster_header);
   ir_source_append(&source, ir_epoch_header);
   ir_source_append(&source, ir_bin_header);
   ir_source_append(&source, ir_texture_header);
   ir_source_append(&source, ir_vertex_header);
   ir_source_append(&source, ir_format_source);
   ir_source_append(&source, ir_texture_source);
   util_dynarray_foreach(variants, struct ir_shader *, v)
      ir_source_append(&source, (*v)->source);
   ir_source_append(&source, ir_fragment_source);
   for (unsigned stage = 0; stage < 2; stage++) {
      ir_source_append(&source, stage ?
         "\n__device__ __forceinline__ bool ir_run_fs(" :
         "\n__device__ bool ir_run_vs(");
      if (stage) {
         ir_source_append(&source,
            "unsigned variant, const float4 *vertices, const ir_primitive &primitive, "
            "const ir_raster_state &state, float3 weight, float4 centroid, float4 fragcoord, bool front, "
            "float4 &color, float &depth, ");
      } else {
         ir_source_append(&source,
            "unsigned variant, const float4 *input, float4 *output, ");
      }
      ir_source_append(&source,
         "const unsigned char *const *ubos, const ir_shader_resources *resources, "
         "ir_draw_id ids, bool helper) { switch (variant) {\n");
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
                  "case %u: { float4 input[64] = {}, output[64] = {};\n", i);
         ir_source_append(&source, call);
         for (unsigned slot = 0; slot < IR_MAX_SLOTS; slot++) {
            if (!(v->inputs & BITFIELD64_BIT(slot)) ||
                slot == VARYING_SLOT_POS || slot == VARYING_SLOT_FACE)
               continue;
            snprintf(call, sizeof(call),
                     "input[%u] = ir_fragment_input<%u>(vertices, primitive, "
                     "state, weight, fragcoord, centroid);\n", slot, slot);
            ir_source_append(&source, call);
         }
         unsigned color_slot =
            (v->nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DATA0)) ?
            FRAG_RESULT_DATA0 : FRAG_RESULT_COLOR;
         snprintf(call, sizeof(call),
                  "input[%u] = fragcoord; input[%u].x = __uint_as_float(front ? ~0u : 0u);\n"
                  "input[%u] = ir_fragment_input<%u>(vertices, primitive, state, weight, fragcoord, centroid);\n"
                  "bool keep = %s(input, output, ubos, resources, ids, helper);\n"
                  "color = output[%u]; depth = output[%u].x; return keep; }\n",
                  VARYING_SLOT_POS, VARYING_SLOT_FACE,
                  VARYING_SLOT_PNTC, VARYING_SLOT_PNTC, v->name,
                  color_slot, FRAG_RESULT_DEPTH);
         ir_source_append(&source, call);
      }
      ir_source_append(&source, "default: return false; } }\n");
   }
   ir_source_append(&source, ir_vertex_source);
   ir_source_append(&source, ir_setup_source);
   ir_source_append(&source, ir_bin_source);
   ir_source_append(&source, ir_raster_source);
   {
      char *zero = util_dynarray_grow(&source, char, 1);
      if (!zero)
         ir_reject("frame source terminator");
      *zero = 0;
      char *error = NULL;
      struct ir_hip_module *module = ir_hip_compile(ir_device(&ctx->base), source.data, &error);
      if (!module) {
         fprintf(stderr, "instinct frame module: %s\n", error ? error : "unknown failure");
         free(error);
         ir_reject("frame module compilation");
      }
      ir_hip_module_destroy_complete(frame->module);
      frame->module = module;
      memcpy(frame->module_key, key, sizeof(key));
   }
   util_dynarray_fini(&source);
}

static bool
ir_epoch_target_equal(const struct ir_draw *a, const struct ir_draw *b)
{
   return a->color == b->color && a->depth == b->depth &&
          a->state.width == b->state.width && a->state.height == b->state.height &&
          a->state.color_format == b->state.color_format &&
          a->state.color_stride == b->state.color_stride &&
          a->state.sample_count == b->state.sample_count &&
          a->state.depth_format == b->state.depth_format &&
          a->state.depth_stride == b->state.depth_stride &&
          a->state.stencil_bytes == b->state.stencil_bytes;
}

static bool
ir_epoch_dependency(struct ir_frame *frame, const struct ir_draw *target,
                    const struct ir_draw *draw)
{
   for (unsigned i = draw->read_start; i < draw->read_end; i++) {
      struct pipe_resource *res =
         *util_dynarray_element(&frame->resources, struct pipe_resource *, i);
      if (res == target->color_resource || res == target->depth_resource)
         return true;
   }
   return false;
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
      unsigned bytes = depth ?
         (target->state.stencil_bytes ? target->state.stencil_bytes :
          target->state.depth_format == IR_RASTER_DEPTH_Z16 ? 2 : 4) :
         (target->state.color_format >= IR_COLOR_B5G6R5 ? 2 : 4);
      if (r->element_bytes != bytes ||
          r->sample_count != target->state.sample_count)
         return false;
      if ((!depth && r->dst != (uintptr_t)target->color) || c->z || c->depth != 1 ||
          c->x > target->state.width || c->width > target->state.width - c->x ||
          c->y > target->state.height || c->height > target->state.height - c->y ||
          r->element_bytes > 8 ||
          r->row_stride != (depth ? target->state.depth_stride : target->state.color_stride))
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

static void
ir_prepare_epochs(struct ir_frame *frame, struct util_dynarray *epochs,
                  struct util_dynarray *variants)
{
   unsigned total = util_dynarray_num_elements(&frame->commands, struct ir_command);
   for (unsigned first = 0; first < total;) {
      struct ir_command *head = util_dynarray_element(&frame->commands, struct ir_command, first);
      struct ir_draw *target = head->draw ? &head->d : NULL;
      if (!target && first + 1 < total) {
         struct ir_command *next = util_dynarray_element(&frame->commands, struct ir_command, first + 1);
         if (next->draw && ir_epoch_clear_compatible(frame, head, &next->d) &&
             !ir_epoch_dependency(frame, &next->d, &next->d))
            target = &next->d;
      }
      struct ir_epoch *epoch = util_dynarray_grow(epochs, struct ir_epoch, 1);
      if (!epoch)
         ir_reject("epoch allocation");
      *epoch = (struct ir_epoch){.target = target};
      if (!target) {
         epoch->clear = head;
         first++;
         continue;
      }
      struct util_dynarray commands = UTIL_DYNARRAY_INIT;
      struct util_dynarray vertex_work = UTIL_DYNARRAY_INIT;
      struct util_dynarray setup_work = UTIL_DYNARRAY_INIT;
      size_t scratch = 0;
      unsigned end = first;
      for (; end < total; end++) {
         struct ir_command *cmd = util_dynarray_element(&frame->commands, struct ir_command, end);
         if (cmd->draw) {
            struct ir_draw *d = &cmd->d;
            if (!ir_epoch_target_equal(target, d) ||
                (end != first && ir_epoch_dependency(frame, target, d)))
               break;
            for (unsigned instance = 0; instance < d->instances; instance++) {
               if (d->state.triangle_count > UINT_MAX - epoch->primitives)
                  ir_reject("epoch primitive count");
               unsigned index = util_dynarray_num_elements(&commands, struct ir_epoch_command);
               struct ir_epoch_command c = {
                  .state = d->state, .vertex_state = d->vertex_state, .indices = d->indices,
                  .ubos = {d->ubos[0], d->ubos[1]},
                  .resources = {d->resources[0], d->resources[1]},
                  .vs = ir_variant_id(variants, d->program->vs),
                  .fs = ir_variant_id(variants, d->program->fs),
                  .instance = instance, .first = epoch->primitives,
                  .count = d->state.triangle_count,
                  .output = ir_scratch_alloc(&scratch,
                     (size_t)d->state.vertex_count * IR_MAX_SLOTS * 16),
               };
               epoch->primitives += c.count;
               ir_epoch_append_command(&commands, &c);
               ir_epoch_work_append(&vertex_work, index, d->state.vertex_count);
               ir_epoch_work_append(&setup_work, index, c.count);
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
                        .bytes = r->element_bytes, .depth = r->dst == (uintptr_t)target->depth},
               };
               memcpy(command.c.value, c->value, sizeof(command.c.value));
               memcpy(command.c.mask, c->mask, sizeof(command.c.mask));
               ir_epoch_append_command(&commands, &command);
               ir_epoch_work_append(&setup_work, index, 1);
            }
         }
      }
      epoch->commands = ir_frame_alloc(frame, commands.data, commands.size);
      epoch->vertex_groups = util_dynarray_num_elements(&vertex_work, struct ir_epoch_work);
      epoch->setup_groups = util_dynarray_num_elements(&setup_work, struct ir_epoch_work);
      epoch->vertex_work = ir_frame_alloc(frame, vertex_work.data, vertex_work.size);
      epoch->setup_work = ir_frame_alloc(frame, setup_work.data, setup_work.size);
      epoch->primitive_offset = ir_scratch_alloc(&scratch,
         (size_t)epoch->primitives * sizeof(struct ir_primitive));
      struct ir_bins *bins = &epoch->bins;
      bins->count = MIN2(epoch->primitives, IR_BIN_BATCH);
      bins->chunks = DIV_ROUND_UP(bins->count, IR_BIN_CHUNK);
      bins->tiles_x = DIV_ROUND_UP(target->state.width, 16);
      bins->tiles_y = DIV_ROUND_UP(target->state.height, 16);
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
      for (unsigned i = 0; i < ARRAY_SIZE(sizes); i++)
         epoch->bin_offsets[i] = ir_scratch_alloc(&scratch, sizes[i]);
      frame->scratch_bytes = MAX2(frame->scratch_bytes, scratch);
      util_dynarray_fini(&commands);
      util_dynarray_fini(&vertex_work);
      util_dynarray_fini(&setup_work);
      first = end;
   }
}

static bool
ir_bins_prefix(struct ir_hip_module *module, struct ir_bins *bins,
               bool fine, void *error)
{
   unsigned count = fine ? bins->tiles_x * bins->tiles_y :
      (bins->regions_x * bins->regions_y + 1) * bins->chunks;
   unsigned blocks = DIV_ROUND_UP(count, IR_BIN_SCAN_BLOCK);
   if (blocks > IR_BIN_SCAN_BLOCK)
      return false;
   bool totals = false;
   void *args[] = {bins, &fine, &totals, &error};
   if (!ir_hip_launch(module, "ir_bin_prefix_kernel", MAX2(blocks, 1), 1, 1,
                      IR_BIN_CHUNK, 1, 1, 0, args))
      return false;
   if (blocks <= 1)
      return true;
   totals = true;
   void *add_args[] = {bins, &fine, &error};
   return ir_hip_launch(module, "ir_bin_prefix_kernel", 1, 1, 1,
                        IR_BIN_CHUNK, 1, 1, 0, args) &&
          ir_hip_launch(module, "ir_bin_prefix_add_kernel",
                        DIV_ROUND_UP(count, IR_BIN_CHUNK), 1, 1,
                        IR_BIN_CHUNK, 1, 1, 0, add_args);
}

static void
ir_bins_build(struct ir_hip_module *module, struct ir_bins *bins,
              void *primitives, void *commands, void *error,
              const struct ir_raster_state *state)
{
   bool scatter = false, fine = false;
   void *bounds_args[] = {&primitives, &commands, bins, (void *)state};
   void *coarse_args[] = {bins, &scatter, &error};
   void *fine_args[] = {bins, &scatter, &error};
   unsigned regions = bins->regions_x * bins->regions_y + 1;
   unsigned tiles = bins->tiles_x * bins->tiles_y;

   if (!ir_hip_launch(module, "ir_bin_bounds_kernel", bins->chunks, 1, 1,
                      IR_BIN_CHUNK, 1, 1, 0, bounds_args) ||
       !ir_hip_launch(module, "ir_bin_coarse_kernel", regions * bins->chunks, 1, 1,
                      IR_BIN_CHUNK, 1, 1, 0, coarse_args) ||
       !ir_bins_prefix(module, bins, fine, error))
      ir_reject("coarse bin count");
   scatter = true;
   if (!ir_hip_launch(module, "ir_bin_coarse_kernel", regions * bins->chunks, 1, 1,
                      IR_BIN_CHUNK, 1, 1, 0, coarse_args))
      ir_reject("coarse bin scatter");
   scatter = false;
   fine = true;
   if (!ir_hip_launch(module, "ir_bin_fine_kernel", tiles, 1, 1,
                      IR_BIN_CHUNK, 1, 1, 0, fine_args) ||
       !ir_bins_prefix(module, bins, fine, error))
      ir_reject("fine bin count");
   scatter = true;
   if (!ir_hip_launch(module, "ir_bin_fine_kernel", tiles, 1, 1,
                      IR_BIN_CHUNK, 1, 1, 0, fine_args))
      ir_reject("fine bin scatter");
}

/* The screen submission mutex also protects its context recorder list. */
static void
ir_submit(struct ir_context *ctx, struct pipe_fence_handle **fence)
{
   struct pipe_context *pipe = &ctx->base;
   struct ir_hip *hip = ir_device(pipe);
   struct ir_frame *frame = &ctx->frames[ctx->current_frame];
   if (!frame->fence)
      ir_finish_clears(frame);
   bool pending = !frame->fence && frame->commands.size;
   if (!pending && !fence)
      return;
   struct util_dynarray epochs = UTIL_DYNARRAY_INIT;
   struct util_dynarray variants = UTIL_DYNARRAY_INIT;
   if (pending) {
      ir_frame_module(ctx, frame, &variants);
      ir_prepare_epochs(frame, &epochs, &variants);
      if (frame->capacity < frame->upload.size) {
         ir_hip_free(hip, frame->device);
         ir_hip_free_pinned(hip, frame->host);
         frame->capacity = MAX2((size_t)frame->upload.size * 2, 4096);
         frame->host = ir_hip_alloc_pinned(hip, frame->capacity);
         frame->device = ir_hip_alloc(hip, frame->capacity);
         if (!frame->host || !frame->device)
            ir_reject("frame upload allocation");
      }
      if (frame->scratch_capacity < frame->scratch_bytes) {
         ir_hip_free(hip, frame->scratch);
         frame->scratch_capacity = frame->scratch_bytes;
         frame->scratch = ir_hip_alloc(hip, frame->scratch_capacity);
         if (!frame->scratch)
            ir_reject("frame scratch allocation");
      }
      memcpy(frame->host, frame->upload.data, frame->upload.size);
      util_dynarray_foreach(&frame->relocations, struct ir_relocation, rel) {
         void *ptr = (uint8_t *)frame->device + rel->target;
         memcpy((uint8_t *)frame->host + rel->offset, &ptr, sizeof(ptr));
      }
      if (!ir_hip_copy_h2d_async(hip, frame->device, frame->host, frame->upload.size))
         ir_reject("frame upload");
      void *error = frame->device;
      util_dynarray_foreach(&epochs, struct ir_epoch, epoch) {
         if (epoch->clear) {
            void *records = (uint8_t *)frame->device + epoch->clear->clear.offset;
            if (!ir_hip_clear_batch(hip, records, &epoch->clear->clear.batch))
               ir_reject("clear submission");
            continue;
         }
         void *commands = (uint8_t *)frame->device + epoch->commands;
         void *vertex_work = (uint8_t *)frame->device + epoch->vertex_work;
         void *setup_work = (uint8_t *)frame->device + epoch->setup_work;
         void *primitives = (uint8_t *)frame->scratch + epoch->primitive_offset;
         void *vs_args[] = {&frame->device, &frame->scratch, &commands, &vertex_work, &error};
         void *setup_args[] = {&frame->device, &frame->scratch, &commands, &setup_work,
                               &primitives, &error};
         if (epoch->vertex_groups && !ir_hip_launch(frame->module, "ir_vertex_kernel",
               epoch->vertex_groups, 1, 1, 256, 1, 1, 0, vs_args))
            ir_reject("epoch vertex submission");
         if (!ir_hip_launch(frame->module, "ir_setup_kernel",
               epoch->setup_groups, 1, 1, 256, 1, 1, 0, setup_args))
            ir_reject("epoch setup submission");
         struct ir_bins bins = epoch->bins;
         bins.bounds = (void *)((uint8_t *)frame->scratch + epoch->bin_offsets[0]);
         bins.counts = (void *)((uint8_t *)frame->scratch + epoch->bin_offsets[1]);
         bins.offsets = (void *)((uint8_t *)frame->scratch + epoch->bin_offsets[2]);
         bins.tiles = (void *)((uint8_t *)frame->scratch + epoch->bin_offsets[3]);
         bins.coarse = (void *)((uint8_t *)frame->scratch + epoch->bin_offsets[4]);
         bins.fine = (void *)((uint8_t *)frame->scratch + epoch->bin_offsets[5]);
         bins.scan = (void *)((uint8_t *)frame->scratch + epoch->bin_offsets[6]);
         struct ir_draw *target = epoch->target;
         for (unsigned first = 0; first < epoch->primitives;) {
            bins.first = first;
            bins.count = MIN2(epoch->primitives - first, IR_BIN_BATCH);
            bins.chunks = DIV_ROUND_UP(bins.count, IR_BIN_CHUNK);
            ir_bins_build(frame->module, &bins, primitives, commands, error, &target->state);
            void *fs_args[] = {&frame->device, &frame->scratch, &commands, &primitives,
                              &bins, &target->color, &target->depth, &target->state, &error};
            if (!ir_hip_launch(frame->module, "ir_raster_kernel", bins.tiles_x,
                              bins.tiles_y, 1, 256, 1, 1, 0, fs_args))
               ir_reject("epoch raster submission");
            first += bins.count;
         }
      }
      if (!ir_hip_copy_d2h_async(hip, frame->host, error, sizeof(uint32_t)))
         ir_reject("frame status submission");
   }
   util_dynarray_fini(&variants);
   util_dynarray_fini(&epochs);
   struct pipe_fence_handle *f = CALLOC_STRUCT(pipe_fence_handle);
   if (!f)
      ir_reject("fence allocation");
   pipe_reference_init(&f->reference, 1);
   f->event = ir_hip_event_record(hip);
   if (!f->event)
      ir_reject("frame event submission");
   if (pending) {
      ir_fence_reference(pipe->screen, &frame->fence, f);
      ctx->current_frame = (ctx->current_frame + 1) % ARRAY_SIZE(ctx->frames);
   }
   if (fence)
      ir_fence_reference(pipe->screen, fence, f);
   ir_fence_reference(pipe->screen, &f, NULL);
}

static void
ir_flush(struct pipe_context *pipe, struct pipe_fence_handle **fence,
         unsigned flags)
{
   struct ir_screen *screen = ir_screen(pipe->screen);
   simple_mtx_lock(screen->submit_mutex);
   ir_submit(ir_context(pipe), fence);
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

static void
ir_record_clear(struct pipe_context *pipe, struct pipe_resource *pres,
                unsigned level, const struct pipe_box *box,
                const void *value, const void *mask)
{
   if (!pres || box->width <= 0 || box->height <= 0 || box->depth <= 0)
      return;
   struct ir_screen *screen = ir_screen(pipe->screen);
   simple_mtx_lock(screen->submit_mutex);
   struct ir_frame *frame = ir_recording_frame(ir_context(pipe));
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
         .depth = 1,
      };

      if (!(buffers & (PIPE_CLEAR_COLOR0 << i)) || !surf->texture)
         continue;

      /* Per-channel write mask, as all-ones/all-zeros in the packed format. */
      for (unsigned c = 0; c < 4; c++)
         selected.f[c] = (color_mask >> (4 * i + c)) & 1 ? 1.0f : 0.0f;
      util_pack_color_union(surf->format, &packed, color);
      util_pack_color_union(surf->format, &mask, &selected);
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
         .depth = 1,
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

static void
ir_resource_copy_region(struct pipe_context *pipe, struct pipe_resource *dst,
                        unsigned dst_level, unsigned dstx, unsigned dsty,
                        unsigned dstz, struct pipe_resource *src,
                        unsigned src_level, const struct pipe_box *src_box)
{
   struct ir_resource *dres = ir_resource(dst);
   struct ir_resource *sres = ir_resource(src);
   unsigned bpp = ir_bytes_per_element(src);

   if (src->nr_samples > 1 || dst->nr_samples > 1)
      ir_reject("multisample resource_copy_region");

   struct ir_screen *screen = ir_screen(pipe->screen);
   simple_mtx_lock(screen->submit_mutex);
   ir_submit_users(screen, dst, src);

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
                                    src_box->width * bpp))
            ir_reject("device copy");
      }
   }
   simple_mtx_unlock(screen->submit_mutex);
}

static bool
ir_blit_color_format(enum pipe_format format)
{
   return format == PIPE_FORMAT_R8G8B8A8_UNORM ||
          format == PIPE_FORMAT_R8G8B8X8_UNORM ||
          format == PIPE_FORMAT_B8G8R8A8_UNORM ||
          format == PIPE_FORMAT_B8G8R8X8_UNORM ||
          format == PIPE_FORMAT_B5G6R5_UNORM ||
          format == PIPE_FORMAT_B4G4R4A4_UNORM ||
          format == PIPE_FORMAT_B5G5R5A1_UNORM;
}

static void
ir_blit(struct pipe_context *pipe, const struct pipe_blit_info *info)
{
   struct ir_context *ctx = ir_context(pipe);
   unsigned src_samples = MAX2(info->src.resource->nr_samples, 1);
   unsigned dst_samples = MAX2(info->dst.resource->nr_samples, 1);
   if (src_samples == 1 && dst_samples == 1 &&
       util_try_blit_via_copy_region(pipe, info, false))
      return;

   bool color = !(info->mask & ~PIPE_MASK_RGBA) &&
      ir_blit_color_format(info->src.format) &&
      ir_blit_color_format(info->dst.format);
   bool depth = info->mask == PIPE_MASK_Z &&
      util_format_has_depth(util_format_description(info->src.format)) &&
      util_format_has_depth(util_format_description(info->dst.format)) &&
      info->filter == PIPE_TEX_FILTER_NEAREST;
   if ((!color && !depth) ||
       (src_samples != 1 && src_samples != 4) ||
       (dst_samples != 1 && dst_samples != 4) ||
       (src_samples > 1 && (info->src.resource->target != PIPE_TEXTURE_2D || info->src.level)) ||
       (dst_samples > 1 && (info->dst.resource->target != PIPE_TEXTURE_2D || info->dst.level)) ||
       (info->src.resource->target != PIPE_TEXTURE_2D &&
        info->src.resource->target != PIPE_TEXTURE_RECT &&
        info->src.resource->target != PIPE_TEXTURE_CUBE) ||
       (info->dst.resource->target != PIPE_TEXTURE_2D &&
        info->dst.resource->target != PIPE_TEXTURE_RECT &&
        info->dst.resource->target != PIPE_TEXTURE_CUBE) ||
       info->src.box.depth != 1 || info->dst.box.depth != 1 ||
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
   util_blitter_save_rasterizer(ctx->blitter, &rasterizer);
   util_blitter_save_fragment_shader(ctx->blitter, ctx->fs);
   util_blitter_save_blend(ctx->blitter, &blend);
   util_blitter_save_depth_stencil_alpha(ctx->blitter, &dsa);
   util_blitter_save_stencil_ref(ctx->blitter, &ctx->stencil_ref);
   util_blitter_save_viewport(ctx->blitter, &ctx->viewport);
   util_blitter_save_scissor(ctx->blitter, &ctx->scissor);
   util_blitter_save_sample_mask(ctx->blitter, ctx->sample_mask, 0);
   util_blitter_save_framebuffer(ctx->blitter, &ctx->fb);
   util_blitter_save_fragment_sampler_states(ctx->blitter, IR_MAX_SAMPLERS,
                                             sampler_states);
   util_blitter_save_fragment_sampler_views(ctx->blitter, IR_MAX_SAMPLERS,
                                            ctx->views[IR_STAGE_FRAGMENT]);
   util_blitter_blit(ctx->blitter, info, NULL);
}

/* No query objects are implemented; blitter still brackets internal draws. */
static void
ir_set_active_query_state(struct pipe_context *pipe, bool enable)
{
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
   static const float positions[4][2] = {
      {.375f, .125f}, {.875f, .375f}, {.125f, .625f}, {.625f, .875f},
   };
   if (sample_count == 4 && sample_index < 4) {
      out_value[0] = positions[sample_index][0];
      out_value[1] = positions[sample_index][1];
   } else {
      out_value[0] = out_value[1] = .5f;
   }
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
   /* Only viewport 0 exists (caps.max_viewports == 1). */
   if (start_slot == 0 && num_viewports > 0)
      ir_context(pipe)->viewport = viewport[0];
}

static void
ir_set_scissor_states(struct pipe_context *pipe, unsigned start_slot,
                      unsigned num_scissors,
                      const struct pipe_scissor_state *scissor)
{
   if (start_slot == 0 && num_scissors > 0)
      ir_context(pipe)->scissor = scissor[0];
}

static void
ir_set_constant_buffer(struct pipe_context *pipe, mesa_shader_stage shader,
                       unsigned index, const struct pipe_constant_buffer *buf)
{
   struct ir_context *ctx = ir_context(pipe);

   if (index >= IR_MAX_CONST_BUFFERS ||
       (shader != MESA_SHADER_VERTEX && shader != MESA_SHADER_FRAGMENT))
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
   shader->refs = 1;

   /* Vertex elements map to inputs by index unless the NIR says otherwise. */
   for (unsigned i = 0; i < IR_MAX_SLOTS; i++)
      shader->input_slot[i] = i;

   nir_foreach_shader_in_variable(var, shader->nir) {
      unsigned slot = var->data.location;
      unsigned driver = var->data.driver_location;

      unsigned count = glsl_count_attribute_slots(var->type, false);
      if (slot >= IR_MAX_SLOTS || count > IR_MAX_SLOTS - slot ||
          driver >= IR_MAX_SLOTS || count > IR_MAX_SLOTS - driver)
         ir_reject("shader input slot range");
      for (unsigned i = 0; i < count; i++) {
         shader->input_slot[driver + i] = slot + i;
         shader->inputs |= UINT64_C(1) << (slot + i);
      }
   }

   return shader;
}

static void
ir_shader_release(struct ir_shader *shader)
{
   if (--shader->refs)
      return;
   ralloc_free(shader->nir);
   free(shader->source);
   FREE(shader);
}

static void
ir_program_release(struct ir_program *program)
{
   if (--program->refs)
      return;
   ir_shader_release(program->vs);
   ir_shader_release(program->fs);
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
      if (program->vs == shader || program->fs == shader) {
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
   ir_shader_release(shader);
   simple_mtx_unlock(screen->submit_mutex);
}

static void
ir_bind_vs_state(struct pipe_context *pipe, void *state)
{
   ir_context(pipe)->vs = state;
}

static void
ir_bind_fs_state(struct pipe_context *pipe, void *state)
{
   ir_context(pipe)->fs = state;
}

/* Emit the HIP source of a shader once and cache it on the shader. */
static void
ir_shader_emit(struct ir_shader *shader, const char *name, const char *label,
               const char *reject)
{
   char *error = NULL;

   if (shader->source)
      return;

   shader->source = ir_nir_emit(shader->nir, name, &shader->resources, &error);
   if (!shader->source) {
      fprintf(stderr, "instinct %s: %s\n", label,
              error ? error : "out of memory");
      free(error);
      ir_reject(reject);
   }
   unsigned char digest[BLAKE3_OUT_LEN];
   char hex[BLAKE3_HEX_LEN];
   _mesa_blake3_compute(shader->source, strlen(shader->source), digest);
   _mesa_blake3_format(hex, digest);
   snprintf(shader->name, sizeof(shader->name), "%s_%s", name, hex);
   free(shader->source);
   shader->source = ir_nir_emit(shader->nir, shader->name, &shader->resources, &error);
   if (!shader->source)
      ir_reject("named shader emission");

}

/* Find or build the module for the currently bound shader pair. */
static struct ir_program *
ir_get_program(struct ir_context *ctx)
{
   struct ir_program *program;

   if (!ctx->vs || !ctx->fs)
      ir_reject("draw without shaders");

   for (program = ctx->programs; program; program = program->next) {
      if (program->vs == ctx->vs && program->fs == ctx->fs)
         return program;
   }

   ir_shader_emit(ctx->vs, "ir_vs", "VS", "vertex shader compilation");
   ir_shader_emit(ctx->fs, "ir_fs", "FS", "fragment shader compilation");
   program = CALLOC_STRUCT(ir_program);
   if (!program)
      ir_reject("program allocation");

   program->refs = 1;
   ctx->vs->refs++;
   ctx->fs->refs++;
   program->vs = ctx->vs;
   program->fs = ctx->fs;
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
   return mode <= MESA_PRIM_POLYGON;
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

/* Indices address dense fetched vertices, even for an indexed API draw. */
static void
ir_build_triangles(unsigned mode, unsigned count, unsigned num_triangles,
                   bool flatshade_first, uint32_t *indices)
{
   static util_once_flag once = UTIL_ONCE_FLAG_INIT;
   enum mesa_prim out_prim;
   unsigned index_size, out_count;
   unsigned pv = flatshade_first ? PV_FIRST : PV_LAST;
   u_generate_func generate;

   /* Mesa's generated index tables have process-wide initialization. */
   util_call_once(&once, u_index_init);
   u_trim_pipe_prim(mode, &count);
   unsigned output_mode = mode < MESA_PRIM_TRIANGLES ?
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
      return true;
   default:
      return false;
   }
}

static void
ir_fill_raster_state(struct ir_context *ctx, struct ir_raster_state *state,
                     void **color, void **depth)
{
   const struct pipe_rasterizer_state *rast = &ctx->rasterizer;
   uint64_t inputs = ctx->fs->inputs;

   memset(state, 0, sizeof(*state));
   *color = NULL;
   *depth = NULL;

   state->sample_count = util_framebuffer_get_num_samples(&ctx->fb);
   state->sample_mask = ctx->sample_mask;
   state->multisample = rast->multisample;
   state->alpha_to_coverage = ctx->blend.alpha_to_coverage;
   state->alpha_to_one = ctx->blend.alpha_to_one;
   state->width = ctx->fb.width;
   state->height = ctx->fb.height;
   state->position_slot = VARYING_SLOT_POS;
   state->color_slot =
      (ctx->fs->nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DATA0)) ?
      FRAG_RESULT_DATA0 : FRAG_RESULT_COLOR;

   memcpy(state->viewport_scale, ctx->viewport.scale, sizeof(state->viewport_scale));
   memcpy(state->viewport_translate, ctx->viewport.translate,
          sizeof(state->viewport_translate));

   const struct pipe_rt_blend_state *blend = &ctx->blend.rt[0];
   state->color_mask = blend->colormask;
   state->logicop_enable = ctx->blend.logicop_enable;
   state->logicop_func = ctx->blend.logicop_func;
   if (state->logicop_enable && state->logicop_func > PIPE_LOGICOP_SET)
      ir_reject("logic operation");
   state->blend_enable = blend->blend_enable && !state->logicop_enable;
   if (state->blend_enable) {
      state->blend_func[0] = blend->rgb_func;
      state->blend_func[1] = blend->alpha_func;
      state->blend_src[0] = blend->rgb_src_factor;
      state->blend_src[1] = blend->alpha_src_factor;
      state->blend_dst[0] = blend->rgb_dst_factor;
      state->blend_dst[1] = blend->alpha_dst_factor;
      for (unsigned i = 0; i < 2; i++) {
         if (state->blend_func[i] > PIPE_BLEND_MAX)
            ir_reject("blend equation");
         if (state->blend_func[i] == PIPE_BLEND_MIN ||
             state->blend_func[i] == PIPE_BLEND_MAX) {
            /* Factors are ignored by MIN/MAX, including dual-source factors. */
            state->blend_src[i] = state->blend_dst[i] = PIPE_BLENDFACTOR_ONE;
         } else if (!ir_blend_factor_supported(state->blend_src[i]) ||
                    !ir_blend_factor_supported(state->blend_dst[i])) {
            ir_reject("blend factor");
         }
      }
      for (unsigned i = 0; i < 4; i++)
         state->blend_color[i] = CLAMP(ctx->blend_color.color[i], 0.0f, 1.0f);
   }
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
   if (ctx->fs->nir->info.fs.early_fragment_tests ||
       ctx->fs->nir->info.fs.early_and_late_fragment_tests)
      ir_reject("explicit early fragment tests");
   if (ctx->fs->nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH))
      state->depth_output = FRAG_RESULT_DEPTH + 1;

   state->cull_face = rast->cull_face;
   /* Gallium defines winding in Y-down coordinates; our edge sign is Y-up. */
   state->front_ccw = !rast->front_ccw;
   state->face_slot = VARYING_SLOT_FACE;
   state->point_quad = rast->point_quad_rasterization;
   state->point_bottom_edge = rast->bottom_edge_rule;
   state->sprite_upper_left = rast->sprite_coord_mode == PIPE_SPRITE_COORD_UPPER_LEFT;
   if (rast->point_size_per_vertex &&
       (ctx->vs->nir->info.outputs_written & VARYING_BIT_PSIZ))
      state->point_size_slot = VARYING_SLOT_PSIZ + 1;
   if (state->point_quad) {
      for (unsigned slot = 0; slot < IR_MAX_SLOTS; slot++) {
         if ((slot >= VARYING_SLOT_TEX0 && slot <= VARYING_SLOT_TEX7) ||
             slot == VARYING_SLOT_PNTC || slot >= VARYING_SLOT_VAR0) {
            unsigned index = tgsi_get_generic_gl_varying_index(slot, false);
            if (index < 16 && (rast->sprite_coord_enable & (1u << index)))
               state->sprite_inputs[slot / 32] |= 1u << (slot % 32);
         }
      }
      state->sprite_inputs[VARYING_SLOT_PNTC / 32] |=
         1u << (VARYING_SLOT_PNTC % 32);
   }
   state->flatshade_first = rast->flatshade_first;
   state->clip_halfz = rast->clip_halfz;

   state->scissor_enable = rast->scissor;
   state->scissor_minx = ctx->scissor.minx;
   state->scissor_miny = ctx->scissor.miny;
   state->scissor_maxx = ctx->scissor.maxx;
   state->scissor_maxy = ctx->scissor.maxy;

   state->needs_quads = ctx->fs->resources.needs_quads;
   state->active_inputs[0] = (uint32_t)inputs;
   state->active_inputs[1] = inputs >> 32;
   nir_foreach_shader_in_variable(var, ctx->fs->nir) {
      unsigned count = glsl_count_attribute_slots(var->type, false);
      for (unsigned i = 0; i < count; i++) {
         unsigned slot = var->data.location + i;
         state->interpolation[slot] = ir_input_interp(rast, var);
         if (var->data.centroid)
            state->centroid_inputs[slot / 32] |= 1u << (slot % 32);
      }
   }

   if (ctx->fb.nr_cbufs && ctx->fb.cbufs[0].texture) {
      struct pipe_surface *surf = &ctx->fb.cbufs[0];
      struct ir_resource *res = ir_resource(surf->texture);

      switch (surf->format) {
      case PIPE_FORMAT_R8G8B8A8_UNORM:
         state->color_format = IR_COLOR_RGBA8;
         break;
      case PIPE_FORMAT_B8G8R8A8_UNORM:
         state->color_format = IR_COLOR_BGRA8;
         break;
      case PIPE_FORMAT_R8G8B8X8_UNORM:
         state->color_format = IR_COLOR_RGBX8;
         break;
      case PIPE_FORMAT_B8G8R8X8_UNORM:
         state->color_format = IR_COLOR_BGRX8;
         break;
      case PIPE_FORMAT_B5G6R5_UNORM:
         state->color_format = IR_COLOR_B5G6R5;
         break;
      case PIPE_FORMAT_B4G4R4A4_UNORM:
         state->color_format = IR_COLOR_B4G4R4A4;
         break;
      case PIPE_FORMAT_B5G5R5A1_UNORM:
         state->color_format = IR_COLOR_B5G5R5A1;
         break;
      default:
         ir_reject("draw color format");
      }

      *color = (uint8_t *)res->device +
               ir_resource_offset(res, surf->level, 0, 0, surf->first_layer);
      state->color_stride = res->stride[surf->level];
      state->alpha_unorm8 =
         util_format_is_rgba8_variant(util_format_description(surf->format));
   }

   if (ctx->fb.zsbuf.texture) {
      struct pipe_surface *surf = &ctx->fb.zsbuf;
      struct ir_resource *res = ir_resource(surf->texture);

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

   if (rast->offset_tri) {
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

static unsigned
ir_record_shader_resources(struct ir_context *ctx, struct ir_frame *frame, unsigned stage,
                            const struct ir_shader *shader, unsigned *needs_quads)
{
   struct ir_shader_resources resources = {0};

   if (!shader->resources.textures && !shader->resources.samplers)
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
   if (resources.needs_texture_gradients & shader->resources.divergent_implicit_samplers)
      ir_reject("implicit texture derivatives in control flow");
   *needs_quads |= resources.needs_texture_gradients;
   unsigned offset = ir_frame_alloc(frame, &resources, sizeof(resources));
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
         state.index_bytes = res->size;
      }
   }
   for (unsigned a = 0; a < state.num_elements; a++) {
      const struct pipe_vertex_element *src = &ctx->elements->element[a];
      struct ir_vertex_element *dst = &state.elements[a];
      if (src->vertex_buffer_index >= ctx->num_vb ||
          ctx->vs->input_slot[a] >= IR_MAX_SLOTS ||
          !ir_vertex_format_supported(src->src_format))
         ir_reject("vertex input format or binding");
      const struct pipe_vertex_buffer *vb = &ctx->vb[src->vertex_buffer_index];
      if (vb->is_user_buffer || !vb->buffer.resource)
         ir_reject("unstaged user vertex buffer");
      ir_frame_reference(frame, vb->buffer.resource);
      const struct ir_resource *res = ir_resource(vb->buffer.resource);
      size_t offset = (size_t)vb->buffer_offset + src->src_offset;
      if (offset > res->size)
         ir_reject("vertex input offset");
      dst->address = (uintptr_t)res->device + offset;
      dst->size = res->size - offset;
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
               unsigned num_triangles)
{
   struct ir_frame *frame = ir_recording_frame(ctx);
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
   d->read_start = util_dynarray_num_elements(&frame->resources, struct pipe_resource *);
   d->indices = ir_frame_alloc(frame, NULL, (size_t)num_triangles * 3 * sizeof(uint32_t));
   ir_build_triangles(info->mode, range->count, num_triangles,
                      ctx->rasterizer.flatshade_first,
                      (uint32_t *)((uint8_t *)frame->upload.data + d->indices));
   d->vertex_state = ir_record_vertex_state(ctx, frame, info, range);
   unsigned needs_quads = 0;
   for (unsigned s = 0; s < IR_NUM_STAGES; s++) {
      const void *table[IR_MAX_CONST_BUFFERS] = {0};
      unsigned offsets[IR_MAX_CONST_BUFFERS] = {0};
      for (unsigned i = 0; i < IR_MAX_CONST_BUFFERS; i++) {
         const struct pipe_constant_buffer *cb = &ctx->cb[s][i];
         if (cb->buffer) {
            ir_frame_reference(frame, cb->buffer);
            table[i] = (uint8_t *)ir_resource(cb->buffer)->device + cb->buffer_offset;
         } else if (cb->user_buffer && cb->buffer_size) {
            offsets[i] = ir_frame_alloc(frame, cb->user_buffer, cb->buffer_size);
         }
      }
      d->ubos[s] = ir_frame_alloc(frame, table, sizeof(table));
      for (unsigned i = 0; i < IR_MAX_CONST_BUFFERS; i++) {
         if (offsets[i])
            ir_frame_relocate(frame, d->ubos[s] + i * sizeof(void *), offsets[i]);
      }
      d->resources[s] = ir_record_shader_resources(ctx, frame, s,
         s == IR_STAGE_VERTEX ? ctx->vs : ctx->fs, &needs_quads);
   }
   d->read_end = util_dynarray_num_elements(&frame->resources, struct pipe_resource *);
   d->color_resource = ctx->fb.nr_cbufs ? ctx->fb.cbufs[0].texture : NULL;
   d->depth_resource = ctx->fb.zsbuf.texture;
   ir_fill_raster_state(ctx, &d->state, &d->color, &d->depth);
   d->state.needs_quads |= needs_quads;
   d->state.vertex_count = range->count;
   d->state.triangle_count = num_triangles;
   d->state.primitive_kind = info->mode == MESA_PRIM_POINTS ? IR_PRIMITIVE_POINT :
      info->mode < MESA_PRIM_TRIANGLES ? IR_PRIMITIVE_LINE : IR_PRIMITIVE_TRIANGLE;
   d->state.point_line_tri_clip = ctx->rasterizer.point_line_tri_clip;
   d->state.primitive_size = d->state.primitive_kind == IR_PRIMITIVE_LINE ?
      ctx->rasterizer.line_width :
      ctx->rasterizer.point_size_per_vertex ? 1.0f : ctx->rasterizer.point_size;
   if (d->state.primitive_kind != IR_PRIMITIVE_TRIANGLE &&
       (!isfinite(d->state.primitive_size) || d->state.primitive_size < 1.0f ||
        d->state.primitive_size > 8.0f))
      ir_reject("primitive size outside supported range");
   if (d->state.primitive_kind == IR_PRIMITIVE_LINE &&
       (ctx->rasterizer.line_smooth ||
        ctx->rasterizer.line_stipple_enable ||
        (ctx->rasterizer.line_rectangular && !ctx->rasterizer.multisample) ||
        ctx->rasterizer.line_last_pixel))
      ir_reject("non-aliased line state");
   if (d->state.primitive_kind == IR_PRIMITIVE_POINT &&
       ctx->rasterizer.point_smooth)
      ir_reject("smooth point state");
   for (unsigned i = 0; i < ctx->fb.nr_cbufs; i++)
      ir_frame_reference(frame, ctx->fb.cbufs[i].texture);
   ir_frame_reference(frame, ctx->fb.zsbuf.texture);

}

static void
ir_draw_vbo(struct pipe_context *pipe, const struct pipe_draw_info *info,
            unsigned drawid_offset,
            const struct pipe_draw_indirect_info *indirect,
            const struct pipe_draw_start_count_bias *draws,
            unsigned num_draws)
{
   struct ir_context *ctx = ir_context(pipe);
   struct ir_program *program;

   if (indirect || info->primitive_restart)
      ir_reject("indirect/restart draw");
   if (!ctx->elements)
      ir_reject("missing vertex elements");
   if (ctx->blend.advanced_blend_func && !ctx->blend.logicop_enable)
      ir_reject("advanced blend draw state");
   if (ctx->dsa.depth_bounds_test)
      ir_reject("depth bounds test");

   if (!ctx->fb.width || !ctx->fb.height)
      return;

   struct ir_screen *screen = ir_screen(pipe->screen);
   simple_mtx_lock(screen->submit_mutex);
   program = ir_get_program(ctx);

   for (unsigned i = 0; i < num_draws; i++) {
      unsigned num_triangles;

      if (!draws[i].count || !info->instance_count)
         continue;
      if (!ir_prim_is_supported(info->mode))
         ir_reject("unsupported primitive topology");

      /* Too few vertices for one primitive draws nothing. */
      num_triangles = ir_triangle_count(info->mode, draws[i].count);
      if (!num_triangles)
         continue;

      ir_record_draw(ctx, program, info, &draws[i], num_triangles);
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
   if (!ir_hip_synchronize(screen->hip))
      ir_reject("context completion");
   ir_check_completed(screen);
   struct ir_context **link = &*ir_context_list(screen);
   while (*link != ctx)
      link = &(*link)->next;
   *link = ctx->next;
   simple_mtx_unlock(screen->submit_mutex);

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
   struct ir_context *ctx = CALLOC_STRUCT(ir_context);
   struct pipe_context *pipe;

   if (!ctx)
      return NULL;

   ctx->sample_mask = ~0u;
   pipe = &ctx->base;
   pipe->screen = pscreen;
   pipe->priv = priv;
   pipe->destroy = ir_context_destroy;
   pipe->get_device_reset_status = ir_get_device_reset_status;

   pipe->flush = ir_flush;
   pipe->memory_barrier = ir_memory_barrier;
   pipe->draw_vbo = ir_draw_vbo;

   pipe->clear = ir_clear;
   pipe->clear_render_target = ir_clear_render_target;
   pipe->clear_depth_stencil = ir_clear_depth_stencil;

   pipe->buffer_map = ir_transfer_map;
   pipe->texture_map = ir_transfer_map;
   pipe->buffer_unmap = ir_transfer_unmap;
   pipe->texture_unmap = ir_transfer_unmap;
   pipe->buffer_subdata = u_default_buffer_subdata;
   pipe->texture_subdata = u_default_texture_subdata;
   pipe->transfer_flush_region = ir_transfer_flush_region;
   pipe->resource_release = u_default_resource_release;
   pipe->resource_copy_region = ir_resource_copy_region;
   pipe->blit = ir_blit;
   pipe->set_active_query_state = ir_set_active_query_state;

   pipe->set_framebuffer_state = ir_set_framebuffer_state;
   pipe->set_viewport_states = ir_set_viewport_states;
   pipe->set_scissor_states = ir_set_scissor_states;
   pipe->set_constant_buffer = ir_set_constant_buffer;
   pipe->set_vertex_buffers = ir_set_vertex_buffers;
   pipe->set_blend_color = ir_set_blend_color;
   pipe->set_stencil_ref = ir_set_stencil_ref;
   pipe->set_sample_mask = ir_set_sample_mask;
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

   pipe->create_vs_state = ir_create_shader_state;
   pipe->bind_vs_state = ir_bind_vs_state;
   pipe->delete_vs_state = ir_delete_shader_state;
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

static const nir_shader_compiler_options ir_nir_options = {
   .lower_uniforms_to_ubo = true,
};

struct pipe_screen *
instinct_create_screen(struct sw_winsys *winsys)
{
   struct ir_screen *screen = CALLOC_STRUCT(ir_screen);
   struct pipe_screen *pscreen;
   struct pipe_caps *caps;

   if (!screen)
      return NULL;

   screen->hip = ir_hip_create();
   if (!screen->hip) {
      FREE(screen);
      return NULL;
   }

   screen->submit_mutex = ir_hip_submission_mutex(screen->hip);
   pscreen = &screen->base;
   pscreen->destroy = ir_screen_destroy;
   pscreen->get_name = ir_get_name;
   pscreen->get_vendor = ir_get_vendor;
   pscreen->get_device_vendor = ir_get_device_vendor;
   pscreen->get_screen_fd = ir_get_screen_fd;
   pscreen->get_timestamp = u_default_get_timestamp;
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
   caps->device_reset_status_query = true;
   caps->memobj = ir_hip_memory_supported(screen->hip);
   caps->linear_image_pitch_alignment = 64;
   caps->linear_image_base_address_alignment = 64;
   caps->user_vertex_buffers = false;
   caps->clear_scissored = true;
   caps->clear_masked = true;
   caps->blend_equation_separate = true;
   caps->max_render_targets = 1;
   caps->mixed_framebuffer_sizes = true;
   caps->mixed_color_depth_bits = true;
   caps->texture_transfer_modes = 0;
   caps->buffer_map_persistent_coherent = false;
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
   caps->texture_float_linear = true;
   caps->texture_half_float_linear = true;
   caps->clip_halfz = true;
   caps->max_texture_2d_size = 4096;
   caps->max_texture_3d_levels = 9;
   caps->max_texture_cube_levels = 13;
   caps->max_texture_array_layers = 2048;
   caps->max_viewports = 1;
   caps->fs_coord_origin_upper_left = true;
   caps->fs_coord_pixel_center_half_integer = true;
   caps->glsl_feature_level = 120;
   caps->glsl_feature_level_compatibility = 120;
   caps->supported_prim_modes = BITFIELD_BIT(MESA_PRIM_POINTS) |
                                BITFIELD_BIT(MESA_PRIM_LINES) |
                                BITFIELD_BIT(MESA_PRIM_LINE_STRIP) |
                                BITFIELD_BIT(MESA_PRIM_LINE_LOOP) |
                                BITFIELD_BIT(MESA_PRIM_TRIANGLES) |
                                BITFIELD_BIT(MESA_PRIM_TRIANGLE_STRIP) |
                                BITFIELD_BIT(MESA_PRIM_TRIANGLE_FAN) |
                                BITFIELD_BIT(MESA_PRIM_QUADS) |
                                BITFIELD_BIT(MESA_PRIM_QUAD_STRIP) |
                                BITFIELD_BIT(MESA_PRIM_POLYGON);
   caps->supported_prim_modes_with_restart = 0;
   caps->quads_follow_provoking_vertex_convention = true;
   caps->dithering = false;
   caps->max_line_width = 8;
   caps->min_line_width = 1;
   caps->max_point_size = 8;
   caps->min_point_size = 1;

   for (unsigned s = 0; s < IR_NUM_STAGES; s++) {
      mesa_shader_stage stage =
         s == IR_STAGE_FRAGMENT ? MESA_SHADER_FRAGMENT : MESA_SHADER_VERTEX;
      struct pipe_shader_caps *scaps =
         (struct pipe_shader_caps *)&pscreen->shader_caps[stage];

      pscreen->nir_options[stage] = &ir_nir_options;
      scaps->integers = true;
      scaps->max_instructions = 16384;
      scaps->max_alu_instructions = 16384;
      scaps->max_inputs = 16;
      scaps->max_outputs = 16;
      scaps->max_temps = 256;
      scaps->max_const_buffer0_size = 65536;
      scaps->max_const_buffers = 1;
      scaps->max_texture_samplers = 16;
      scaps->max_sampler_views = 16;
      scaps->supported_irs = 1 << PIPE_SHADER_IR_NIR;
   }

   fprintf(stderr, "instinct: experimental HIP backend; "
                   "unsupported rendering fails explicitly\n");
   return pscreen;
}
