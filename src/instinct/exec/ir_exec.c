/* SPDX-License-Identifier: MIT */
#include "ir_hip.h"
#include "ir_target.h"
#include "ir_debug.h"
#include "util/log.h"
#include "util/hash_table.h"
#include "util/ralloc.h"
#undef MESA_LOG_TAG
#define MESA_LOG_TAG "instinct"
#include "ir_nir.h"
#include "ir_generic.h"
#include "ir_generic_header.h"
#include "poly/prim.h"
#include "ir_raster.h"
#include "ir_raster_header.h"
#include "ir_state_header.h"
#include "ir_raster_source.h"
#include "ir_fragment_source.h"
#include "ir_setup_source.h"
#include "ir_epoch.h"
#include "ir_epoch_header.h"
#include "ir_wave_source.h"
#include "ir_bin.h"
#include "ir_bin_header.h"
#include "ir_bin_source.h"
#include "ir_texture.h"
#include "ir_texture_header.h"
#include "ir_texture_source.h"
#include "ir_bptc_source.h"
#include "ir_bc_source.h"
#include "ir_memory_source.h"
#include "ir_format_source.h"
#include "ir_vertex.h"
#include "ir_vertex_header.h"
#include "ir_vertex_source.h"
#include "ir_cull.h"
#include "ir_cull_header.h"
#include "ir_cull_source.h"
#include "ir_device_draw_source.h"
#include "ir_geometry_source.h"
#include "ir_poly_tess_source.h"
#include "ir_poly_header.h"
#include "ir_tess_source.h"
#include "poly/geometry.h"
#include "poly/tessellator.h"
#include "poly/nir/poly_nir.h"
#include "ir_exec_private.h"
#include "compiler/nir/nir.h"
#include "util/os_time.h"
#include <limits.h>
#include <math.h>
#include "util/u_debug.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "util/format/u_format.h"

uint32_t
ir_format_from_pipe(enum pipe_format format)
{
   const struct util_format_description *desc = util_format_description(format);
   if (!desc || desc->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       desc->colorspace != UTIL_FORMAT_COLORSPACE_RGB ||
       !desc->nr_channels || desc->nr_channels > 4)
      return UINT32_MAX;
   const struct util_format_channel_description *ch = &desc->channel[0];
   if ((ch->size != 8 && ch->size != 16 && ch->size != 32) ||
       desc->block.bits != ch->size * desc->nr_channels)
      return UINT32_MAX;
   unsigned type;
   if (ch->type == UTIL_FORMAT_TYPE_FLOAT && ch->size >= 16)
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
      return UINT32_MAX;
   for (unsigned i = 0; i < desc->nr_channels; i++) {
      const struct util_format_channel_description *c = &desc->channel[i];
      if (c->size != ch->size || c->type != ch->type || c->shift != i * ch->size ||
          c->pure_integer != ch->pure_integer || c->normalized != ch->normalized)
         return UINT32_MAX;
   }
   return IR_TEXTURE_BUFFER | type | (desc->nr_channels << 4) | (ch->size / 8);
}

#define IR_RASTER_TILE_LDS_BYTES (48 * 1024)
#define IR_EXEC_BLOCK_THREADS 256
#define IR_CULL_MIN_VERTICES 65536
#define IR_CULL_CLASSIFY_TRIANGLES 65536
#define IR_EXEC_SCRATCH_ALIGN 256
#define IR_TESS_ARENA_POINTS 8192

static NORETURN void ir_reject(const char *what)
{
   mesa_loge("%s is not implemented\n", what);
   abort();
}

static bool
ir_submission_fail(struct ir_exec_device *device, const char *message)
{
   if (!atomic_exchange_explicit(&device->submission_failure_reported, true,
                                 memory_order_relaxed))
      mesa_loge("submission failed: %s\n", message);
   return false;
}

void
ir_fence_reference(struct ir_fence **ptr, struct ir_fence *fence)
{
   struct ir_fence *old = *ptr;
   if (fence)
      fence->refs++;
   if (old && --old->refs == 0) {
      ir_hip_event_destroy(old->event);
      free(old);
   }
   *ptr = fence;
}

/* Reusable streams keep the immutable prefix in the original recording.
 * Derived epoch blocks live in the submission and retain logical offsets after
 * that prefix. Staging upload concatenates both once, as in the one-shot path.
 */
static size_t
ir_frame_upload_size(const struct ir_frame *frame)
{
   return (frame->recorded ? align64(frame->recorded->upload.size, 16) : 0) + frame->stream.upload.size;
}
static void *ir_frame_data(struct ir_frame *frame, unsigned offset)
{
   if (frame->recorded && offset < frame->recorded->upload.size)
      return (uint8_t *)frame->recorded->upload.data + offset;
   size_t prefix = frame->recorded ? align64(frame->recorded->upload.size, 16) : 0;
   return (uint8_t *)frame->stream.upload.data + offset - prefix;
}
static unsigned
ir_frame_derived_alloc(struct ir_frame *frame, const void *data, size_t bytes)
{
   size_t prefix = frame->recorded ? align64(frame->recorded->upload.size, 16) : 0;
   unsigned offset = ir_command_stream_alloc(&frame->stream, data, bytes);
   if (prefix > UINT_MAX - offset) ir_reject("recording arena size");
   return prefix + offset;
}
static bool
ir_resource_use_alias(const struct ir_resource_use *a, const struct ir_resource_use *b)
{
   if (!a->size || !b->size)
      return false;
   if (a->identity[0] || a->identity[1])
      return a->identity[0] == b->identity[0] && a->identity[1] == b->identity[1] &&
             a->offset < b->offset + b->size && b->offset < a->offset + a->size;
   return a->address == b->address;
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

static struct ir_exec_context **
ir_exec_contexts(struct ir_hip *hip)
{
   return (struct ir_exec_context **)ir_hip_recorder_list(hip, IR_HIP_RECORDER_EXEC);
}

/* Caller holds the screen lock, so no upload/status storage can be recycled. */
void
ir_exec_check_completed(struct ir_exec_device *screen)
{
   for (struct ir_exec_context *ctx = *ir_exec_contexts(screen->hip); ctx; ctx = ctx->next) {
      for (unsigned i = 0; i < ctx->frame_count; i++)
         if (!ir_hip_device_reset(screen->hip))
            ir_check_frame(ctx->frames[i]);
   }
}

/* Immutable per-draw tables repeat across consecutive draws; share the
 * previous upload when the bytes are identical. Never used for storage that
 * the host or device writes after allocation. */
static unsigned
ir_stream_alloc_shared(struct ir_command_stream *stream, unsigned *last, const void *data, size_t bytes)
{
   if (*last && *last + bytes <= stream->upload.size &&
       !memcmp((const uint8_t *)stream->upload.data + *last, data, bytes))
      return *last;
   *last = ir_command_stream_alloc(stream, data, bytes);
   return *last;
}

unsigned
ir_command_stream_alloc(struct ir_command_stream *stream, const void *data, size_t bytes)
{
   assert(!stream->sealed);
   /* Empty derived arrays have no storage and their offsets are never read. */
   if (!bytes)
      return stream->upload.size;
   size_t offset = align64(stream->upload.size, 16);
   if (offset > UINT_MAX || bytes > UINT_MAX - offset)
      ir_reject("frame upload size");
   void *p = util_dynarray_resize_bytes(&stream->upload, offset + bytes, 1);
   if (!p)
      ir_reject("frame upload allocation");
   p = (uint8_t *)stream->upload.data + offset;
   if (data)
      memcpy(p, data, bytes);
   else
      memset(p, 0, bytes);
   return offset;
}

void
ir_command_stream_relocate(struct ir_command_stream *stream, unsigned offset, unsigned target)
{
   assert(!stream->sealed && offset <= stream->upload.size && sizeof(void *) <= stream->upload.size - offset && target < stream->upload.size);
   struct ir_relocation *rel =
      util_dynarray_grow(&stream->relocations, struct ir_relocation, 1);
   if (!rel)
      ir_reject("frame relocation allocation");
   *rel = (struct ir_relocation){offset, target};
}

void
ir_shader_release(struct ir_shader *shader)
{
   if (atomic_fetch_sub(&shader->refs, 1) != 1)
      return;
   util_queue_fence_destroy(&shader->emit_fence);
   free(shader->emit_error);
   ralloc_free(shader->nir);
   free(shader->source);
   free(shader->cull_source);
   free(shader->generic);
   ir_hip_kernel_destroy(shader->compute_kernel);
   ir_hip_kernel_destroy(shader->compute_indirect_kernel);
   FREE(shader);
}

struct ir_program *ir_program_create(struct ir_shader *const shaders[IR_NUM_STAGES])
{
   if (!shaders[IR_STAGE_VERTEX] || !shaders[IR_STAGE_FRAGMENT]) return NULL;
   struct ir_program *program = calloc(1, sizeof(*program));
   if (!program) return NULL;
   atomic_init(&program->refs, 1);
   program->vs = shaders[IR_STAGE_VERTEX];
   program->fs = shaders[IR_STAGE_FRAGMENT];
   program->gs = shaders[IR_STAGE_GEOMETRY];
   program->tcs = shaders[IR_STAGE_TESS_CTRL];
   program->tes = shaders[IR_STAGE_TESS_EVAL];
   for (unsigned i = 0; i < IR_NUM_STAGES; i++)
      if (i != IR_STAGE_COMPUTE && shaders[i]) atomic_fetch_add(&shaders[i]->refs, 1);
   return program;
}

void
ir_program_release(struct ir_program *program)
{
   if (atomic_fetch_sub(&program->refs, 1) != 1)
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

/* Worker owns a shader ref. NIR is immutable and ir_nir_emit clones it. Errors
 * are published, not fatal on the worker: unused unsupported shaders may die. */
void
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
   struct ir_nir_emit_options options = {
      .target = ir_hip_target(shader->emit_screen->hip),
      .null_descriptors = shader->null_descriptors,
      .rt_megakernel = shader->rt_megakernel,
      .rt_occupancy = shader->rt_occupancy,
      .rt_lean = shader->rt_lean,
   };
   shader->source = ir_nir_emit(shader->nir, name, &shader->resources, &options, &shader->emit_error);
   if (shader->source) {
      unsigned char digest[BLAKE3_OUT_LEN];
      char hex[BLAKE3_HEX_LEN];
      _mesa_blake3_compute(shader->source, strlen(shader->source), digest);
      _mesa_blake3_format(hex, digest);
      snprintf(shader->name, sizeof(shader->name), "%s_%s", name, hex);
      free(shader->source);
      options.generic = &shader->generic;
      shader->source = ir_nir_emit(shader->nir, shader->name, &shader->resources, &options,
                                   &shader->emit_error);
   }
   if (shader->source && shader->nir->info.stage == MESA_SHADER_VERTEX &&
       shader->resources.position_affine_input) {
      /* Separate emission with its own resources copy: the rendering
       * variant's source and resources stay exactly as emitted above. */
      struct ir_nir_resources cull_resources;
      struct ir_nir_emit_options cull_options = options;
      cull_options.generic = NULL;
      cull_options.draw_cull = true;
      char cull_name[sizeof(shader->name) + 8];
      snprintf(cull_name, sizeof(cull_name), "%s_cull", shader->name);
      char *cull_error = NULL;
      shader->cull_source = ir_nir_emit(shader->nir, cull_name, &cull_resources, &cull_options, &cull_error);
      if (!shader->cull_source || cull_resources.position_affine_input != shader->resources.position_affine_input) {
         free(shader->cull_source);
         shader->cull_source = NULL;
      }
      free(cull_error);
   }
   atomic_store_explicit(&shader->emitted, true, memory_order_release);
}

void
ir_shader_emit_cleanup(void *data, void *gdata, int index)
{
   struct ir_shader *shader = data;
   atomic_fetch_sub(&shader->emit_screen->shader_jobs, 1);
   ir_shader_release(shader);
}

void
ir_frame_recycle(struct ir_exec_device *screen, struct ir_frame *frame)
{
   if (frame->fence) {
      bool lost = ir_hip_device_reset(screen->hip);
      if (!lost && !ir_hip_event_wait(frame->fence->event, OS_TIMEOUT_INFINITE) &&
          !ir_hip_device_reset(screen->hip))
         ir_reject("frame completion failure");
      if (!ir_hip_device_reset(screen->hip))
         ir_check_frame(frame);
      ir_fence_reference(&frame->fence, NULL);
   }
   if (frame->recorded) {
      frame->stream.commands = (struct util_dynarray){0};
      frame->stream.resources = (struct util_dynarray){0};
      frame->stream.relocations = (struct util_dynarray){0};
      frame->recorded = NULL;
   }
   /* Replaced slots remain valid for kernels already issued in this frame.
    * Its completion/retirement is the first point at which they may be freed. */
   util_dynarray_foreach(&frame->indirect_retired, struct ir_indirect_allocation, a) {
      ir_hip_free(screen->hip, a->pointer);
      if (a->raster && a->pointer)
         ir_hip_raster_account(screen->hip, a->size, false);
   }
   util_dynarray_clear(&frame->indirect_retired);
   frame->indirect_slot_grows = 0;
   util_dynarray_foreach(&frame->indirect_metadata, void *, host) free(*host);
   util_dynarray_clear(&frame->indirect_metadata);
   frame->indirect_allocation_cursor = 0;
   ir_command_stream_reset(&frame->stream);
}

void
ir_command_stream_finish_clears(struct ir_command_stream *stream)
{
   unsigned count =
      util_dynarray_num_elements(&stream->clears, struct ir_hip_clear_cmd);
   if (!count)
      return;
   struct ir_cmd *cmd =
      util_dynarray_grow(&stream->commands, struct ir_cmd, 1);
   if (!cmd)
      ir_reject("clear record allocation");
   *cmd = (struct ir_cmd){.type = IR_CMD_CLEAR};
   cmd->clear.offset = ir_command_stream_alloc(
      stream, NULL, (size_t)count * 2 * sizeof(struct ir_hip_clear_record));
   struct ir_hip_clear_record *records =
      (void *)((uint8_t *)stream->upload.data + cmd->clear.offset);
   if (!ir_hip_pack_clears(stream->clears.data, count, records, &cmd->clear.batch))
      ir_reject("clear packing");
   util_dynarray_clear(&stream->clears);
}

struct ir_epoch {
   struct ir_cmd_draw *target;
   struct ir_cmd *clear, *compute, *transfer;
   unsigned device_draw_count;
   bool barrier;
   unsigned commands, vertex_work, geometry_work, tess_work, tess_groups,
       setup_work, planes;
   unsigned vertex_groups, geometry_groups, setup_groups, primitives, command_count;
   unsigned continuation_chunks;
   bool tess_patch_group, tess_batched;
   size_t tess_batch_offset;
   struct ir_tess_batch tess_batch;
   bool restart, line_stipple, depth_only, fs_split, vb, vb_shade;
   size_t vb_offset, vb_fallback_offset, vb_color_offset, vb_depth_offset, vb_work_offset;
   unsigned indirect;
   size_t primitive_offset, bin_offsets[7], bin_strides[7];
   unsigned bin_ranges;
   size_t compact_ids, compact_counts, compact_offsets, compact_total, compact_bins, bin_live;
   bool compact;
   unsigned depth_atomic;
   bool vertex_triangles, all_vertex_triangles;
   /* Scratch offset of the setup survivor list (count, pad, pairs); 0: none. */
   size_t setup_list;
   size_t depth_work_offsets;
   unsigned compact_planes;
   struct ir_bins bins;
   /* Upload-tail offset of this epoch's cross-camera batch tables. */
   size_t batch_table;
   /* Draw cull: upload offset of cull_count ir_cull_draw records, then the
    * owner refs and owned keys of a cull launch (filled when emitted). */
   unsigned cull_draws, cull_count, cull_vertices, cull_work;
};

/* Only idle or completed frames may give up cached allocation
 * storage; in-flight, recorded and pending frames are untouched. */
static void
ir_reclaim_completed_frames(struct ir_exec_context *ctx, struct ir_frame *active)
{
   struct ir_hip *hip = ctx->screen->hip;
   for (struct ir_exec_context *owner = *ir_exec_contexts(hip); owner; owner = owner->next) {
      for (unsigned i = 0; i < owner->frame_count; i++) {
         struct ir_frame *frame = owner->frames[i];
         if (frame == active || frame->recorded ||
             (frame->fence ? !ir_hip_event_ready(frame->fence->event) :
                             ir_command_stream_pending(&frame->stream)))
            continue;
         if (frame->fence)
            ir_frame_recycle(ctx->screen, frame);
         ir_hip_free(hip, frame->device);
         ir_hip_free_pinned(hip, frame->host);
         if (!frame->scratch_shared)
            ir_hip_free(hip, frame->scratch);
         frame->scratch_shared = false;
         frame->device = frame->host = frame->scratch = NULL;
         frame->capacity = frame->scratch_capacity = 0;
         util_dynarray_foreach(&frame->indirect_allocations, struct ir_indirect_allocation, allocation) {
            ir_hip_free(hip, allocation->pointer);
            if (allocation->raster && allocation->pointer)
               ir_hip_raster_account(hip, allocation->size, false);
            *allocation = (struct ir_indirect_allocation){0};
         }
      }
   }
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

/* INSTINCT_MODULE_DUMP=<dir>: write each compiled module source to
 * <dir>/<kind>-<blake3>.hip, so builds can be compared source for source. */
static void
ir_module_log(const char *kind, const char *source)
{
   const char *dir = getenv("INSTINCT_MODULE_DUMP");
   if (!dir || !dir[0] || !source)
      return;
   unsigned char digest[BLAKE3_OUT_LEN];
   char hex[BLAKE3_HEX_LEN], path[PATH_MAX];
   _mesa_blake3_compute(source, strlen(source), digest);
   _mesa_blake3_format(hex, digest);
   FILE *f = snprintf(path, sizeof(path), "%s/%s-%s.hip", dir, kind, hex) < (int)sizeof(path) ?
             fopen(path, "wx") : NULL;
   if (f) {
      fputs(source, f);
      fclose(f);
   }
}

/* Length of the shared preamble (defines, headers, helper sources) of the
 * last graphics module source built on this thread; the draw-cull module
 * reuses that exact text before its own shaders. */
static _Thread_local size_t ir_module_preamble_bytes;

static char *
ir_module_source(struct ir_exec_device *screen, struct util_dynarray *variants,
                 size_t *bytes, const char *generic, bool dynamic_samples, bool advanced_blend, bool depth_bounds, bool device_indirect, bool statistics)
{
   struct util_dynarray source = UTIL_DYNARRAY_INIT;
   unsigned count = util_dynarray_num_elements(variants, struct ir_shader *);
   bool compute_only = count > 0 && generic == NULL;
   util_dynarray_foreach(variants, struct ir_shader *, shader)
      compute_only &= (*shader)->nir->info.stage == MESA_SHADER_COMPUTE;
   if (compute_only) {
      /* Compute modules have no raster/geometry entrypoints. Preserve the same
       * shader ABI/helpers without parsing and optimizing unused graphics code.
       */
      ir_source_append(&source, ir_texture_header);
      ir_source_append(&source, ir_vertex_header);
      ir_source_append(&source, ir_memory_source);
      bool sampling = false, format = false;
      util_dynarray_foreach(variants, struct ir_shader *, shader) {
         const struct ir_nir_resources *r = &(*shader)->resources;
         sampling |= r->images || r->textures;
         format |= strstr((*shader)->source, "ir_half_to_float") != NULL ||
                   strstr((*shader)->source, "ir_float_to_half") != NULL ||
                   strstr((*shader)->source, "ir_double_to_half") != NULL;
      }
      if (sampling || format) {
         ir_source_append(&source, ir_state_header);
         ir_source_append(&source, ir_raster_header);
      }
      if (sampling || format)
         ir_source_append(&source, ir_format_source);
      if (sampling) {
         if (screen->enable_bc) {
            ir_source_append(&source, "#define IR_ENABLE_BC 1\n");
            ir_source_append(&source, ir_bptc_source);
            ir_source_append(&source, ir_bc_source);
         }
         ir_source_append(&source, ir_texture_source);
      }
      util_dynarray_foreach(variants, struct ir_shader *, shader) {
         const char *body = (*shader)->source;
         /* The compute-only direct wrapper should not pay a device call/stack
          * for an evaluator that is compiled in the same module.
          */
         /* Outlined RT node loops (ir_nir_plan_regions) precede the shader. */
         const char *main_fn = !strncmp(body, "__device__ bool ", 16) ? body : strstr(body, "\n__device__ bool ");
         if (main_fn && main_fn != body)
            main_fn++;
         if (main_fn) {
            char *head = strndup(body, main_fn - body);
            if (!head)
               ir_reject("compute source prefix");
            ir_source_append(&source, head);
            free(head);
            ir_source_append(&source, "__device__ __attribute__((always_inline)) bool ");
            ir_source_append(&source, main_fn + 16);
         } else {
            ir_source_append(&source, body);
         }
         char wrapper[2048];
         unsigned threads = (*shader)->nir->info.workgroup_size[0] * (*shader)->nir->info.workgroup_size[1] *
                            (*shader)->nir->info.workgroup_size[2];
         /* The direct entry is what non-indirect dispatches launch: it needs the
          * same occupancy attribute as the kernel_ entry emitted with the shader. */
         char occupancy[96] = "";
         unsigned waves = (*shader)->rt_occupancy || (*shader)->rt_lean ?
            ir_target_waves_per_eu(ir_hip_target(screen->hip),
                                   (*shader)->rt_lean ? IR_KERNEL_RT_LEAN : IR_KERNEL_RT) : 0;
         if (waves)
            snprintf(occupancy, sizeof(occupancy), "__attribute__((amdgpu_waves_per_eu(%u))) ", waves);
         /* INSTINCT_DEBUG=rtwavelog (diagnostic): lane 0 of every RT megakernel wave appends {block, HW_ID, XCC_ID,
          * s_memrealtime at entry and exit (100 MHz), s_memtime delta (shader clocks)} to a device buffer, dumped
          * when the device is released (ir_hip_wavelog_address). Every module embeds the buffer address. */
         uint64_t wavelog = (*shader)->rt_megakernel && ir_debug(IR_DEBUG_RT_WAVELOG) ?
            ir_hip_wavelog_address(screen->hip) : 0;
         char log_head[160] = "", log_tail[768] = "";
         if (wavelog) {
            snprintf(log_head, sizeof(log_head),
                     " unsigned long long ir_r0=__builtin_amdgcn_s_memrealtime(), ir_c0=__builtin_amdgcn_s_memtime();");
            snprintf(log_tail, sizeof(log_tail),
                     " unsigned long long ir_r1=__builtin_amdgcn_s_memrealtime(), ir_c1=__builtin_amdgcn_s_memtime();"
                     " if (!threadIdx.x) { unsigned long long *ir_wl=(unsigned long long *)0x%" PRIx64 "ull;"
                     " unsigned long long ir_i=__atomic_fetch_add(ir_wl, 1ull, __ATOMIC_RELAXED);"
                     " if (ir_i < %uull) { unsigned long long *ir_rec=ir_wl+8+4*ir_i;"
                     " ir_rec[0]=(unsigned long long)blockIdx.x|((unsigned long long)blockIdx.y<<16)|"
                     "((unsigned long long)__builtin_amdgcn_s_getreg((31<<11)|4)<<32);"
                     " ir_rec[1]=ir_r0; ir_rec[2]=ir_r1;"
                     " ir_rec[3]=(ir_c1-ir_c0)|((unsigned long long)__builtin_amdgcn_s_getreg((31<<11)|20)<<48); } }",
                     wavelog, 1u << 21);
         }
         snprintf(wrapper, sizeof(wrapper),
            "extern \"C\" __global__ __launch_bounds__(%u) %svoid direct_%s(const unsigned char *arena, unsigned ubos, unsigned resources_offset) {"
            " const ir_shader_resources *resources=(const ir_shader_resources *)(arena+resources_offset);"
            " const unsigned char *const *constants=(const unsigned char *const *)(arena+ubos);"
            "%s"
            " %s(nullptr,nullptr,constants,resources,ir_draw_id{},false,"
            "make_uint3(blockIdx.x,blockIdx.y,blockIdx.z),make_uint3(gridDim.x,gridDim.y,gridDim.z));%s }\n",
            MAX2(threads, 1), occupancy, (*shader)->name, log_head, (*shader)->name, log_tail);
         ir_source_append(&source, wrapper);
      }
      char *zero = util_dynarray_grow(&source, char, 1);
      if (!zero)
         ir_reject("compute source terminator");
      *zero = 0;
      *bytes = source.size;
      return source.data;
   }
   bool geometry = generic != NULL, tess = generic != NULL, sampling = generic != NULL;
   util_dynarray_foreach(variants, struct ir_shader *, shader) {
      mesa_shader_stage stage = (*shader)->nir->info.stage;
      geometry |= stage == MESA_SHADER_GEOMETRY;
      tess |= stage == MESA_SHADER_TESS_CTRL || stage == MESA_SHADER_TESS_EVAL;
      sampling |= (*shader)->resources.images || (*shader)->resources.textures;
   }
   ir_source_append(&source, statistics ? "#define IR_PIPELINE_STATISTICS 1\n" : "#define IR_PIPELINE_STATISTICS 0\n");
   ir_source_append(&source, advanced_blend ? "#define IR_ADVANCED_BLEND 1\n" : "#define IR_ADVANCED_BLEND 0\n");
   ir_source_append(&source, depth_bounds ? "#define IR_DEPTH_BOUNDS 1\n" : "#define IR_DEPTH_BOUNDS 0\n");
   ir_source_append(&source, device_indirect ? "#define IR_DEVICE_INDIRECT_RASTER 1\n" : "#define IR_DEVICE_INDIRECT_RASTER 0\n");
   ir_source_append(&source, tess ? "#define IR_TESSELLATION 1\n" : "#define IR_TESSELLATION 0\n");
   ir_source_append(&source, dynamic_samples ? "#define IR_DYNAMIC_SAMPLE_LOCATIONS 1\n" : "#define IR_DYNAMIC_SAMPLE_LOCATIONS 0\n");
   ir_source_append(&source, ir_state_header);
   ir_source_append(&source, ir_raster_header);
   ir_source_append(&source, ir_wave_source);
   ir_source_append(&source, ir_epoch_header);
   ir_source_append(&source, ir_bin_header);
   ir_source_append(&source, ir_texture_header);
   ir_source_append(&source, ir_generic_header);
   ir_source_append(&source, ir_vertex_header);
   ir_source_append(&source, ir_rdebug(IR_RDEBUG_BYTE_ALIGNED_UNIFORM) ?
      "#define IR_BYTE_ALIGNED_UNIFORM 1\n" : "#define IR_BYTE_ALIGNED_UNIFORM 0\n");
   ir_source_append(&source, ir_format_source);
   if (sampling) {
      if (screen->enable_bc) {
         ir_source_append(&source, "#define IR_ENABLE_BC 1\n");
         ir_source_append(&source, ir_bptc_source);
         ir_source_append(&source, ir_bc_source);
      }
      ir_source_append(&source, ir_texture_source);
   }
   ir_source_append(&source, ir_memory_source);
   ir_source_append(&source, ir_poly_header);
   if (tess)
      ir_source_append(&source, ir_poly_tess_source);
   ir_source_append(&source, ir_fragment_source);
   unsigned preamble_bytes = source.size;
   util_dynarray_foreach(variants, struct ir_shader *, v)
      ir_source_append(&source, (*v)->source);
   if (generic)
      ir_source_append(&source, generic);
   if (advanced_blend)
      ir_source_append(&source, screen->blend_source);
   for (unsigned stage = 0; stage < 2; stage++) {
      ir_source_append(&source, stage ?
         "\n__device__ __forceinline__ bool ir_run_fs(" :
         "\n__device__ __forceinline__ bool ir_run_vs(");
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
         "const unsigned char *const *ubos, const ir_shader_resources *resources, ");
      ir_source_append(&source, stage ? "ir_draw_id ids, bool helper, ir_fs_split_queue *queue, unsigned capacity, unsigned x, unsigned y, unsigned *error) { switch (variant) {\n"
               : "ir_draw_id ids, bool helper) { switch (variant) {\n");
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
               "if (shader->sample_mask && state.multisample && (state.sample_count > 1 || state.single_sample_coverage)) sample_mask &= __float_as_uint(output[%u].x);\n",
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
         if (v->resources.fs_quad_split) {
            char *normal_call = strstr(call, "bool keep =");
            *normal_call = 0;
            ir_source_append(&source, call);
            char split_call[3072];
            snprintf(split_call, sizeof(split_call),
               "bool keep = true; if (queue && primitive.count == 1) { float4 predicate_output[64] = {}; "
               "%s_predicate(input, predicate_output, ubos, resources, ids, helper, sample, &interp); "
               "unsigned lane = threadIdx.x %% warpSize; "
               "unsigned long long quad = 0x30003ull << (lane & ~17u); "
               "bool heavy = (__ballot(__float_as_uint(predicate_output[%u].x) != 0) & quad) != 0; "
               "unsigned long long covered = __ballot(!helper); "
               "unsigned owner = __ffsll(quad & __ballot(true)) - 1; "
               "unsigned long long owners = __ballot(heavy && lane == owner && (covered & quad)); "
               "unsigned base = 0, leader = __ffsll(owners) - 1; "
               "if (owners && lane == leader) base = atomicAdd(&queue->count, __popcll(owners)); "
               "if (owners) base = __shfl(base, leader, warpSize); "
               "if (owners & (1ull << lane)) { unsigned index = base + __popcll(owners & ((1ull << lane) - 1)); "
               "unsigned qbase = lane & ~17u; unsigned mask = (covered >> qbase) & 3u; "
               "mask |= ((covered >> (qbase + 16)) & 3u) << 2; "
               "if (index < capacity) ((unsigned *)(queue + 1))[index] = "
               "(x / 2) | ((y / 2) << 14) | (mask << 28); else atomicOr(error, IR_RASTER_ERROR_RANGE); } "
               "keep = !heavy && %s(input, output, ubos, resources, ids, helper, sample, &interp); "
               "} else keep = %s(input, output, ubos, resources, ids, helper, sample, &interp);\n",
               v->name, FRAG_RESULT_DATA0, v->name, v->name);
            ir_source_append(&source, split_call);
         } else {
            ir_source_append(&source, call);
         }
         if (v->nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK)) {
            snprintf(call, sizeof(call), "if (state.multisample && (state.sample_count > 1 || state.single_sample_coverage)) sample_mask &= __float_as_uint(output[%u].x);\n",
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
   if (geometry) {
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
   }
   if (tess) {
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
   }
   ir_source_append(&source, ir_vertex_source);
   if (geometry)
      ir_source_append(&source, ir_geometry_source);
   ir_source_append(&source, ir_setup_source);
   ir_source_append(&source, ir_debug(IR_DEBUG_NO_COMPACT_BINS) ?
      "#define IR_COMPACT_BIN_VARIANTS 0\n" : "#define IR_COMPACT_BIN_VARIANTS 1\n");
   ir_source_append(&source, ir_bin_source);
   ir_source_append(&source, ir_raster_source);
   ir_source_append(&source, ir_device_draw_source);
   char *zero = util_dynarray_grow(&source, char, 1);
   if (!zero)
      ir_reject("frame source terminator");
   *zero = 0;
   *bytes = source.size;
   ir_module_preamble_bytes = preamble_bytes;
   return source.data;
}

static void
ir_compile_completed(struct ir_exec_device *screen)
{
   mtx_lock(&screen->completion_mutex);
   screen->completion_serial++;
   u_cnd_monotonic_broadcast(&screen->completion);
   mtx_unlock(&screen->completion_mutex);
}

static struct ir_hip_module *
ir_generic_ready(struct ir_exec_device *screen)
{
   return atomic_load_explicit(&screen->generic_done, memory_order_acquire) ? screen->generic_module : NULL;
}

static void
ir_generic_execute(void *data, void *gdata, int index)
{
   struct ir_exec_device *screen = data;
   char *error = NULL, *generic = ir_nir_generic_source(&error);
   if (generic) {
      struct util_dynarray empty = UTIL_DYNARRAY_INIT;
      size_t bytes;
      char *source = ir_module_source(screen, &empty, &bytes, generic, true, true, true, true, true);
      screen->generic_module = ir_hip_compile_priority(screen->hip, source, &error, true, &screen->generic_cancel);
      free(source);
      free(generic);
   }
   if (!screen->generic_module && !atomic_load(&screen->generic_cancel))
      mesa_logw("generic executor unavailable: %s\n", error ? error : "out of memory");
   free(error);
   atomic_store_explicit(&screen->generic_done, true, memory_order_release);
   ir_compile_completed(screen);
}

/* Graphics prewarm is only requested by GL. Vulkan exact draws and compute-only
 * processes do not start this optional interpreter. The first draw is a backup
 * trigger if no shader bind prewarm was requested. */
static void
ir_generic_start(struct ir_exec_device *screen)
{
   mtx_lock(&screen->completion_mutex);
   if (!atomic_load(&screen->generic_started) && util_queue_is_initialized(&screen->generic_queue)) {
      atomic_store(&screen->generic_started, true);
      util_queue_add_job(&screen->generic_queue, screen, NULL, ir_generic_execute, NULL, 0);
   }
   mtx_unlock(&screen->completion_mutex);
}

static void
ir_module_job_execute(void *data, void *gdata, int index)
{
   struct ir_module_job *job = data;
   ir_module_log("frame", job->source);
   /* ir_hip_compile selects the HIP device on this worker thread. */
   job->module = ir_hip_compile(job->hip, job->source, &job->error);
   atomic_store_explicit(&job->done, true, memory_order_release);
   ir_compile_completed(job->screen);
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
 * reference only after completion, even on eviction. */
static struct ir_hip_module *
ir_module_get(struct ir_exec_device *screen, struct util_dynarray *variants,
              const unsigned char key[BLAKE3_OUT_LEN], bool wait, bool dynamic_samples, bool advanced_blend, bool depth_bounds, bool device_indirect, bool statistics, bool fatal)
{
   struct ir_hip_module *module = NULL;
   if (wait)
      mtx_lock(&screen->compile_mutex);
   else if (mtx_trylock(&screen->compile_mutex) != thrd_success) {
      /* Prewarm may own the compile lock even when this exact set is ready.
       * Pin under the publication lock so eviction cannot free the match. */
      mtx_lock(&screen->ready_mutex);
      for (unsigned i = 0; i < IR_MODULE_CACHE_ENTRIES; i++) {
         struct ir_module_job *entry = screen->modules[i];
         if (entry && !memcmp(entry->key, key, BLAKE3_OUT_LEN) &&
             atomic_load_explicit(&entry->done, memory_order_acquire)) {
            module = entry->module;
            if (module)
               ir_hip_module_reference(module);
            break;
         }
      }
      mtx_unlock(&screen->ready_mutex);
      return module;
   }
   struct ir_module_job *job = NULL;
   bool debug = ir_debug(IR_DEBUG_COMPILE);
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
      if (done && util_queue_fence_is_signalled(&entry->fence) && !entry->waiters && entry->age < oldest) {
         oldest = entry->age;
         victim = i;
      }
   }
   unsigned slot = empty < IR_MODULE_CACHE_ENTRIES ? empty : victim;
   if (!job && slot < IR_MODULE_CACHE_ENTRIES && pending < IR_COMPILE_JOBS &&
       util_queue_is_initialized(&screen->compile_queue)) {
      size_t bytes;
      char *source = ir_module_source(screen, variants, &bytes, NULL, dynamic_samples, advanced_blend, depth_bounds, device_indirect, statistics);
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
            if (entry && !evict[i] && !entry->waiters && entry->age < age &&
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
                  mtx_lock(&screen->ready_mutex);
                  screen->modules[i] = NULL;
                  mtx_unlock(&screen->ready_mutex);
                  ir_module_job_destroy(old);
               }
            }
            util_queue_fence_init(&job->fence);
            atomic_init(&job->done, false);
            job->source = source;
            job->bytes = bytes;
            job->hip = screen->hip;
            job->screen = screen;
            ir_hip_reference(job->hip);
            memcpy(job->key, key, BLAKE3_OUT_LEN);
            mtx_lock(&screen->ready_mutex);
            screen->modules[slot] = job;
            mtx_unlock(&screen->ready_mutex);
            screen->compile_bytes += bytes;
            if (debug)
               mesa_logi("compile: queued %s %zu bytes\n", wait ? "demand" : "prewarm", bytes);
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
            mesa_logi("compile: demand %s\n",
                    atomic_load_explicit(&job->done, memory_order_acquire) ? "ready" : "wait");
         /* Non-admitted shaders retain exact specialized demand compilation. */
         if (wait) {
            if (!atomic_load_explicit(&job->done, memory_order_acquire)) {
               job->waiters++;
               mtx_unlock(&screen->compile_mutex);
               util_queue_fence_wait(&job->fence);
               mtx_lock(&screen->compile_mutex);
               job->waiters--;
            } else {
               util_queue_fence_wait(&job->fence);
            }
         }
         atomic_load_explicit(&job->done, memory_order_acquire);
         module = job->module;
         if (!module) {
            mesa_loge("frame module: %s\n",
                    job->error ? job->error : "unknown failure");
            if (fatal && !ir_hip_device_reset(screen->hip))
               ir_reject("frame module compilation");
         }
         if (module)
            ir_hip_module_reference(module);
      }
   }
   mtx_unlock(&screen->compile_mutex);
   if (wait && !module) {
      if (debug)
         mesa_logw("compile: synchronous admission fallback\n");
      /* Admission failure is not a rendering fallback. Compile the real source. */
      size_t bytes;
      char *source = ir_module_source(screen, variants, &bytes, NULL, dynamic_samples, advanced_blend, depth_bounds, device_indirect, statistics), *error = NULL;
      ir_module_log("frame", source);
      module = ir_hip_compile(screen->hip, source, &error);
      free(source);
      if (!module) {
         mesa_loge("frame module: %s\n", error ? error : "unknown failure");
         free(error);
         if (fatal && !ir_hip_device_reset(screen->hip))
            ir_reject("frame module compilation");
      }
   }
   return module;
}

static bool ir_frame_dynamic_samples(const struct ir_frame *frame);
static bool ir_frame_advanced_blend(const struct ir_frame *frame);
static bool ir_frame_depth_bounds(const struct ir_frame *frame);
static bool ir_frame_device_indirect(const struct ir_frame *frame);
static bool ir_frame_statistics(const struct ir_frame *frame);

/* Draw-cull module: the frame module's exact preamble, then the draw-cull
 * variants of the frame's affine vertex shaders behind ir_cull_vs (indexed
 * like ir_run_vs by frame variant), then the cull kernels. It is a separate
 * module, so the frame module and every rendering kernel compile from
 * exactly the source they would without culling. */
static char *
ir_cull_module_source(struct ir_exec_device *screen, struct util_dynarray *variants,
                      bool dynamic_samples, bool advanced_blend, bool depth_bounds,
                      bool device_indirect, bool statistics)
{
   size_t bytes;
   char *frame = ir_module_source(screen, variants, &bytes, NULL, dynamic_samples, advanced_blend,
                                  depth_bounds, device_indirect, statistics);
   if (!frame)
      return NULL;
   struct util_dynarray source = UTIL_DYNARRAY_INIT;
   if (!util_dynarray_grow_bytes(&source, ir_module_preamble_bytes, 1))
      ir_reject("draw cull source");
   memcpy(source.data, frame, ir_module_preamble_bytes);
   free(frame);
   ir_source_append(&source, ir_debug(IR_DEBUG_DRAW_CULL_STATS) ?
      "#define IR_DRAW_CULL_STATS 1\n" : "#define IR_DRAW_CULL_STATS 0\n");
   ir_source_append(&source, ir_cull_header);
   unsigned count = util_dynarray_num_elements(variants, struct ir_shader *);
   for (unsigned i = 0; i < count; i++) {
      struct ir_shader *v = *util_dynarray_element(variants, struct ir_shader *, i);
      if (v->nir->info.stage == MESA_SHADER_VERTEX && v->cull_source)
         ir_source_append(&source, v->cull_source);
   }
   ir_source_append(&source,
      "\nstatic __device__ __forceinline__ bool ir_cull_vs(unsigned variant, const float4 *input, "
      "float4 *output, const unsigned char *const *ubos, const ir_shader_resources *resources, "
      "ir_draw_id ids, const float4 *cull_lo, const float4 *cull_hi, ir_cull_interval *cull_output) "
      "{ switch (variant) {\n");
   for (unsigned i = 0; i < count; i++) {
      struct ir_shader *v = *util_dynarray_element(variants, struct ir_shader *, i);
      if (v->nir->info.stage != MESA_SHADER_VERTEX || !v->cull_source)
         continue;
      char call[512];
      snprintf(call, sizeof(call),
               "case %u: return %s_cull(input, output, ubos, resources, ids, false, {}, cull_lo, cull_hi, cull_output);\n",
               i, v->name);
      ir_source_append(&source, call);
   }
   ir_source_append(&source, "default: return false; } }\n");
   ir_source_append(&source, ir_cull_source);
   char *zero = util_dynarray_grow(&source, char, 1);
   if (!zero)
      ir_reject("draw cull source terminator");
   *zero = 0;
   return source.data;
}

/* One compiled draw-cull module per frame module key, kept for the device's
 * lifetime (a handful of keys per application). */
static struct ir_hip_module *
ir_cull_module_get(struct ir_exec_device *screen, struct ir_frame *frame)
{
   if (!frame->module || frame->module == ir_generic_ready(screen))
      return NULL;
   mtx_lock(&screen->cull_mutex);
   struct ir_hip_module *module = NULL;
   for (unsigned i = 0; i < screen->cull_count; i++)
      if (!memcmp(screen->cull_keys[i], frame->module_key, BLAKE3_OUT_LEN)) {
         module = screen->cull_modules[i];
         goto done;
      }
   if (screen->cull_count < IR_CULL_MODULES) {
      char *source = ir_cull_module_source(screen, &frame->variants, ir_frame_dynamic_samples(frame),
                                           ir_frame_advanced_blend(frame), ir_frame_depth_bounds(frame),
                                           ir_frame_device_indirect(frame), ir_frame_statistics(frame));
      char *error = NULL;
      module = source ? ir_hip_compile(screen->hip, source, &error) : NULL;
      if (!module && error)
         mesa_loge("draw cull module: %s\n", error);
      ir_module_log("cull", source);
      free(source);
      free(error);
      /* A failed compile is cached too: such frames simply do not cull. */
      memcpy(screen->cull_keys[screen->cull_count], frame->module_key, BLAKE3_OUT_LEN);
      screen->cull_modules[screen->cull_count++] = module;
   }
done:
   mtx_unlock(&screen->cull_mutex);
   return module;
}

void
ir_shader_release(struct ir_shader *shader);

struct ir_prewarm_job {
   struct ir_exec_device *screen;
   struct ir_shader *shaders[3];
};

/* Canonical aggregate identity is shared by prewarm, demand and batch
 * screening. Screening never admits a compile job or touches module ownership.
 */
static void
ir_variants_key(struct util_dynarray *variants, unsigned char key[BLAKE3_OUT_LEN], bool dynamic_samples, bool advanced_blend, bool depth_bounds, bool device_indirect, bool statistics)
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
   _mesa_blake3_update(&hash, &dynamic_samples, sizeof(dynamic_samples));
   _mesa_blake3_update(&hash, &advanced_blend, sizeof(advanced_blend));
   _mesa_blake3_update(&hash, &depth_bounds, sizeof(depth_bounds));
   _mesa_blake3_update(&hash, &device_indirect, sizeof(device_indirect));
   if (statistics) _mesa_blake3_update(&hash, &statistics, sizeof(statistics));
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
   ir_variants_key(&variants, key, false, false, false, false, false);
   ir_hip_module_destroy_complete(ir_module_get(job->screen, &variants, key, false, false, false, false, false, false, true));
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
void
ir_exec_prewarm(struct ir_exec_device *screen, struct ir_shader *const shaders[3])
{
   if (!shaders[0] ||
       (shaders[0]->nir->info.stage != MESA_SHADER_COMPUTE && !shaders[1]))
      return;
   if (shaders[0]->nir->info.stage != MESA_SHADER_COMPUTE)
      ir_generic_start(screen);
   unsigned pending = atomic_load(&screen->shader_jobs);
   while (pending < IR_COMPILE_JOBS && util_queue_is_initialized(&screen->shader_queue)) {
      if (atomic_compare_exchange_weak(&screen->shader_jobs, &pending, pending + 1)) {
         struct ir_prewarm_job *job = calloc(1, sizeof(*job));
         if (!job) {
            atomic_fetch_sub(&screen->shader_jobs, 1);
            return;
         }
         job->screen = screen;
         for (unsigned i = 0; i < 3; i++) {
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
ir_compile_destroy(struct ir_exec_device *screen)
{
   if (!atomic_load(&screen->generic_used))
      atomic_store(&screen->generic_cancel, true);
   /* Background jobs may wait for emission and module compilation. Drain
    * them while both dependency queues and the module cache are still alive. */
   if (util_queue_is_initialized(&screen->generic_queue)) {
      util_queue_finish(&screen->generic_queue);
      util_queue_destroy(&screen->generic_queue);
   }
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
   for (unsigned i = 0; i < screen->cull_count; i++)
      ir_hip_module_destroy_complete(screen->cull_modules[i]);
   mtx_destroy(&screen->cull_mutex);
   u_cnd_monotonic_destroy(&screen->completion);
   mtx_destroy(&screen->completion_mutex);
   mtx_destroy(&screen->ready_mutex);
   mtx_destroy(&screen->compile_mutex);
}

static bool
ir_frame_dynamic_samples(const struct ir_frame *frame)
{
   util_dynarray_foreach(&frame->stream.commands, struct ir_cmd, cmd)
      if (cmd->type == IR_CMD_DRAW && (cmd->d.state.sample_locations || cmd->d.sample_locations))
         return true;
   return false;
}

/* Recorded state includes both GL blend-equation changes and Vulkan dynamic
 * colorBlendAdvanced. Never reuse an ordinary module for an advanced draw. */
static bool
ir_frame_advanced_blend(const struct ir_frame *frame)
{
   util_dynarray_foreach(&frame->stream.commands, struct ir_cmd, cmd)
      if (cmd->type == IR_CMD_DRAW)
         for (unsigned rt = 0; rt < IR_MAX_RENDER_TARGETS; rt++)
            if (cmd->d.state.cbufs[rt].advanced_blend)
               return true;
   return false;
}

static bool
ir_frame_depth_bounds(const struct ir_frame *frame)
{
   util_dynarray_foreach(&frame->stream.commands, struct ir_cmd, cmd)
      if (cmd->type == IR_CMD_DRAW &&
          (cmd->d.state.clip_plane_enable & IR_DEPTH_BOUNDS_ENABLE))
         return true;
   return false;
}

static bool
ir_frame_device_indirect(const struct ir_frame *frame)
{
   util_dynarray_foreach(&frame->stream.commands, struct ir_cmd, cmd)
      if (cmd->type == IR_CMD_DRAW && cmd->d.device_indirect)
         return true;
   return false;
}

static bool
ir_frame_statistics(const struct ir_frame *frame)
{
   return frame->stream.statistics;
}

/* Compute preparation publishes these fields before returning the pipeline
 * handle to the app, so they are stable by command recording time. */
static bool
ir_dispatch_prepared(const struct ir_cmd_dispatch *cs)
{
   return cs->shader->compute_indirect_kernel != NULL;
}

static void
ir_frame_variants(struct ir_frame *frame, struct util_dynarray *variants,
                  unsigned char key[BLAKE3_OUT_LEN])
{
   util_dynarray_foreach(&frame->stream.commands, struct ir_cmd, cmd) {
      if (!(cmd->type == IR_CMD_DRAW) && !(cmd->type == IR_CMD_DISPATCH))
         continue;
      struct ir_shader *shaders[5] = {0};
      if ((cmd->type == IR_CMD_DISPATCH)) {
         if (ir_dispatch_prepared(&cmd->cs))
            continue;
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
   ir_variants_key(variants, key, ir_frame_dynamic_samples(frame), ir_frame_advanced_blend(frame), ir_frame_depth_bounds(frame), ir_frame_device_indirect(frame), ir_frame_statistics(frame));
}

static void
ir_frame_module(struct ir_exec_context *ctx, struct ir_frame *frame,
                struct util_dynarray *variants)
{
   unsigned char key[BLAKE3_OUT_LEN];
   ir_frame_variants(frame, variants, key);
   if (!variants->size)
      return;
   struct ir_exec_device *screen = ctx->screen;
   struct ir_hip_module *generic = ir_generic_ready(screen);
   if (frame->module && frame->module != generic &&
       !memcmp(key, frame->module_key, sizeof(key)))
      return;

   bool admitted = true, graphics = false;
   util_dynarray_foreach(&frame->stream.commands, struct ir_cmd, command) {
      if (command->type == IR_CMD_DRAW) {
         graphics = true;
         admitted &= !command->d.exact;
      }
   }
   util_dynarray_foreach(variants, struct ir_shader *, v)
      admitted &= (*v)->generic != NULL;
   if (graphics && admitted)
      ir_generic_start(screen);
   /* Compute-only apps never start generic; an already-ready interpreter still
    * uses the existing kernel resource admission in mixed GL submissions. */
   admitted &= graphics || generic != NULL;
   struct ir_hip_module *module = NULL;
   for (;;) {
      mtx_lock(&screen->completion_mutex);
      uint64_t serial = screen->completion_serial;
      mtx_unlock(&screen->completion_mutex);
      generic = ir_generic_ready(screen);
      bool usable = generic != NULL;
      if (admitted && usable) {
         util_dynarray_foreach(&frame->stream.commands, struct ir_cmd, cmd) {
            if (cmd->type != IR_CMD_DISPATCH) continue;
            const struct ir_cmd_dispatch *cs = &cmd->cs;
            if (ir_dispatch_prepared(cs))
               continue;
            unsigned threads = cs->block[0] * cs->block[1] * cs->block[2];
            usable &= ir_hip_kernel_admitted(generic, "kernel_ir_generic_cs",
                                              threads, cs->shader->resources.shared_size);
         }
      }
      if (generic && !usable) admitted = false;
      bool pending_generic = admitted && atomic_load(&screen->generic_started) &&
         !atomic_load_explicit(&screen->generic_done, memory_order_acquire);
      module = ir_module_get(screen, variants, key, !admitted || (!usable && !pending_generic),
                             ir_frame_dynamic_samples(frame), ir_frame_advanced_blend(frame), ir_frame_depth_bounds(frame), ir_frame_device_indirect(frame), ir_frame_statistics(frame), true);
      if (module) break;
      if (admitted && usable) {
         module = generic;
         atomic_store(&screen->generic_used, true);
         ir_hip_module_reference(module);
         if (ir_debug(IR_DEBUG_COMPILE))
            mesa_logi("compile: generic cold-demand execution\n");
         break;
      }
      if (!pending_generic) {
         admitted = false;
         continue;
      }
      /* Both compilers signal the same condition. Do not wait serially for the
       * generic job, nor spin while an exact shader module is becoming ready. */
      mtx_lock(&screen->completion_mutex);
      while (serial == screen->completion_serial)
         u_cnd_monotonic_wait(&screen->completion, &screen->completion_mutex);
      mtx_unlock(&screen->completion_mutex);
   }
   ir_hip_module_destroy_complete(frame->module);
   frame->module = module;
   memcpy(frame->module_key, key, sizeof(key));
}

static bool
ir_epoch_target_equal(const struct ir_cmd_draw *a, const struct ir_cmd_draw *b)
{
   if (a->depth != b->depth || a->state.width != b->state.width ||
       a->state.height != b->state.height || a->state.nr_cbufs != b->state.nr_cbufs ||
       a->state.sample_count != b->state.sample_count ||
       a->state.sample_locations != b->state.sample_locations ||
       a->sample_locations != b->sample_locations ||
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
ir_epoch_dependency(struct ir_frame *frame, const struct ir_cmd_draw *target,
                    const struct ir_cmd_draw *draw)
{
   /* Vertex/setup work for a later draw cannot run ahead of earlier fragment
    * memory writes. Keep memory-writing draws isolated, conservatively, even
    * when the framebuffer itself is unchanged.
    */
   if (target->state.writes_memory || draw->state.writes_memory)
      return true;
   for (unsigned i = draw->read_start; i < draw->read_end; i++) {
      struct ir_resource_use res =
         *util_dynarray_element(&frame->stream.resources, struct ir_resource_use, i);
      if (ir_resource_use_alias(&res, &target->depth_resource))
         return true;
      for (unsigned rt = 0; rt < target->state.nr_cbufs; rt++) {
         if (ir_resource_use_alias(&res, &target->color_resources[rt]))
            return true;
      }
   }
   return false;
}

static int
ir_clear_target(const struct ir_cmd_draw *target, uint64_t address)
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
ir_epoch_clear_compatible(struct ir_frame *frame, struct ir_cmd *clear,
                          const struct ir_cmd_draw *target)
{
   const struct ir_hip_clear_record *records =
      ir_frame_data(frame, clear->clear.offset);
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
   if (*size > SIZE_MAX - (IR_EXEC_SCRATCH_ALIGN - 1) || bytes > SIZE_MAX - align64(*size, IR_EXEC_SCRATCH_ALIGN))
      ir_reject("epoch scratch overflow");
   size_t offset = align64(*size, IR_EXEC_SCRATCH_ALIGN);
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

/* Offer one resident raster wave-set, shared by independent planes. Short
 * tiles use fewer waves per block, so they need correspondingly more workers. */
static unsigned
ir_vb_replay_grid(struct ir_hip *hip, unsigned threads, unsigned cameras, unsigned tiles)
{
   const struct ir_target *target = ir_hip_target(hip);
   unsigned waves = MAX2(ir_hip_compute_units(hip), 1) *
                    MAX2(target->simds_per_cu, 1) *
                    MAX2(ir_target_waves_per_eu(target, IR_KERNEL_RASTER), 1);
   unsigned block_waves = DIV_ROUND_UP(threads, MAX2(target->wave_size, 1));
   return MIN2(tiles, MAX2(DIV_ROUND_UP(waves, block_waves * cameras), 1));
}

/* Largest tile within the LDS budget that still leaves enough tiles to fill
 * the device; small or multisampled targets keep 16x2 tiles. */
static unsigned
ir_raster_tile_height(unsigned width, unsigned height, unsigned words)
{
   unsigned th = IR_RASTER_TILE_HEIGHT;
   while (th > 2 && (ir_raster_tile_bytes(words, th) > IR_RASTER_TILE_LDS_BYTES ||
                     (size_t)DIV_ROUND_UP(width, 16) * DIV_ROUND_UP(height, th) < 8192))
      th /= 2;
   while (th > 1 && ir_raster_tile_bytes(words, th) > IR_RASTER_TILE_LDS_BYTES)
      th /= 2;
   return th;
}

static void
ir_epoch_storage(struct ir_frame *frame, struct ir_epoch *epoch, size_t *scratch)
{
   epoch->primitive_offset = ir_scratch_alloc(scratch,
      (size_t)epoch->primitives * sizeof(struct ir_primitive));
   struct ir_bins *bins = &epoch->bins;
   bins->count = MIN2(epoch->primitives, IR_BIN_BATCH);
   bins->chunks = DIV_ROUND_UP(bins->count, IR_BIN_CHUNK);
   unsigned color_words = 0;
   for (unsigned rt = 0; rt < epoch->target->state.nr_cbufs; rt++)
      color_words += MAX2(DIV_ROUND_UP(epoch->target->state.cbufs[rt].bytes, 4), 1);
   bins->tile_words = (color_words + 2) * epoch->target->state.sample_count + epoch->target->state.nr_cbufs;
   bins->tile_height = ir_raster_tile_height(epoch->target->state.width, epoch->target->state.height,
                        bins->tile_words);
   if (ir_raster_tile_bytes(bins->tile_words, bins->tile_height) > IR_RASTER_TILE_LDS_BYTES)
      ir_reject("tile storage budget");
   bins->tiles_x = DIV_ROUND_UP(epoch->target->state.width, 16);
   bins->tiles_y = DIV_ROUND_UP(epoch->target->state.height, bins->tile_height);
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
   epoch->bin_ranges = epoch->target->state.layers == 1 ?
      MIN2(DIV_ROUND_UP(epoch->primitives, IR_BIN_BATCH), IR_BIN_MAX_RANGES) : 1;
   size_t range_bytes = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(sizes); i++) {
      epoch->bin_strides[i] = align64(sizes[i], IR_EXEC_SCRATCH_ALIGN);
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
      epoch->bin_offsets[i] = ir_scratch_alloc(scratch, epoch->bin_strides[i] * epoch->bin_ranges);
   frame->scratch_bytes = MAX2(frame->scratch_bytes, *scratch);
   epoch->planes = ir_frame_derived_alloc(frame, NULL,
      (size_t)DIV_ROUND_UP(epoch->primitives, IR_BIN_BATCH) * epoch->target->state.layers *
      sizeof(struct ir_frame_plane));
}

/* Soft scratch target at draw boundaries; mid-draw splits only where the
 * draw would otherwise abort (32-bit primitive overflow) or where a single draw's own
 * instances exceed the budget. Clears do not count as other draws. */
static bool
ir_epoch_instance_fits(const struct ir_epoch *epoch, bool first_in_draw,
                       bool only_this_draw, unsigned command_count, size_t scratch,
                       size_t instance_scratch, const struct ir_cmd_draw *d)
{
   if (d->state.triangle_count > UINT_MAX - epoch->primitives)
      return false;
   if (!command_count)
      return true;
   if (first_in_draw && !only_this_draw) /* Old draw-boundary post-check. */
      return scratch <= IR_EPOCH_SCRATCH_BUDGET;
   if (only_this_draw) /* Single draw exceeding budget. */
      return instance_scratch <= IR_EPOCH_SCRATCH_BUDGET -
                                MIN2(scratch, IR_EPOCH_SCRATCH_BUDGET) ||
             scratch == 0;
   return true; /* Later draw: never split mid-draw. */
}

/* Conservative draw-level frustum culling only skips work whose every
 * triangle setup would discard: single-instance, direct, plain VS draws with
 * a proven affine position, no observable side effects (queries, statistics,
 * transform feedback, memory writes), no user clip/cull distances or layered
 * output, and the full-precision triangle path. Returns location + 1. */
static unsigned
ir_draw_cull_input(const struct ir_cmd_draw *d, const struct ir_epoch_command *c)
{
   const struct ir_raster_state *s = &c->state;
   if (ir_debug(IR_DEBUG_NO_DRAW_CULL) || !d->program->vs || d->program->gs ||
       d->program->tes || d->program->tcs || d->indirect || d->device_indirect ||
       d->stream_output || d->restart || d->instances != 1 || d->statistics || c->statistics ||
       !d->program->vs->resources.position_affine_input || !d->program->vs->cull_source ||
       d->program->vs->resources.writes_memory ||
       (d->program->fs && d->program->fs->resources.writes_memory) ||
       s->writes_memory || s->occlusion || s->generated_primitives || s->multiview ||
       s->layered || s->layers != 1 || s->clip_plane_enable || s->cull_distance_count ||
       s->primitive_kind != IR_PRIMITIVE_TRIANGLE ||
       s->fill_front != IR_POLYGON_MODE_FILL || s->fill_back != IR_POLYGON_MODE_FILL ||
       s->rasterizer_discard || c->continuation || c->gs_vertices || c->tess_patches ||
       s->position_slot != VARYING_SLOT_POS)
      return 0;
   return d->program->vs->resources.position_affine_input;
}

/* Setup rejects triangles outside the depth planes, but its guard band lets
 * triangles beyond x/y = +-w reach raster, which then clips only to the
 * scissor. Those planes are exact culls only when viewport 0 covers the
 * whole render target. */
static unsigned
ir_draw_cull_planes(const struct ir_raster_state *s)
{
   unsigned planes = 0x30;
   float x0 = s->viewport_translate[0] - fabsf(s->viewport_scale[0]);
   float x1 = s->viewport_translate[0] + fabsf(s->viewport_scale[0]);
   float y0 = s->viewport_translate[1] - fabsf(s->viewport_scale[1]);
   float y1 = s->viewport_translate[1] + fabsf(s->viewport_scale[1]);
   if (x0 <= 0.f && y0 <= 0.f && x1 >= (float)s->width && y1 >= (float)s->height)
      planes |= 0xf;
   return planes;
}

/* A single depth winner must also replace every color component any earlier
 * fragment could have written. Keep the epoch's effective write set identical. */
static bool
ir_vb_draw_safe(const struct ir_cmd_draw *d, const struct ir_cmd_draw *target,
                bool allow_depthless)
{
   const struct ir_raster_state *s = &d->state;
   if (!d->program->fs || !d->program->fs->resources.vb_safe ||
       d->program->gs || d->program->tes || d->program->tcs ||
       d->indirect || d->device_indirect || d->stream_output || d->statistics ||
       s->rasterizer_discard ||
       s->primitive_kind != IR_PRIMITIVE_TRIANGLE ||
       s->fill_front != IR_POLYGON_MODE_FILL || s->fill_back != IR_POLYGON_MODE_FILL ||
       s->sample_count != 1 || s->per_sample || !(s->sample_mask & 1) || s->layers != 1 ||
       (s->stencil_enable && s->stencil_bytes) || s->occlusion ||
       s->alpha_enable || s->alpha_to_coverage || s->alpha_to_one ||
       s->depth_output || s->writes_memory || s->early_fragment_tests ||
       (s->clip_plane_enable & IR_DEPTH_BOUNDS_ENABLE) ||
       s->polygon_stipple_enable || s->line_stipple_factor ||
       s->logicop_enable || s->width > 32768 || s->height > 32768)
      return false;
   if (d->depth) {
      if (!s->depth_layers || !s->depth_format || !s->depth_test || !s->depth_write ||
          (s->depth_func != IR_FUNC_LESS && s->depth_func != IR_FUNC_LEQUAL) ||
          s->depth_func != target->state.depth_func)
         return false;
   } else if (!allow_depthless || target->depth || s->depth_format ||
              s->depth_layers || s->stencil_bytes) {
      return false;
   }
   bool color_write = false;
   for (unsigned rt = 0; rt < s->nr_cbufs; rt++) {
      const struct ir_color_state *c = &s->cbufs[rt];
      const struct ir_color_state *tc = &target->state.cbufs[rt];
      unsigned mask = (s->color_outputs & (1u << rt)) && c->address ? c->mask : 0;
      unsigned target_mask = (target->state.color_outputs & (1u << rt)) && tc->address ? tc->mask : 0;
      if (mask != target_mask || (mask && (c->blend_enable || c->advanced_blend)))
         return false;
      color_write |= mask != 0;
   }
   /* Visibility keys cover the entire target. Without effective color writes,
    * deferred shading saves no color work to offset that extra raster pass.
    * Shader outputs alone do not suffice: shadow shaders can export a color
    * even when the framebuffer has no color attachments. */
   return color_write;
}

/* A plain direct triangle-list command whose setup takes viewport 0 and only
 * the unclipped tests of ir_cull_rejects (no clip/cull distances, queries,
 * unfilled modes or per-primitive outputs): ir_vertex_triangles_kernel may
 * shade it per setup group and skip groups setup would reject entirely. */
static bool
ir_vertex_triangles_command(struct ir_frame *frame, const struct ir_epoch_command *c)
{
   const struct ir_raster_state *s = &c->state;
   STATIC_ASSERT(VARYING_SLOT_POS == 0);
   if (c->indirect || c->device_draw || c->restart || c->gs_vertices || c->tess_patches ||
       c->continuation || c->clear || c->stream_output || c->statistics ||
       c->device_vertex_state || c->indices || c->tess_batch || c->fs_split_queue || !c->vs)
      return false;
   if (s->primitive_kind != IR_PRIMITIVE_TRIANGLE || s->fill_front != IR_POLYGON_MODE_FILL ||
       s->fill_back != IR_POLYGON_MODE_FILL || s->rasterizer_discard ||
       s->cull_distance_count || s->clip_plane_enable || s->multiview || s->layered ||
       s->viewport_slot || s->generated_primitives || s->position_slot != VARYING_SLOT_POS ||
       !(s->output_mask & 1) || s->writes_memory)
      return false;
   const struct ir_vertex_state *v = ir_frame_data(frame, c->vertex_state);
   return v->mode == MESA_PRIM_TRIANGLES && !v->restart && v->count == 3 * c->count;
}

static bool
ir_prepare_epochs(struct ir_frame *frame, struct util_dynarray *epochs,
                  struct util_dynarray *variants, bool allow_fs_split, bool allow_vb,
                  bool allow_depthless, bool allow_depth_atomic)
{
   unsigned total = util_dynarray_num_elements(&frame->stream.commands, struct ir_cmd);
   for (unsigned first = 0, first_instance = 0; first < total;) {
      struct ir_cmd *head = util_dynarray_element(&frame->stream.commands, struct ir_cmd, first);
      struct ir_cmd_draw *target = (head->type == IR_CMD_DRAW) ? &head->d : NULL;
      if (!target && head->type == IR_CMD_CLEAR && first + 1 < total) {
         struct ir_cmd *next = util_dynarray_element(&frame->stream.commands, struct ir_cmd, first + 1);
         if ((next->type == IR_CMD_DRAW) && !next->d.state.depth_only &&
             !(allow_vb && ir_vb_draw_safe(&next->d, &next->d, allow_depthless)) &&
             !next->d.device_indirect && ir_epoch_clear_compatible(frame, head, &next->d) &&
             !ir_epoch_dependency(frame, &next->d, &next->d))
            target = &next->d;
      }
      struct ir_epoch *epoch = util_dynarray_grow(epochs, struct ir_epoch, 1);
      if (!epoch)
         ir_reject("epoch allocation");
      *epoch = (struct ir_epoch){.target = target,
         .vb = allow_vb && !frame->stream.statistics && target && ir_vb_draw_safe(target, target, allow_depthless),
         .vb_shade = target && target->program->fs};
      if (head->type == IR_CMD_BARRIER) {
         epoch->barrier = true;
         first++;
         continue;
      }
      if (head->type == IR_CMD_COPY || head->type == IR_CMD_FILL || head->type == IR_CMD_WAIT_VALUE || head->type == IR_CMD_BLIT || head->type == IR_CMD_RESOLVE ||
          head->type == IR_CMD_TIMESTAMP || head->type == IR_CMD_QUERY) {
         epoch->transfer = head;
         first++;
         continue;
      }
      if ((head->type == IR_CMD_DISPATCH)) {
         epoch->compute = head;
         first++;
         continue;
      }
      if (!target) {
         epoch->clear = head;
         first++;
         continue;
      }
      if (target->device_indirect) {
         epoch->transfer = head;
         epoch->target = NULL;
         unsigned end = first + 1;
         while (end < total) {
            struct ir_cmd *next = util_dynarray_element(&frame->stream.commands, struct ir_cmd, end);
            if (next->type != IR_CMD_DRAW || !next->d.device_indirect ||
                target->program->vs != next->d.program->vs ||
                target->program->fs != next->d.program->fs ||
                target->program->gs != next->d.program->gs ||
                target->program->tcs != next->d.program->tcs ||
                target->program->tes != next->d.program->tes ||
                target->draw_id_offset != next->d.draw_id_offset ||
                ((const struct ir_ubo_table *)ir_frame_data(frame, target->ubos[0]))->sizes[0] !=
                   ((const struct ir_ubo_table *)ir_frame_data(frame, next->d.ubos[0]))->sizes[0] ||
                !ir_epoch_target_equal(target, &next->d) ||
                (frame->stream.statistics && target->statistics != next->d.statistics) || ir_epoch_dependency(frame, target, &next->d))
               break;
            end++;
         }
         epoch->device_draw_count = end - first;
         first = end;
         continue;
      }
      struct util_dynarray commands = UTIL_DYNARRAY_INIT;
      struct util_dynarray vertex_work = UTIL_DYNARRAY_INIT;
      struct util_dynarray geometry_work = UTIL_DYNARRAY_INIT;
      struct util_dynarray tess_work = UTIL_DYNARRAY_INIT;
      struct util_dynarray setup_work = UTIL_DYNARRAY_INIT;
      struct util_dynarray cull_draws = UTIL_DYNARRAY_INIT;
      unsigned epoch_cull_vertices = 0, epoch_cull_work = 0;
      size_t scratch = 0;
      unsigned end = first, resume_instance = 0;
      bool instance_oom = false, epoch_has_other_draw = false;
      for (; end < total; end++) {
         /* Attachment reads must complete before later draws or clears can
          * overwrite those targets, even when the framebuffer is unchanged. */
         if (end != first && ir_epoch_dependency(frame, target, target))
            break;
         struct ir_cmd *cmd = util_dynarray_element(&frame->stream.commands, struct ir_cmd, end);
         if (((target->state.depth_only || (allow_vb && epoch->vb)) && cmd->type == IR_CMD_CLEAR) ||
             cmd->type == IR_CMD_DISPATCH || cmd->type == IR_CMD_BARRIER ||
             cmd->type == IR_CMD_COPY || cmd->type == IR_CMD_FILL || cmd->type == IR_CMD_WAIT_VALUE || cmd->type == IR_CMD_BLIT || cmd->type == IR_CMD_RESOLVE ||
             cmd->type == IR_CMD_TIMESTAMP || cmd->type == IR_CMD_QUERY)
            break;
         if ((cmd->type == IR_CMD_DRAW)) {
            struct ir_cmd_draw *d = &cmd->d;
            if (d->device_indirect)
               break;
            if (target->state.depth_only != d->state.depth_only ||
                (end != first && (target->stream_output || d->stream_output)) ||
                !ir_epoch_target_equal(target, d) ||
                (frame->stream.statistics && target->statistics != d->statistics) ||
                (end != first && ir_epoch_dependency(frame, target, d)))
               break;
            /* Chunked tessellation GS commands own an epoch; output and setup
             * storage can then be reused without disturbing neighboring draws.
             */
            if (end != first && d->program->tes)
               break;
            epoch->vb &= ir_vb_draw_safe(d, target, allow_depthless);
            epoch->vb_shade &= d->program->fs != NULL;
            unsigned start_instance = end == first ? first_instance : 0;
            /* Evaluate over the complete draw, not a single instance or epoch
             * fragment. One worst-case patch fits the 8192-point arena.
             * Indirect draws retain their GPU decode/continuation path. */
            unsigned tess_width = !d->program->tes ? 1 :
               d->program->tes->nir->info.tess.point_mode ? 1 :
               d->program->tes->nir->info.tess._primitive_mode ==
                  TESS_PRIMITIVE_ISOLINES ? 2 : 3;
            unsigned gs_cost = d->program->gs ?
               MAX2(d->program->gs->nir->info.gs.vertices_out, 1) *
               d->program->gs->nir->info.gs.invocations : 1;
            unsigned tess_capacity = d->program->gs ?
               MIN2(d->state.vertex_count,
                    MAX2(1u, IR_BIN_BATCH / gs_cost) * gs_cost) / gs_cost :
               24576 / tess_width;
            uint64_t draw_patches = (uint64_t)d->input_primitives * d->instances;
            bool tess_one_chunk = draw_patches * IR_TESS_ARENA_POINTS <= IR_TESS_ARENA_POINTS &&
               draw_patches * (24576 / tess_width) <= tess_capacity;
            bool tess_fast = tess_one_chunk ||
               draw_patches <= IR_TESS_BATCH_MIN_PATCHES;
            bool tess_batched = d->program->tes && !d->indirect && !tess_fast;
            struct ir_epoch_command tess_storage = {0};
            bool have_tess_storage = false;
            for (unsigned instance = start_instance; instance < d->instances; instance++) {
               /* Candidate allocations only advance a temporary cursor. */
               size_t instance_end = scratch;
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
                  output_capacity = IR_TESS_ARENA_POINTS;
                  primitive_capacity = 24576 / width;
               }
               if (d->program->tes && d->program->gs) {
                  output_capacity = MIN2(output_capacity,
                     MAX2(1u, IR_BIN_BATCH / gs_output_per_primitive) *
                     gs_output_per_primitive);
                  primitive_capacity = output_capacity;
               }
               struct ir_epoch_command c = {
                   .state = d->state,
                   .sample_locations = d->sample_locations,
                   .vertex_state = d->vertex_state,
                   .indices = d->indices, .edge_masks = d->edge_masks,
                   .stream_output = d->stream_output,
                   .viewports = d->viewports,
                   .stream_output_result =
                       d->stream_output && !(tess_batched && have_tess_storage)
                           ? ir_scratch_alloc(
                                 &instance_end,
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
               if (tess_batched && have_tess_storage) {
                  c.output = tess_storage.output;
                  c.stream_output_result = tess_storage.stream_output_result;
               } else {
                  c.output = ir_scratch_alloc(&instance_end,
                     (size_t)output_capacity * c.state.output_stride * 16);
               }
               if (d->program->tes) {
                  c.tess_evaluation = tess_batched && have_tess_storage ?
                      tess_storage.tess_evaluation :
                      c.gs_vertices
                          ? ir_scratch_alloc(&instance_end,
                                             (size_t)IR_TESS_ARENA_POINTS * IR_MAX_SLOTS * 16)
                          : c.output;
                  nir_shader *tes = d->program->tes->nir,
                             *tcs =
                                 d->program->tcs ? d->program->tcs->nir : NULL;
                  c.tess_patches = d->input_primitives;
                  if (d->restart || d->indirect)
                     c.tess_patch_map = ir_scratch_alloc(
                         &instance_end,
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
                  c.tess_ccw = tes->info.tess.ccw ^ d->tess_flip_winding;
                  memcpy(c.tess_outer, d->tess_outer, sizeof(c.tess_outer));
                  memcpy(c.tess_inner, d->tess_inner, sizeof(c.tess_inner));
                  c.vs_output = ir_scratch_alloc(
                      &instance_end, (size_t)d->input_vertices * IR_MAX_SLOTS * 16);
                  c.tess_vs = ir_scratch_alloc(
                      &instance_end, (size_t)d->input_vertices *
                                    util_bitcount64(c.vs_outputs) * 16);
                  c.tess_control = ir_scratch_alloc(
                      &instance_end, (size_t)c.tess_patches * c.tess_stride * 4);
                  c.tess_vertex_offsets =
                      ir_scratch_alloc(&instance_end, ((size_t)c.tess_patches + 1) *
                                                     sizeof(unsigned));
                  c.tess_counts =
                      ir_scratch_alloc(&instance_end, (size_t)c.tess_patches * 4);
                  c.tess_allocs =
                      ir_scratch_alloc(&instance_end, (size_t)c.tess_patches * 4);
                  c.tess_coords = tess_batched && have_tess_storage ?
                      tess_storage.tess_coords :
                      ir_scratch_alloc(&instance_end, (size_t)IR_TESS_ARENA_POINTS * 8);
                  c.tess_indices = tess_batched && have_tess_storage ?
                      tess_storage.tess_indices :
                      ir_scratch_alloc(&instance_end, (size_t)24576 * 4);
                  if (c.gs_vertices) {
                     unsigned width = c.tess_points        ? 1
                                      : c.tess_domain == 2 ? 2
                                                           : 3;
                     c.gs_primitives = c.tess_patches * (24576 / width);
                     c.tess_patch_group = true;
                     c.continuation = ir_scratch_alloc(
                         &instance_end, sizeof(struct ir_epoch_continuation));
                     unsigned input_capacity =
                         c.count / (c.gs_vertices * c.gs_invocations);
                     c.continuation_chunks =
                         c.tess_patches *
                         DIV_ROUND_UP(24576 / width, input_capacity);
                     c.continuation_first = epoch->continuation_chunks;
                  } else {
                     c.tess_patch_group = true;
                     c.continuation = ir_scratch_alloc(
                         &instance_end, sizeof(struct ir_epoch_continuation));
                     c.continuation_first = epoch->continuation_chunks;
                     c.continuation_chunks = c.tess_patches;
                  }
                  if (!c.gs_vertices && c.stream_output) {
                     c.generated = tess_batched && have_tess_storage ?
                         tess_storage.generated :
                         ir_scratch_alloc(&instance_end, (size_t)c.count * 4);
                  }
               }
               /* A clipped convex triangle gains at most one vertex per plane.
                * Native points/lines retain one setup record, regardless of clipping.
                */
               c.triangle_capacity = c.state.primitive_kind == IR_PRIMITIVE_TRIANGLE ?
                  5 + !!c.state.depth_clip_near + !!c.state.depth_clip_far +
                  util_bitcount(c.state.clip_plane_enable & 0xffu) : 1;
               if (c.state.primitive_kind == IR_PRIMITIVE_TRIANGLE &&
                   (c.state.fill_front != IR_POLYGON_MODE_FILL || c.state.fill_back != IR_POLYGON_MODE_FILL))
                  c.triangle_capacity += 2; /* Boundary has n edges, fan has n-2 triangles. */
               c.triangle_offset = tess_batched && have_tess_storage ?
                  tess_storage.triangle_offset : ir_scratch_alloc(&instance_end,
                  (size_t)c.count * c.triangle_capacity * sizeof(struct ir_setup_triangle));
               if (d->restart && !d->program->tes) {
                  c.restart = ir_scratch_alloc(&instance_end,
                     sizeof(unsigned) * (1 + (size_t)(c.gs_vertices ? c.gs_primitives : c.count) *
                                          3));
               }
               if (c.gs_vertices) {
                  c.gs_indices = tess_batched && have_tess_storage ? tess_storage.gs_indices :
                     ir_scratch_alloc(&instance_end, (size_t)c.count * 3 * sizeof(uint32_t));
                  c.gs_streams = tess_batched && have_tess_storage ? tess_storage.gs_streams :
                     ir_scratch_alloc(&instance_end, (size_t)c.count * sizeof(unsigned));
                  if (c.stream_output)
                     c.generated = tess_batched && have_tess_storage ? tess_storage.generated :
                        ir_scratch_alloc(&instance_end, (size_t)c.count * sizeof(unsigned));
                  if (!c.tess_patches)
                     c.vs_output =
                         ir_scratch_alloc(&instance_end, (size_t)d->input_vertices *
                                                        IR_MAX_SLOTS * 16);
               }
               if (d->indirect) {
                  c.indirect = d->indirect;
                  c.fetch = ir_scratch_alloc(&instance_end,
                                             (size_t)IR_INDIRECT_BATCH *
                                                 (c.tess_patches  ? c.tess_input
                                                  : c.gs_vertices ? c.gs_inputs
                                                                  : 3) *
                                                 sizeof(unsigned));
                  if (!c.gs_vertices && !c.tess_patches)
                     c.generated = ir_scratch_alloc(&instance_end, IR_INDIRECT_BATCH * 2 * sizeof(unsigned));
               }
               if (!ir_epoch_instance_fits(epoch, instance == start_instance,
                                           !epoch_has_other_draw, index, scratch,
                                           instance_end - scratch, d)) {
                  resume_instance = instance;
                  /* A single instance cannot be split: this is honest OOM. */
                  instance_oom = index == 0;
                  goto epoch_complete;
               }
               scratch = instance_end;
               epoch->line_stipple |= d->state.line_stipple_factor &&
                  (d->state.primitive_kind == IR_PRIMITIVE_LINE ||
                   d->state.fill_front == IR_POLYGON_MODE_LINE ||
                   d->state.fill_back == IR_POLYGON_MODE_LINE);
               epoch->tess_patch_group |= c.tess_patch_group;
               /* Batched counts come from the window pack, not the potentially
                * overflowing sum of per-instance worst-case continuations. */
               if (tess_batched)
                  epoch->continuation_chunks = 1;
               else
                  epoch->continuation_chunks += c.continuation_chunks;
               epoch->restart |= d->restart && !d->program->tes;
               if (c.indirect)
                  epoch->indirect = c.indirect;
               if (d->program->tes)
                  for (unsigned patch = 0;
                       patch < (c.tess_patch_group ? 1u : c.tess_patches);
                       patch++)
                     util_dynarray_append(
                         &tess_work, ((struct ir_epoch_work){index, patch}));
               if (c.gs_vertices && !(tess_batched && have_tess_storage))
                  ir_epoch_work_append(
                      &geometry_work, index,
                      (c.continuation ? c.count / c.gs_vertices
                                      : c.gs_primitives * c.gs_invocations));
               if (!(tess_batched && have_tess_storage)) {
                  epoch->primitives += c.count;
                  ir_epoch_work_append(&setup_work, index, c.count);
               } else {
                  c.first = tess_storage.first;
               }
               if (tess_batched) {
                  if (!have_tess_storage) {
                     epoch->tess_batched = true;
                     epoch->tess_batch.command_first = index;
                     epoch->tess_batch.patches = c.tess_patches;
                     tess_storage = c;
                     have_tess_storage = true;
                  }
                  epoch->tess_batch.command_count++;
               }
               if (frame->stream.statistics) c.statistics = d->statistics;
               unsigned cull_input = allow_vb ? ir_draw_cull_input(d, &c) : 0;
               unsigned cull_planes = ir_draw_cull_planes(&c.state);
               if (cull_input && cull_planes && !(tess_batched && have_tess_storage)) {
                  /* Accumulators upload empty with every frame. The setup
                   * entries just appended for this command are its own. */
                  unsigned setup_count = DIV_ROUND_UP(c.count, 256);
                  struct ir_cull_draw draw = {
                     .command = index, .input = cull_input, .planes = cull_planes,
                     .vertex_first = util_dynarray_num_elements(&vertex_work, struct ir_epoch_work),
                     .vertex_count = DIV_ROUND_UP(d->input_vertices, 256),
                     .setup_first = util_dynarray_num_elements(&setup_work, struct ir_epoch_work) - setup_count,
                     .setup_count = setup_count,
                     .lo = {~0u, ~0u, ~0u},
                  };
                  struct ir_cull_draw *slot = util_dynarray_grow(&cull_draws, struct ir_cull_draw, 1);
                  if (!slot)
                     ir_reject("draw cull allocation");
                  *slot = draw;
                  epoch_cull_vertices = MAX2(epoch_cull_vertices, d->input_vertices);
                  epoch_cull_work = MAX2(epoch_cull_work, MAX3(draw.vertex_count, draw.setup_count,
                                                              DIV_ROUND_UP(c.count, 256)));
               }
               ir_epoch_append_command(&commands, &c);
               ir_epoch_work_append(&vertex_work, index, d->input_vertices);
            }
            if (start_instance < d->instances)
               epoch_has_other_draw = true;
            if (d->program->tes) {
               end++;
               break;
            }
         } else {
            if (!ir_epoch_clear_compatible(frame, cmd, target))
               break;
            const struct ir_hip_clear_record *records =
               ir_frame_data(frame, cmd->clear.offset);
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
               if (frame->stream.statistics) command.statistics = target->statistics;
               memcpy(command.c.value, c->value, sizeof(command.c.value));
               memcpy(command.c.mask, c->mask, sizeof(command.c.mask));
               ir_epoch_append_command(&commands, &command);
               ir_epoch_work_append(&setup_work, index, 1);
            }
         }
      }
epoch_complete:
      if (!instance_oom) {
         if (epoch->tess_batched) {
            struct ir_epoch_command *c = util_dynarray_element(
               &commands, struct ir_epoch_command, epoch->tess_batch.command_first);
            unsigned width = c->tess_points ? 1 : c->tess_domain == 2 ? 2 : 3;
            unsigned capacity = c->gs_vertices ?
               c->count / (c->gs_vertices * c->gs_invocations) : c->count;
            epoch->tess_batch_offset = ir_scratch_alloc(&scratch, sizeof(struct ir_tess_batch));
            epoch->tess_batch.elements = ir_scratch_alloc(
               &scratch, IR_TESS_WINDOW * sizeof(struct ir_tess_element));
            epoch->tess_batch.chunks = ir_scratch_alloc(&scratch,
               (size_t)IR_TESS_WINDOW * DIV_ROUND_UP(24576 / width, capacity) *
               sizeof(struct ir_tess_chunk));
            util_dynarray_foreach(&commands, struct ir_epoch_command, command)
               command->tess_batch = epoch->tess_batch_offset;
         }
         epoch->depth_only = commands.size != 0;
         util_dynarray_foreach(&commands, struct ir_epoch_command, command)
            epoch->depth_only &= !command->clear && command->state.depth_only;
         epoch->commands = ir_frame_derived_alloc(frame, commands.data, commands.size);
         epoch->command_count = util_dynarray_num_elements(&commands, struct ir_epoch_command);
         epoch->vertex_groups = util_dynarray_num_elements(&vertex_work, struct ir_epoch_work);
         epoch->geometry_groups = util_dynarray_num_elements(&geometry_work, struct ir_epoch_work);
         epoch->setup_groups = util_dynarray_num_elements(&setup_work, struct ir_epoch_work);
         epoch->vertex_work = ir_frame_derived_alloc(frame, vertex_work.data, vertex_work.size);
         epoch->geometry_work = ir_frame_derived_alloc(frame, geometry_work.data, geometry_work.size);
         epoch->tess_groups =
             util_dynarray_num_elements(&tess_work, struct ir_epoch_work);
         epoch->tess_work = ir_frame_derived_alloc(frame, tess_work.data, tess_work.size);
         epoch->setup_work = ir_frame_derived_alloc(frame, setup_work.data, setup_work.size);
         /* The cull pass costs a few launches per epoch, which only a large
          * eligible draw repays; with one present, every eligible draw of the
          * epoch is tested. */
         epoch->cull_count = epoch_cull_vertices >= IR_CULL_MIN_VERTICES ?
            util_dynarray_num_elements(&cull_draws, struct ir_cull_draw) : 0;
         if (epoch->cull_count) {
            /* Records, then room for the launch's owner refs. */
            size_t tables = epoch->cull_count * sizeof(struct ir_cull_ref);
            if (!util_dynarray_grow_bytes(&cull_draws, tables, 1))
               ir_reject("draw cull allocation");
            memset((uint8_t *)cull_draws.data + cull_draws.size - tables, 0, tables);
            epoch->cull_draws = ir_frame_derived_alloc(frame, cull_draws.data, cull_draws.size);
            epoch->cull_vertices = epoch_cull_vertices;
            epoch->cull_work = epoch_cull_work;
         }
         ir_epoch_storage(frame, epoch, &scratch);
         if (!ir_rdebug(IR_RDEBUG_NO_VERTEX_TRIANGLES) && !epoch->tess_groups && !epoch->geometry_groups &&
             !epoch->indirect && !epoch->device_draw_count && !epoch->restart) {
            struct ir_epoch_command *cmds = ir_frame_data(frame, epoch->commands);
            unsigned flagged = 0;
            for (unsigned i = 0; i < epoch->command_count; i++)
               if (ir_vertex_triangles_command(frame, &cmds[i])) {
                  cmds[i].vertex_triangles = 1;
                  epoch->vertex_triangles = true;
                  flagged++;
               }
            epoch->all_vertex_triangles = flagged && flagged == epoch->command_count;
            if (epoch->vertex_triangles && !ir_rdebug(IR_RDEBUG_NO_SETUP_LIST))
               epoch->setup_list = ir_scratch_alloc(&scratch,
                  ((size_t)epoch->primitives * 2 + 2) * sizeof(uint32_t));
         }
         epoch->vb &= epoch->command_count && epoch->primitives &&
            !epoch->depth_only && !epoch->indirect &&
            !epoch->tess_groups && !epoch->geometry_groups && !epoch->device_draw_count &&
            !epoch->bins.sparse && epoch->bin_ranges >= DIV_ROUND_UP(epoch->primitives, IR_BIN_BATCH);
         struct ir_epoch_command *vb_commands = ir_frame_data(frame, epoch->commands);
         for (unsigned i = 0; i < epoch->command_count; i++)
            epoch->vb &= !vb_commands[i].clear;
         /* A single filled direct primitive has disjoint clipped fan triangles.
          * No other command may observe deferred heavy fragments. Depth/stencil,
          * sample-rate, alpha coverage and queries conservatively use the old path. */
         /* VB already shades helper quads transactionally. Fragment splitting
          * is an alternative for non-VB epochs, not a reason to veto VB. */
         if (!epoch->vb && allow_fs_split && util_dynarray_num_elements(&commands, struct ir_epoch_command) == 1 &&
             !frame->stream.statistics && !target->statistics && !target->indirect &&
             !target->device_indirect && !target->restart && target->instances == 1 &&
             !target->program->gs && !target->program->tes && !target->stream_output &&
             target->state.triangle_count == 1 && target->input_vertices == 3 &&
             target->state.primitive_kind == IR_PRIMITIVE_TRIANGLE &&
             target->state.fill_front == IR_POLYGON_MODE_FILL &&
             target->state.fill_back == IR_POLYGON_MODE_FILL &&
             target->state.sample_count == 1 && target->state.layers == 1 &&
             target->state.width <= 32768 && target->state.height <= 32768 &&
             !target->state.depth_test && !target->state.stencil_enable &&
             !(target->state.clip_plane_enable & IR_DEPTH_BOUNDS_ENABLE) &&
             !target->state.occlusion && !target->state.alpha_enable &&
             !target->state.alpha_to_coverage && !target->state.alpha_to_one &&
             !target->state.per_sample && !target->state.depth_output &&
             !target->state.writes_memory && !ir_epoch_dependency(frame, target, target) &&
             target->program->fs->resources.fs_quad_split) {
            uint64_t pixels = (uint64_t)DIV_ROUND_UP(target->state.width, 2) * DIV_ROUND_UP(target->state.height, 2);
            if (pixels && pixels <= UINT_MAX &&
                pixels <= (SIZE_MAX - sizeof(struct ir_fs_split_queue)) / sizeof(unsigned)) {
               struct ir_epoch_command *c = ir_frame_data(frame, epoch->commands);
               c->fs_split_primitives = epoch->primitive_offset;
               c->fs_split_queue = ir_scratch_alloc(&scratch, sizeof(struct ir_fs_split_queue) +
                  (size_t)pixels * sizeof(unsigned));
               c->fs_split_capacity = pixels;
               c->state.needs_quads = 1;
               epoch->fs_split = true;
            }
         }
         frame->scratch_bytes = MAX2(frame->scratch_bytes, scratch);
         if (epoch->vb) {
            size_t pixels = (size_t)target->state.width * target->state.height;
            epoch->vb_offset = ir_scratch_alloc(&scratch, pixels * sizeof(uint64_t));
            epoch->vb_fallback_offset = ir_scratch_alloc(&scratch,
               ((size_t)epoch->bins.tiles_x * epoch->bins.tiles_y *
                  (ir_debug(IR_DEBUG_NO_COMPACT_REPLAY) ? 1 : 2) + 2) * sizeof(uint32_t));
            epoch->vb_color_offset = ir_scratch_alloc(&scratch,
               pixels * epoch->bins.tile_words * sizeof(uint32_t));
            epoch->vb_depth_offset = ir_scratch_alloc(&scratch, pixels * sizeof(float));
            epoch->vb_work_offset = ir_scratch_alloc(&scratch,
               ((size_t)epoch->bins.tiles_x * epoch->bins.tiles_y + 1) * sizeof(uint64_t));
         }
         /* Stable compaction also bounds depth-only tile loops by surviving
          * setup slots, not submitted capacity. No sparse/device windows or
          * deferred geometry may rewrite counts after this scan. */
         if (epoch->vb || (epoch->depth_only && target->state.layers == 1 &&
                          !epoch->indirect && !epoch->tess_groups &&
                          !epoch->geometry_groups && !epoch->device_draw_count &&
                          !epoch->bins.sparse &&
                          epoch->bin_ranges >= DIV_ROUND_UP(epoch->primitives, IR_BIN_BATCH))) {
            /* Exact scalar depth conversion remains in the kernel. All
             * effective writers must agree on monotonic direction; fragment
             * side effects, discard, queries, and stencil were ruled out by
             * the frontend depth-only proof. D32 is a naturally atomic word. */
            if (epoch->depth_only && !ir_debug(IR_DEBUG_NO_DEPTH_ATOMIC) &&
                target->state.depth_format == 2 && target->state.width <= 16384 &&
                target->state.height <= 16384 && !(target->depth & 3) && !(target->state.depth_stride & 3)) {
               unsigned direction = 0;
               bool safe = true;
               for (unsigned i = 0; i < epoch->command_count; i++) {
                  const struct ir_raster_state *s = &vb_commands[i].state;
                  if (!s->depth_write || s->depth_func == IR_FUNC_NEVER || !(s->sample_mask & 1))
                     continue;
                  unsigned next = s->depth_func == IR_FUNC_LESS || s->depth_func == IR_FUNC_LEQUAL ? 1 :
                     s->depth_func == IR_FUNC_GREATER || s->depth_func == IR_FUNC_GEQUAL ? 2 : 0;
                  safe &= next != 0 && (!direction || direction == next) &&
                     s->primitive_kind == IR_PRIMITIVE_TRIANGLE;
                  direction = next;
               }
               /* The atomic-depth fast path assigns a 16x4 strip per wave.
                * Wave32 retains the ordered depth rasterizer. */
               if (safe && allow_depth_atomic)
                  epoch->depth_atomic = direction;
            }
            size_t groups = DIV_ROUND_UP(epoch->primitives, IR_BIN_CHUNK);
            size_t extra = (size_t)epoch->primitives * sizeof(uint32_t) +
               groups * 2 * sizeof(uint32_t) + sizeof(uint32_t) +
               (size_t)epoch->bin_ranges * sizeof(struct ir_bins) + 6 * IR_EXEC_SCRATCH_ALIGN +
               DIV_ROUND_UP(epoch->primitives, 64) * sizeof(uint64_t) +
               (epoch->depth_atomic ? ((size_t)epoch->primitives + 1) * sizeof(uint64_t) : 0);
            epoch->compact = epoch->primitives > IR_BIN_BATCH &&
               epoch->primitives <= UINT_MAX - IR_BIN_BATCH &&
               !ir_debug(IR_DEBUG_NO_COMPACT_BINS) &&
               ((scratch <= IR_EPOCH_SCRATCH_BUDGET &&
                 extra <= IR_EPOCH_SCRATCH_BUDGET - scratch) ||
                /* Static depth and visibility epochs already retain
                 * capacity-sized storage above the soft draw-boundary budget.
                 * A small sidecar avoids penalizing precisely those large
                 * draws (otherwise every tile walks every 4096-slot range). */
                ((epoch->depth_only || (epoch->vb && !ir_rdebug(IR_RDEBUG_NO_VB_COMPACT_LARGE))) &&
                 extra <= IR_EPOCH_SCRATCH_BUDGET / 64 && scratch <= SIZE_MAX - extra));
            if (epoch->compact) {
               epoch->compact_ids = ir_scratch_alloc(&scratch,
                  (size_t)epoch->primitives * sizeof(uint32_t));
               epoch->compact_counts = ir_scratch_alloc(&scratch, groups * sizeof(uint32_t));
               epoch->compact_offsets = ir_scratch_alloc(&scratch, groups * sizeof(uint32_t));
               epoch->compact_total = ir_scratch_alloc(&scratch, sizeof(uint32_t));
               epoch->bin_live = ir_scratch_alloc(&scratch,
                  (DIV_ROUND_UP(epoch->primitives, 64) + 2) * sizeof(uint64_t));
               epoch->compact_bins = ir_scratch_alloc(&scratch,
                  (size_t)epoch->bin_ranges * sizeof(struct ir_bins));
               if (epoch->depth_atomic)
                  epoch->depth_work_offsets = ir_scratch_alloc(&scratch,
                     ((size_t)epoch->primitives + 2) * sizeof(uint64_t));
            }
            if (epoch->compact)
               epoch->compact_planes = ir_frame_derived_alloc(frame, NULL,
                  (size_t)epoch->bin_ranges * sizeof(struct ir_compact_plane));
            frame->scratch_bytes = MAX2(frame->scratch_bytes, scratch);
         }
      }
      util_dynarray_fini(&commands);
      util_dynarray_fini(&vertex_work);
      util_dynarray_fini(&geometry_work);
      util_dynarray_fini(&tess_work);
      util_dynarray_fini(&setup_work);
      util_dynarray_fini(&cull_draws);
      if (instance_oom)
         return false;
      assert(end > first || resume_instance > first_instance);
      first = end;
      first_instance = resume_instance;
   }
   return true;
}

/* The descriptor array owns each plane's storage/range. A shared x grid is
 * padded to the largest plane; device guards before barriers are uniform.
 */
static bool
ir_bins_prefix(struct ir_frame *frame, void *device_planes,
               unsigned count, unsigned length, bool fine, bool compact)
{
   unsigned blocks = DIV_ROUND_UP(length, IR_BIN_SCAN_BLOCK);
   if (blocks > IR_BIN_SCAN_BLOCK)
      return false;
   bool totals = false;
   void *args[] = {&device_planes, &fine, &totals};
   if (!ir_hip_launch(frame->module, compact ? "ir_bin_prefix_kernel_compact" : "ir_bin_prefix_kernel", MAX2(blocks, 1), 1, count,
                          IR_BIN_CHUNK, 1, 1, 0, args))
      return false;
   if (blocks <= 1)
      return true;
   totals = true;
   void *add_args[] = {&device_planes, &fine};
   return ir_hip_launch(frame->module, compact ? "ir_bin_prefix_kernel_compact" : "ir_bin_prefix_kernel", 1, 1, count,
                            IR_BIN_CHUNK, 1, 1, 0, args) &&
          ir_hip_launch(frame->module, compact ? "ir_bin_prefix_add_kernel_compact" : "ir_bin_prefix_add_kernel",
                            DIV_ROUND_UP(length, IR_BIN_CHUNK), 1, count,
                            IR_BIN_CHUNK, 1, 1, 0, add_args);
}

static bool
ir_bins_build_general(struct ir_frame *frame, void *device_planes,
                      const struct ir_frame_plane *planes, unsigned count,
                      bool fused_bounds, bool compact)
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
   unsigned clear_groups = DIV_ROUND_UP(histogram, IR_BIN_CHUNK);
   if (!ir_hip_launch(frame->module,
                          compact ? "ir_bin_bounds_clear_kernel_compact" :
                          fused_bounds ? "ir_bin_bounds_clear_kernel" : "ir_bin_bounds_kernel",
                          fused_bounds ? MAX2(chunks, clear_groups) : chunks, 1, count,
                          IR_BIN_CHUNK, 1, 1, 0, bounds_args) ||
       (!fused_bounds && !ir_hip_launch(frame->module, "ir_bin_count_clear_kernel",
                                           clear_groups, 1, count,
                                           IR_BIN_CHUNK, 1, 1, 0, bounds_args)) ||
       !ir_hip_launch(frame->module, compact ? "ir_bin_coarse_kernel_compact" : "ir_bin_coarse_kernel", chunks, 1, count,
                          IR_BIN_CHUNK, 1, 1, 0, args) ||
       !ir_bins_prefix(frame, device_planes, count, histogram, false, compact))
      return false;
   scatter = true;
   if (!ir_hip_launch(frame->module, compact ? "ir_bin_coarse_kernel_compact" : "ir_bin_coarse_kernel", chunks, 1, count,
                          IR_BIN_CHUNK, 1, 1, 0, args))
      return false;
   bool sparse = planes[0].bins.sparse;
   if (sparse && !ir_hip_launch(frame->module, "ir_bin_active_regions",
                                   DIV_ROUND_UP(regions, IR_EXEC_BLOCK_THREADS), 1, 1, IR_EXEC_BLOCK_THREADS, 1, 1, 0, bounds_args))
      return false;
   scatter = false;
   if (!ir_hip_launch(frame->module, compact ? "ir_bin_fine_kernel_compact" : "ir_bin_fine_kernel", regions, 1, count,
                          IR_BIN_CHUNK, 1, 1, 0, args) ||
       (!sparse && !ir_bins_prefix(frame, device_planes, count, tiles, true, compact)))
      return false;
   scatter = true;
   if (!ir_hip_launch(frame->module, compact ? "ir_bin_fine_kernel_compact" : "ir_bin_fine_kernel", regions, 1, count,
                          IR_BIN_CHUNK, 1, 1, 0, args))
      return false;
   return true;
}

/* Validation is deliberately synchronous. Copy
 * full allocated ranges, not just live entries, to catch unintended writes too.
 * The reference leaves unused capacity untouched, as does the fused path.
 */
static bool
ir_bins_crosscheck(struct ir_frame *frame, void *device_planes,
                  const struct ir_frame_plane *planes, unsigned count)
{
   struct ir_hip *hip = ir_hip_module_owner(frame->module);
   struct ir_bin_snapshot {
      const void *device;
      void *host;
      size_t bytes;
      const char *name;
   } *snapshots = calloc((size_t)count * 7, sizeof(*snapshots));
   if (!snapshots)
      return false;
   bool ok = true;
   size_t largest = 0;
   for (unsigned i = 0; ok && i < count; i++) {
      const struct ir_bins *b = &planes[i].bins;
      size_t histogram = (size_t)(b->regions_x * b->regions_y + 1) * b->chunks;
      size_t tiles = (size_t)b->tiles_x * b->tiles_y;
      struct ir_bin_snapshot entries[] = {
         {b->bounds, NULL, b->count * sizeof(*b->bounds), "bounds"},
         {b->counts, NULL, histogram * sizeof(*b->counts), "counts"},
         {b->offsets, NULL, (histogram + 1) * sizeof(*b->offsets), "offsets"},
         {b->coarse, NULL, (size_t)b->count * (IR_BIN_MAX_REGIONS + 1) * sizeof(*b->coarse), "coarse/large"},
         {b->tiles, NULL, (tiles + 1) * sizeof(*b->tiles), "tiles"},
         {b->fine, NULL, (size_t)b->count * MIN2(tiles, IR_BIN_MAX_REGIONS * 64u) * sizeof(*b->fine), "fine"},
         {planes[i].error, NULL, sizeof(*planes[i].error), "error"},
      };
      for (unsigned j = 0; ok && j < ARRAY_SIZE(entries); j++) {
         struct ir_bin_snapshot *snapshot = &snapshots[i * 7 + j];
         *snapshot = entries[j];
         largest = MAX2(largest, snapshot->bytes);
         snapshot->host = malloc(MAX2(snapshot->bytes, 1));
         ok = snapshot->host &&
            ir_hip_copy_d2h(hip, snapshot->host, snapshot->device, snapshot->bytes);
      }
   }
   void *reference = ok ? malloc(MAX2(largest, 1)) : NULL;
   ok = ok && reference && ir_bins_build_general(frame, device_planes, planes, count, false, false);
   for (unsigned i = 0; ok && i < count * 7; i++) {
      struct ir_bin_snapshot *snapshot = &snapshots[i];
      ok = ir_hip_copy_d2h(hip, reference, snapshot->device, snapshot->bytes);
      if (ok && memcmp(snapshot->host, reference, snapshot->bytes)) {
         mesa_loge("fused bin mismatch plane=%u buffer=%s\n",
                 i / 7, snapshot->name);
         ok = false;
      }
   }
   for (unsigned i = 0; i < count * 7; i++)
      free(snapshots[i].host);
   free(reference);
   free(snapshots);
   return ok;
}

static bool
ir_bins_build(struct ir_frame *frame, void *device_planes,
              const struct ir_frame_plane *planes, unsigned count, bool compact)
{
   if (planes[0].bins.sparse)
      return ir_bins_build_general(frame, device_planes, planes, count, false, false);
   unsigned threads, shared_bytes;
   ir_hip_block_limits(ir_hip_module_owner(frame->module), &threads, &shared_bytes);
   /* Bound per-thread membership work to one device block's primitive range,
    * and both scan arrays to its queried LDS budget. No architecture constants.
    * The scan itself is wave-size independent and uses the existing scan range.
    */
   bool small = !compact && threads != 0;
   unsigned length = 0;
   for (unsigned i = 0; i < count; i++) {
      const struct ir_bins *b = &planes[i].bins;
      unsigned histogram = (b->regions_x * b->regions_y + 1) * b->chunks;
      unsigned tiles = b->tiles_x * b->tiles_y;
      length = MAX3(length, histogram, tiles);
      small &= !b->sparse && b->count <= MIN2(threads, IR_BIN_SCAN_BLOCK);
   }
   small &= length <= IR_BIN_SCAN_BLOCK &&
            (uint64_t)length * 2 * sizeof(unsigned long long) <= shared_bytes;
   void *args[] = {&device_planes};
   bool ok = small ? ir_hip_launch(frame->module, "ir_bin_small_kernel",
                                      1, 1, count, MIN2(threads, IR_BIN_CHUNK), 1, 1,
                                      length * 2 * sizeof(unsigned long long), args) :
                    ir_bins_build_general(frame, device_planes, planes, count, true, compact);
   if (ok && !compact && ir_debug(IR_DEBUG_COMPILE))
      ok = ir_bins_crosscheck(frame, device_planes, planes, count);
   return ok;
}

/* Slow, one-shot debug census after bins are published. Never enabled in a
 * normal submit; stream copies fence the temporary counter allocation. */
static bool
ir_depth_census(struct ir_frame *frame, const struct ir_epoch *epoch,
                void *original_planes, void *bin_planes)
{
   static bool claimed;
   if (!ir_debug(IR_DEBUG_DEPTH_STATS) || !epoch->depth_only ||
       epoch->primitives < 100000 || epoch->target->state.layers != 1 ||
       epoch->bin_ranges < DIV_ROUND_UP(epoch->primitives, IR_BIN_BATCH) ||
       __atomic_exchange_n(&claimed, true, __ATOMIC_RELAXED))
      return true;
   struct ir_hip *hip = ir_hip_module_owner(frame->module);
   uint64_t host[15] = {0};
   void *stats = ir_hip_alloc(hip, sizeof(host));
   if (!stats) return false;
   unsigned capacity = epoch->primitives;
   void *setup_args[] = {&original_planes, &capacity, &stats};
   void *bin_args[] = {&bin_planes, &stats};
   bool ok = ir_hip_fill_buffer(hip, (uintptr_t)stats, 0, sizeof(host)) &&
      ir_hip_launch(frame->module, "ir_depth_setup_census_kernel",
         DIV_ROUND_UP(capacity, 256), 1, 1, 256, 1, 1, 0, setup_args) &&
      ir_hip_launch(frame->module, epoch->compact ? "ir_depth_bin_census_kernel_compact" :
         "ir_depth_bin_census_kernel", epoch->bins.tiles_x, epoch->bins.tiles_y, 1,
         256, 1, 1, 0, bin_args) && ir_hip_copy_d2h(hip, host, stats, sizeof(host));
   ir_hip_free(hip, stats);
   if (ok) {
      mesa_logi("DEPTH_CENSUS submitted=%u setup_live=%" PRIu64 " setup_fan=%" PRIu64
         " culled=%" PRIu64 " ranges=%u compact=%u fine_refs=%" PRIu64
         " large_tile_refs=%" PRIu64 " strip_candidates=%" PRIu64
         " covered_fragments=%" PRIu64 " nonempty_tiles=%" PRIu64 " max_tile_refs=%" PRIu64 "\n",
         capacity, host[0], host[1], capacity - host[0],
         DIV_ROUND_UP(capacity, IR_BIN_BATCH), epoch->compact,
         host[2], host[3], host[4], host[5], host[6], host[7]);
      mesa_logi("DEPTH_CENSUS tile_refs_hist[0,1-4,5-16,17-64,65-256,257-1024,1025+]=%" PRIu64
         ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",
         host[8], host[9], host[10], host[11], host[12], host[13], host[14]);
   }
   return ok;
}

static bool
ir_tess_submit_phases(struct ir_frame *frame,
                                  const struct ir_epoch *epoch, void *commands,
                                  void *work, void *error)
{
   if (!epoch->tess_groups)
      return true;
   unsigned phase = 0;
   void *args[] = {&frame->device, &frame->scratch, &commands,
                   &work,          &error,          &phase};
   if (!ir_hip_launch(frame->module, "ir_tess_kernel",
                          epoch->tess_groups, 1, 1, 64, 1, 1, 0, args))
      return false;
   void *prefix_args[] = {&frame->scratch, &commands};
   if (!ir_hip_launch(frame->module, "ir_tess_vertex_prefix",
                          epoch->command_count, 1, 1, 1, 1, 1, 0, prefix_args))
      return false;
   phase = 1;
   if (!ir_hip_launch(frame->module, "ir_tess_kernel",
                          epoch->tess_groups, 1, 1, 64, 1, 1, 0, args))
      return false;
   return true;
}

static void *
ir_device_draw_alloc(struct ir_exec_context *ctx, struct ir_frame *frame, size_t bytes)
{
   unsigned index = frame->indirect_allocation_cursor++;
   struct ir_indirect_allocation *allocation;
   if (index < util_dynarray_num_elements(&frame->indirect_allocations, struct ir_indirect_allocation)) {
      allocation = util_dynarray_element(&frame->indirect_allocations, struct ir_indirect_allocation, index);
      if (allocation->pointer && allocation->size >= bytes)
         return allocation->pointer;
      if (allocation->pointer) {
         struct ir_indirect_allocation *retired = util_dynarray_grow(
            &frame->indirect_retired, struct ir_indirect_allocation, 1);
         if (!retired)
            return NULL;
         *retired = *allocation;
         if (allocation->size <= SIZE_MAX / 2)
            bytes = MAX2(bytes, allocation->size * 2);
         frame->indirect_slot_grows++;
      }
   } else {
      allocation = util_dynarray_grow(&frame->indirect_allocations, struct ir_indirect_allocation, 1);
      if (!allocation)
         return NULL;
   }
   allocation->raster = false;
   allocation->size = MAX2(bytes, 256);
   allocation->pointer = ir_hip_alloc(ctx->screen->hip, allocation->size);
   if (!allocation->pointer && ctx->submission.context_owned &&
       !ir_hip_device_reset(ctx->screen->hip)) {
      ir_reclaim_completed_frames(ctx, frame);
      allocation->pointer = ir_hip_alloc(ctx->screen->hip, allocation->size);
   }
   return allocation->pointer;
}

/* Match the runtime allocation cache's power-of-two classes through 64 MiB. */
static size_t
ir_device_draw_allocation_bytes(size_t bytes)
{
   size_t capacity = 4096;
   while (capacity < bytes && capacity < ((size_t)64 << 20))
      capacity *= 2;
   return MAX2(bytes, capacity);
}

static size_t
ir_device_draw_arena_bytes(const struct ir_exec_context *ctx)
{
   size_t bytes = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->device_draw_arena); i++)
      bytes += ctx->device_draw_arena[i].size;
   return bytes;
}

/* All device draws use the same HIP stream, including descriptor uploads and
 * fills. Reusing an unchanged arena is ordered without a host wait. Growth
 * uses ir_hip_free's synchronize/retire path before replacing the buffer. */
static void *
ir_device_draw_arena_alloc(struct ir_exec_context *ctx, unsigned slot, size_t bytes)
{
   struct ir_hip *hip = ctx->screen->hip;
   struct ir_indirect_allocation *a = &ctx->device_draw_arena[slot];
   bytes = ir_device_draw_allocation_bytes(bytes);
   if (a->pointer && a->size >= bytes)
      return a->pointer;
   if (a->pointer) {
      ir_hip_free(hip, a->pointer);
      ir_hip_raster_account(hip, a->size, false);
   }
   *a = (struct ir_indirect_allocation){0};
   uint64_t available, reserve;
   if (!ir_hip_owner_memory_info(hip, &available, &reserve) ||
       bytes > available - MIN2(available, reserve))
      return NULL;
   a->pointer = ir_hip_alloc(hip, bytes);
   if (a->pointer) {
      a->size = bytes;
      ir_hip_raster_account(hip, bytes, true);
   }
   return a->pointer;
}

static bool
ir_device_draw_upload(struct ir_exec_context *ctx, struct ir_frame *frame,
                       void *destination, const void *data, size_t bytes)
{
   void *host = malloc(bytes);
   if (!host)
      return false;
   void **slot = util_dynarray_grow(&frame->indirect_metadata, void *, 1);
   if (!slot) { free(host); return false; }
   *slot = host;
   memcpy(host, data, bytes);
   return ir_hip_copy_h2d_async(ctx->screen->hip, destination, host, bytes);
}

/* Read aggregate capacity totals only, never raw draw arguments. Ranges are
 * admitted before vertex/fragment side effects, then execute in draw order. */
/* Failure-only diagnostics for a device-indirect draw range. The totals come
 * from the device-side scan of the decoded indirect arguments. */
static void
ir_draw_range_fail(const char *reason, unsigned count, const struct ir_device_draw_status *totals)
{
   if (totals)
      mesa_loge("device_draw_range: %s (count=%u invalid=%u overflow=%u vertices=%llu "
              "primitives=%llu vertex_groups=%llu setup_groups=%llu geometry_groups=%llu)\n",
              reason, count, totals->invalid, totals->overflow, totals->vertices, totals->primitives,
              totals->vertex_groups, totals->setup_groups, totals->geometry_groups);
   else
      mesa_loge("device_draw_range: %s (count=%u)\n", reason, count);
}

static bool
ir_device_draw_range(struct ir_exec_context *ctx, struct ir_frame *frame,
                       const struct ir_cmd *recorded, unsigned recorded_count,
                       struct util_dynarray *variants, void *decoded, unsigned count,
                       unsigned gs_vertices, unsigned gs_invocations,
                       void *prepared_blocks, const struct ir_device_draw_status *prepared_totals)
{
   struct ir_hip *hip = ctx->screen->hip;
   const struct ir_cmd_draw *draw = &recorded[0].d;
   const struct ir_ubo_table *root = ir_frame_data(frame, draw->ubos[0]);
   unsigned root_bytes = root->sizes[0];
   unsigned allocation_start = frame->indirect_allocation_cursor;
   unsigned metadata_start = util_dynarray_num_elements(&frame->indirect_metadata, void *);
   unsigned scan_count = DIV_ROUND_UP(count, IR_EXEC_BLOCK_THREADS);
   size_t scratch_bytes = 0;
   void *blocks = prepared_blocks;
   struct ir_device_draw_status totals;
   if (prepared_totals) {
      totals = *prepared_totals;
   } else {
      blocks = ir_device_draw_alloc(ctx, frame, scan_count * sizeof(totals));
      void *status = ir_device_draw_alloc(ctx, frame, sizeof(totals));
      if (!blocks || !status) {
         ir_draw_range_fail("scan allocation failed", count, NULL);
         ctx->out_of_memory = !ir_hip_device_reset(hip);
         return false;
      }
      uint64_t unlimited = UINT64_MAX;
      void *scan_args[] = {&decoded, &count, &blocks};
      void *prefix_args[] = {&blocks, &scan_count, &unlimited, &unlimited, &status};
      if (!ir_hip_launch(frame->module, "ir_device_draw_scan", scan_count, 1, 1,
                              1, 1, 1, 0, scan_args) ||
          !ir_hip_launch(frame->module, "ir_device_draw_prefix", 1, 1, 1,
                              1, 1, 1, 0, prefix_args) ||
          !ir_hip_copy_d2h(hip, &totals, status, sizeof(totals))) {
         ir_draw_range_fail("scan launch or readback failed", count, NULL);
         return false;
      }
   }
   if (totals.invalid) {
      ir_draw_range_fail("invalid indirect arguments", count, &totals);
      return false;
   }
   if (totals.vertices > UINT32_MAX || totals.primitives > UINT32_MAX ||
       totals.vertex_groups > UINT32_MAX || totals.setup_groups > UINT32_MAX ||
       totals.geometry_groups > UINT32_MAX) {
      if (count == 1) {
         ir_draw_range_fail("single draw exceeds 32-bit totals", count, &totals);
         ctx->out_of_memory = true;
         return false;
      }
      goto split;
   }
   if (!totals.vertices)
      return true;
   uint64_t vertex_capacity = totals.vertices, primitive_capacity = totals.primitives;
   void *add_args[] = {&decoded, &count, &blocks};
   if (!ir_hip_launch(frame->module, "ir_device_draw_add_prefix", scan_count, 1, 1,
                          IR_EXEC_BLOCK_THREADS, 1, 1, 0, add_args))
      return false;
   unsigned vg = totals.vertex_groups, sg = totals.setup_groups;
   unsigned gg = totals.geometry_groups;
   struct ir_epoch_command *prototypes = calloc(recorded_count, sizeof(*prototypes));
   if (!prototypes) {
      ctx->out_of_memory = true;
      return false;
   }
   bool depth_only = true;
   unsigned triangle_capacity = 1;
   for (unsigned i = 0; i < recorded_count; i++) {
      const struct ir_cmd_draw *d = &recorded[i].d;
      depth_only &= d->state.depth_only;
      triangle_capacity = MAX2(triangle_capacity, d->state.primitive_kind == IR_PRIMITIVE_TRIANGLE ?
         5 + !!d->state.depth_clip_near + !!d->state.depth_clip_far +
         util_bitcount(d->state.clip_plane_enable & 0xffu) : 1);
      prototypes[i] = (struct ir_epoch_command){
         .state = d->state, .vertex_state = d->vertex_state,
         .indices = d->indices, .viewports = d->viewports,
         .vs = ir_variant_id(variants, d->program->vs),
         .fs = ir_variant_id(variants, d->program->fs),
         .gs = d->program->gs ? ir_variant_id(variants, d->program->gs) : 0,
         .gs_vertices = gs_vertices, .gs_invocations = MAX2(gs_invocations, 1),
         .gs_inputs = d->program->gs ? d->program->gs->nir->info.gs.vertices_in : 0,
         .ubos = {d->ubos[0], d->ubos[1], d->ubos[2], d->ubos[3]},
         .resources = {d->resources[0], d->resources[1], d->resources[2], d->resources[3]},
      };
      if (frame->stream.statistics) prototypes[i].statistics = d->statistics;
      prototypes[i].state.output_mask = gs_vertices ? UINT64_MAX : d->program->vs->resources.output_slots;
      prototypes[i].state.output_stride = util_bitcount64(prototypes[i].state.output_mask);
      if (d->sample_locations)
         prototypes[i].state.sample_locations = (uintptr_t)frame->device + d->sample_locations;
   }
   for (unsigned i = 0; i < recorded_count; i++)
      prototypes[i].triangle_capacity = triangle_capacity;
   struct ir_epoch_command prototype = prototypes[0];
   uint64_t available, reserve;
   if (!ir_hip_owner_memory_info(hip, &available, &reserve)) {
      free(prototypes);
      ctx->out_of_memory = true;
      return false;
   }
   available -= MIN2(available, reserve);
   size_t arena_budget = CLAMP(available / 4 + ir_device_draw_arena_bytes(ctx),
                              (size_t)256 << 20, (size_t)16 << 30);
   size_t scratch_budget = MIN2(IR_EPOCH_SCRATCH_BUDGET, arena_budget / 2);
   size_t bin_budget = arena_budget - scratch_budget;
   uint64_t output_offset = ir_scratch_alloc(&scratch_bytes, (gs_vertices ? primitive_capacity : vertex_capacity) * prototype.state.output_stride * 16);
   uint64_t vs_output = gs_vertices ? ir_scratch_alloc(&scratch_bytes, vertex_capacity * IR_MAX_SLOTS * 16) : 0;
   uint64_t gs_indices = gs_vertices ? ir_scratch_alloc(&scratch_bytes, primitive_capacity * 12) : 0;
   uint64_t gs_streams = gs_vertices ? ir_scratch_alloc(&scratch_bytes, primitive_capacity * 4) : 0;
   /* VS and GS outputs remain resident for the complete draw set. Only
    * setup records and their clipped triangles are streamed in ordered windows. */
   size_t vs_bytes = scratch_bytes;
   size_t primitive_bytes = (size_t)prototype.triangle_capacity * sizeof(struct ir_setup_triangle) +
                            sizeof(struct ir_primitive);
   size_t minimum_scratch = vs_bytes + 510 + MIN2(primitive_capacity, IR_BIN_BATCH) * primitive_bytes;
   if (minimum_scratch > scratch_budget) {
      if (count == 1)
         mesa_loge("device draw needs %zu bytes, budget %zu (vertices=%llu primitives=%llu)\n",
                 minimum_scratch, scratch_budget, (unsigned long long)vertex_capacity,
                 (unsigned long long)primitive_capacity);
      free(prototypes);
split:
      frame->indirect_allocation_cursor = allocation_start;
      if (count == 1) {
         ctx->out_of_memory = true;
         return false;
      }
      unsigned first = count / 2;
      if (!ir_device_draw_range(ctx, frame, recorded, recorded_count, variants,
                                 decoded, first, gs_vertices, gs_invocations, NULL, NULL) ||
          !ir_hip_synchronize(hip))
         return false;
      while (util_dynarray_num_elements(&frame->indirect_metadata, void *) > metadata_start)
         free(util_dynarray_pop(&frame->indirect_metadata, void *));
      frame->indirect_allocation_cursor = allocation_start;
      return ir_device_draw_range(ctx, frame, recorded, recorded_count, variants,
               (uint8_t *)decoded + (size_t)first * sizeof(struct ir_device_draw),
               count - first, gs_vertices, gs_invocations, NULL, NULL);
   }
   /* Leave room for both aligned allocations within the arena scratch share. */
   size_t setup_budget = scratch_budget - vs_bytes;
   size_t capacity = setup_budget > 510 ? (setup_budget - 510) / primitive_bytes : 0;
   unsigned pc = primitive_capacity;
   unsigned window_capacity = MIN2(pc, MIN2(MAX2(capacity, IR_BIN_BATCH),
                                            IR_BIN_BATCH * IR_BIN_MAX_RANGES));
   if (window_capacity >= IR_BIN_BATCH)
      window_capacity = window_capacity / IR_BIN_BATCH * IR_BIN_BATCH;
   /* GS draws that already fit retain the existing non-windowed path. Their
    * fixed emitted slots and indices stay resident even when setup is streamed. */
   if (gs_vertices && vs_bytes <= scratch_budget - 510 &&
       primitive_capacity <= (scratch_budget - vs_bytes - 510) / primitive_bytes)
      window_capacity = pc;
   uint64_t triangle_offset = ir_scratch_alloc(&scratch_bytes, (size_t)window_capacity *
      prototype.triangle_capacity * sizeof(struct ir_setup_triangle));
   uint64_t primitive_offset = ir_scratch_alloc(&scratch_bytes,
      (size_t)window_capacity * sizeof(struct ir_primitive));
   if (ir_device_draw_allocation_bytes(scratch_bytes) > scratch_budget) {
      free(prototypes);
      ctx->out_of_memory = true;
      return false;
   }
   void *device_prototype = ir_device_draw_alloc(ctx, frame, recorded_count * sizeof(prototype));
   bool uploaded = device_prototype && ir_device_draw_upload(ctx, frame, device_prototype,
                                                            prototypes, recorded_count * sizeof(prototype));
   free(prototypes);
   if (!uploaded) {
      ctx->out_of_memory = !ir_hip_device_reset(hip);
      return false;
   }
   if (ctx->device_draw_arena[0].size > scratch_budget) {
      struct ir_indirect_allocation *a = &ctx->device_draw_arena[0];
      ir_hip_free(hip, a->pointer);
      ir_hip_raster_account(hip, a->size, false);
      *a = (struct ir_indirect_allocation){0};
   }
   void *scratch = ir_device_draw_arena_alloc(ctx, 0, scratch_bytes);
   void *commands = ir_device_draw_alloc(ctx, frame, (size_t)count * sizeof(prototype));
   void *pulls = ir_device_draw_alloc(ctx, frame, (size_t)count * sizeof(struct ir_vertex_state));
   void *roots = ir_device_draw_alloc(ctx, frame, (size_t)count * root_bytes);
   void *uniforms = ir_device_draw_alloc(ctx, frame, (size_t)count * sizeof(struct ir_ubo_table));
   void *vertex_work = ir_device_draw_alloc(ctx, frame, (size_t)vg * sizeof(struct ir_epoch_work));
   void *setup_work = ir_device_draw_alloc(ctx, frame, (size_t)sg * sizeof(struct ir_epoch_work));
   void *geometry_work = ir_device_draw_alloc(ctx, frame, (size_t)gg * sizeof(struct ir_epoch_work));
   if (!scratch || !commands || !pulls || !roots || !uniforms || !vertex_work || !setup_work || !geometry_work || !device_prototype) {
      ctx->out_of_memory = !ir_hip_device_reset(hip);
      return false;
   }
   void *primitives = (uint8_t *)scratch + primitive_offset;
   void *init_args[] = {&vertex_work, &vg, &setup_work, &sg, &geometry_work, &gg, &primitives, &window_capacity};
   if (!ir_hip_launch(frame->module, "ir_device_draw_initialize",
                          DIV_ROUND_UP(MAX3(vg, sg, window_capacity), IR_EXEC_BLOCK_THREADS), 1, 1, IR_EXEC_BLOCK_THREADS, 1, 1, 0, init_args))
      return false;
   unsigned draw_id = draw->draw_id_offset;
   void *expand_args[] = {&frame->device, &decoded, &count, &device_prototype, &commands,
      &pulls, &roots, &root_bytes, &draw_id, &uniforms, &output_offset, &triangle_offset, &vs_output, &gs_indices, &gs_streams,
      &vertex_work, &setup_work, &geometry_work, &vg, &sg};
   void *vs_args[] = {&frame->device, &scratch, &commands, &vertex_work, &frame->device};
   if (!ir_hip_launch(frame->module, "ir_device_draw_expand", count,
                          1, 1, IR_EXEC_BLOCK_THREADS, 1, 1, 0, expand_args) ||
       !ir_hip_launch(frame->module, "ir_vertex_kernel", vg, 1, 1, IR_EXEC_BLOCK_THREADS, 1, 1, 0, vs_args))
      return false;
   if (!totals.primitives)
      return true; /* Vertex-stage memory/stream-output side effects still execute. */
   void *gs_args[] = {&frame->device, &scratch, &commands, &geometry_work, &frame->device};
   if (gs_vertices && !ir_hip_launch(frame->module, "ir_geometry_kernel", gg, 1, 1, IR_EXEC_BLOCK_THREADS, 1, 1, 0, gs_args))
      return false;
   struct ir_frame_plane plane = {
      .arena = frame->device, .scratch = scratch, .commands = commands, .primitives = primitives,
      .depth = (void *)(uintptr_t)draw->depth, .state = draw->state, .error = frame->device,
      .setup_work = setup_work, .setup_groups = sg, .raster_ranges = 1,
   };
   struct ir_bins *bins = &plane.bins;
   unsigned color_words = 0;
   for (unsigned i = 0; i < draw->state.nr_cbufs; i++)
      color_words += MAX2(DIV_ROUND_UP(draw->state.cbufs[i].bytes, 4), 1);
   bins->tile_words = (color_words + 2) * draw->state.sample_count + draw->state.nr_cbufs;
   bins->tile_height = ir_raster_tile_height(draw->state.width, draw->state.height, bins->tile_words);
   bins->tiles_x = DIV_ROUND_UP(draw->state.width, 16);
   bins->tiles_y = DIV_ROUND_UP(draw->state.height, bins->tile_height);
   bins->regions_x = DIV_ROUND_UP(bins->tiles_x, 8);
   bins->regions_y = DIV_ROUND_UP(bins->tiles_y, 8);
   bins->sparse = 1;
   bins->count = MIN2(window_capacity, IR_BIN_BATCH); bins->chunks = DIV_ROUND_UP(bins->count, IR_BIN_CHUNK);
   size_t tiles = (size_t)bins->tiles_x * bins->tiles_y;
   size_t histogram = (bins->regions_x * bins->regions_y + 1) * bins->chunks;
   size_t sizes[] = {
      bins->count * sizeof(*bins->bounds), histogram * 4, (histogram + 1) * 8,
      tiles * 2 * 8, (size_t)bins->count * (IR_BIN_MAX_REGIONS + 1) * 4,
      (size_t)bins->count * MIN2(tiles, IR_BIN_MAX_REGIONS * 64u) * 4,
      DIV_ROUND_UP(MAX2(tiles, histogram), IR_BIN_SCAN_BLOCK) * 8,
   };
   size_t range_bytes = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(sizes); i++) {
      sizes[i] = align64(sizes[i], IR_EXEC_SCRATCH_ALIGN);
      range_bytes += sizes[i];
   }
   /* Each layer below rebins and rasterizes its own wave of planes, so
    * layered draws batch ranges exactly like single-layer ones. */
   unsigned ranges = MIN2(DIV_ROUND_UP(window_capacity, IR_BIN_BATCH), IR_BIN_MAX_RANGES);
   size_t regions = (size_t)bins->regions_x * bins->regions_y;
   size_t active_bytes = ir_device_draw_allocation_bytes(align64(tiles * sizeof(unsigned), 8) +
      regions * 2 * sizeof(unsigned) + 16 + (size_t)ranges * sizeof(uint64_t));
   size_t budget = bin_budget - MIN2(bin_budget, active_bytes);
   if (range_bytes > budget) {
      mesa_loge("device draw bins need %zu bytes, budget %zu\n", range_bytes, budget);
      ctx->out_of_memory = true;
      return false;
   }
   ranges = MIN2(ranges, MAX2(budget / range_bytes, 1));
   /* Account allocation-class rounding, and discard incompatible old maxima
    * only when retaining them would exceed this draw's single arena share. */
   size_t requested;
   do {
      requested = 0;
      for (unsigned i = 0; i < ARRAY_SIZE(sizes); i++)
         requested += ir_device_draw_allocation_bytes(sizes[i] * ranges);
      if (requested <= budget || ranges == 1)
         break;
      ranges--;
   } while (true);
   if (requested > budget) {
      ctx->out_of_memory = true;
      return false;
   }
   size_t retained_bins = MAX2(active_bytes, ctx->device_draw_arena[8].size);
   for (unsigned i = 0; i < ARRAY_SIZE(sizes); i++)
      retained_bins += MAX2(ctx->device_draw_arena[i + 1].size,
                           ir_device_draw_allocation_bytes(sizes[i] * ranges));
   if (retained_bins > bin_budget) {
      for (unsigned i = 1; i < ARRAY_SIZE(ctx->device_draw_arena); i++) {
         struct ir_indirect_allocation *a = &ctx->device_draw_arena[i];
         size_t need = i == 8 ? active_bytes : ir_device_draw_allocation_bytes(sizes[i - 1] * ranges);
         if (a->pointer && a->size > need) {
            ir_hip_free(hip, a->pointer);
            ir_hip_raster_account(hip, a->size, false);
            *a = (struct ir_indirect_allocation){0};
         }
      }
   }
   void *storage[ARRAY_SIZE(sizes)];
   for (unsigned i = 0; i < ARRAY_SIZE(sizes); i++) {
      storage[i] = ir_device_draw_arena_alloc(ctx, i + 1, sizes[i] * ranges);
      if (!storage[i]) {
         ctx->out_of_memory = !ir_hip_device_reset(hip);
         return false;
      }
   }
   plane.active_tiles = ir_device_draw_arena_alloc(ctx, 8, active_bytes);
   plane.active_tile_count = ir_device_draw_alloc(ctx, frame, sizeof(unsigned));
   void *device_plane = ir_device_draw_alloc(ctx, frame, ranges * sizeof(plane));
   if (!plane.active_tiles || !plane.active_tile_count || !device_plane) {
      ctx->out_of_memory = !ir_hip_device_reset(hip);
      return false;
   }
   plane.active_regions = (unsigned *)((uint8_t *)plane.active_tiles + align64(tiles * sizeof(unsigned), 8));
   plane.active_region_marks = plane.active_regions + regions;
   plane.active_region_count = plane.active_region_marks + regions;
   plane.fine_count = (unsigned long long *)((uint8_t *)plane.active_region_count + 16);
   void *setup_args[] = {&device_plane};
   /* Active raster blocks already stride over the compact tile list. Avoid
    * issuing a framebuffer-sized grid whose mostly empty blocks only exit. */
   unsigned raster_grid = MIN2(tiles, MAX2(ir_hip_compute_units(hip) * 8, 1));
   struct ir_frame_plane *planes = calloc(ranges, sizeof(*planes));
   if (!planes) {
      ctx->out_of_memory = true;
      return false;
   }
   bool success = true;
   for (unsigned w0 = 0; w0 < pc && success;) {
      unsigned window_count = MIN2(pc - w0, window_capacity);
      plane.window_first = w0;
      plane.window_count = window_capacity < pc ? window_count : 0;
      plane.window_triangles = (uintptr_t)scratch + triangle_offset;
      success = ir_device_draw_upload(ctx, frame, device_plane, &plane, sizeof(plane)) &&
         ir_hip_launch(frame->module, "ir_setup_kernel", sg, 1, 1, IR_EXEC_BLOCK_THREADS, 1, 1, 0, setup_args);
      for (unsigned first = 0; first < window_count && success; first += ranges * IR_BIN_BATCH) {
         unsigned wave = MIN2(ranges, DIV_ROUND_UP(window_count - first, IR_BIN_BATCH));
         for (unsigned layer = 0; layer < draw->state.layers && success; layer++) {
            for (unsigned i = 0; i < wave; i++) {
               planes[i] = plane;
               planes[i].layer = layer;
               planes[i].raster_ranges = wave - i;
               planes[i].fine_count = plane.fine_count + i;
               struct ir_bins *b = &planes[i].bins;
               b->first = first + i * IR_BIN_BATCH;
               b->count = MIN2(window_count - b->first, IR_BIN_BATCH);
               b->chunks = DIV_ROUND_UP(b->count, IR_BIN_CHUNK);
               b->bounds = (void *)((uint8_t *)storage[0] + i * sizes[0]);
               b->counts = (void *)((uint8_t *)storage[1] + i * sizes[1]);
               b->offsets = (void *)((uint8_t *)storage[2] + i * sizes[2]);
               b->tiles = (void *)((uint8_t *)storage[3] + i * sizes[3]);
               b->coarse = (void *)((uint8_t *)storage[4] + i * sizes[4]);
               b->fine = (void *)((uint8_t *)storage[5] + i * sizes[5]);
               b->scan = (void *)((uint8_t *)storage[6] + i * sizes[6]);
            }
            /* Bins depend only on primitive bounds (which carry each primitive's
             * own layer), never on the plane layer: build them once per wave and
             * rasterize every layer from the same lists. */
            success = ir_device_draw_upload(ctx, frame, device_plane, planes, wave * sizeof(*planes)) &&
               (layer || (ir_hip_fill_buffer(hip, (uintptr_t)plane.active_region_count, 0,
                                             16 + (size_t)wave * sizeof(uint64_t)) &&
                          ir_bins_build(frame, device_plane, planes, wave, false))) &&
               ir_hip_fill_buffer(hip, (uintptr_t)plane.active_tile_count, 0, 4) &&
               ir_hip_launch(frame->module, "ir_bin_sparse_active_tiles", regions, 1, 1,
                                 64, 1, 1, 0, setup_args) &&
               ir_hip_launch(frame->module, depth_only ? "ir_raster_depth_active_kernel" :
                                 bins->tile_height <= 4 ? "ir_raster_active_small_kernel" : "ir_raster_active_kernel", raster_grid, 1, 1,
                                 16 * bins->tile_height, 1, 1,
                                 ir_raster_tile_bytes(bins->tile_words, bins->tile_height), setup_args);
         }
      }
      w0 += window_count;
   }
   free(planes);
   return success;
}

struct ir_device_draw_prepared {
   void *decoded, *blocks;
   unsigned count, gs_vertices, gs_invocations;
};

static bool
ir_device_draw_prepare(struct ir_exec_context *ctx, struct ir_frame *frame,
                       const struct ir_cmd *recorded, unsigned recorded_count,
                       struct ir_device_draw_prepared *prepared, void *status)
{
   struct ir_hip *hip = ctx->screen->hip;
   unsigned count = 0, gs_vertices = 0, gs_invocations = 0;
   for (unsigned i = 0; i < recorded_count; i++) {
      if (recorded[i].d.arguments.max_draw_count > UINT_MAX - count ||
          recorded[i].d.program->tes || recorded[i].d.restart) {
         mesa_loge("device_draw_submit: %s (draw=%u, count=%u, max_draw_count=%u)\n",
                 recorded[i].d.arguments.max_draw_count > UINT_MAX - count ? "count overflow" :
                 recorded[i].d.program->tes ? "tessellation evaluation unsupported" : "restart unsupported",
                 i, count, recorded[i].d.arguments.max_draw_count);
         return false;
      }
      count += recorded[i].d.arguments.max_draw_count;
      if (recorded[i].d.program->gs) {
         gs_vertices = MAX2(gs_vertices, recorded[i].d.program->gs->nir->info.gs.vertices_out);
         gs_invocations = MAX2(gs_invocations, recorded[i].d.program->gs->nir->info.gs.invocations);
      }
   }
   prepared->count = count;
   prepared->gs_vertices = gs_vertices;
   prepared->gs_invocations = gs_invocations;
   if (!count)
      return ir_hip_fill_buffer(hip, (uintptr_t)status, 0, sizeof(struct ir_device_draw_status));
   void *decoded = ir_device_draw_alloc(ctx, frame, (size_t)count * sizeof(struct ir_device_draw));
   if (!decoded) {
      mesa_loge("device_draw_submit: decode allocation failed (count=%u)\n", count);
      ctx->out_of_memory = !ir_hip_device_reset(hip);
      return false;
   }
   unsigned base = 0;
   for (unsigned i = 0; i < recorded_count; i++) {
      const struct ir_cmd_draw *d = &recorded[i].d;
      unsigned maximum = d->arguments.max_draw_count;
      uint64_t address = d->arguments.argument_address, bytes = d->arguments.argument_size;
      uint64_t count_address = d->arguments.count_address;
      unsigned stride = d->arguments.stride, pull_offset = d->vertex_state;
      unsigned gv = d->program->gs ? d->program->gs->nir->info.gs.vertices_out : 0;
      unsigned gi = d->program->gs ? d->program->gs->nir->info.gs.invocations : 0;
      void *out = (uint8_t *)decoded + (size_t)base * sizeof(struct ir_device_draw);
      unsigned byte_stride = d->arguments.byte_count_stride;
      unsigned byte_offset = d->arguments.byte_count_offset;
      unsigned instances = d->arguments.instance_count, first_instance = d->arguments.first_instance;
      void *args[] = {&frame->device, &address, &bytes, &count_address, &stride,
                     &maximum, &pull_offset, &gv, &gi, &i, &out, &frame->device,
                     &byte_stride, &byte_offset, &instances, &first_instance};
      if (!ir_hip_launch(frame->module, "ir_device_draw_decode", DIV_ROUND_UP(maximum, IR_EXEC_BLOCK_THREADS),
                             1, 1, IR_EXEC_BLOCK_THREADS, 1, 1, 0, args)) {
         mesa_loge("device_draw_submit: decode launch failed (draw=%u, max_draw_count=%u)\n",
                 i, maximum);
         return false;
      }
      base += maximum;
   }
   unsigned scan_count = DIV_ROUND_UP(count, IR_EXEC_BLOCK_THREADS);
   void *blocks = ir_device_draw_alloc(ctx, frame, scan_count * sizeof(struct ir_device_draw_status));
   if (!blocks) {
      ir_draw_range_fail("scan allocation failed", count, NULL);
      ctx->out_of_memory = !ir_hip_device_reset(hip);
      return false;
   }
   prepared->decoded = decoded;
   prepared->blocks = blocks;
   uint64_t unlimited = UINT64_MAX;
   void *scan_args[] = {&decoded, &count, &blocks};
   void *prefix_args[] = {&blocks, &scan_count, &unlimited, &unlimited, &status};
   bool success = ir_hip_launch(frame->module, "ir_device_draw_scan", scan_count, 1, 1,
                                    1, 1, 1, 0, scan_args) &&
                  ir_hip_launch(frame->module, "ir_device_draw_prefix", 1, 1, 1,
                                    1, 1, 1, 0, prefix_args);
   if (!success)
      ir_draw_range_fail("scan launch or readback failed", count, NULL);
   return success;
}

/* Only consecutive device-draw epochs participate. Barriers and every other
 * command remain run boundaries, so decode observes all preceding producers.
 * Exact totals are read once, then attachment writes execute in draw order. */
static bool
ir_device_draw_run(struct ir_exec_context *ctx, struct ir_frame *frame,
                   const struct ir_epoch *epochs, unsigned groups,
                   struct util_dynarray *variants)
{
   struct ir_device_draw_prepared *prepared = calloc(groups, sizeof(*prepared));
   struct ir_device_draw_status *totals = calloc(groups, sizeof(*totals));
   void *statuses = ir_device_draw_alloc(ctx, frame, (size_t)groups * sizeof(*totals));
   if (!prepared || !totals || !statuses) {
      free(prepared);
      free(totals);
      ctx->out_of_memory = !ir_hip_device_reset(ctx->screen->hip);
      return false;
   }
   bool success = true;
   for (unsigned i = 0; i < groups && success; i++)
      success = ir_device_draw_prepare(ctx, frame, epochs[i].transfer,
         epochs[i].device_draw_count, &prepared[i],
         (uint8_t *)statuses + (size_t)i * sizeof(*totals));
   if (success) {
      success = ir_hip_copy_d2h(ctx->screen->hip, totals, statuses,
                              (size_t)groups * sizeof(*totals));
      if (!success)
         ir_draw_range_fail("scan launch or readback failed", groups, NULL);
   }
   for (unsigned i = 0; i < groups && success; i++) {
      const struct ir_device_draw_prepared *p = &prepared[i];
      if (p->count)
         success = ir_device_draw_range(ctx, frame, epochs[i].transfer,
            epochs[i].device_draw_count, variants, p->decoded, p->count,
            p->gs_vertices, p->gs_invocations, p->blocks, &totals[i]);
   }
   free(prepared);
   free(totals);
   return success;
}

/* Failure-only command context; HIP errors and guards supply the reason. */
static void
ir_transfer_fail(const struct ir_frame *frame, const struct ir_cmd *cmd, unsigned draw_count)
{
   switch (cmd->type) {
   case IR_CMD_DRAW:
      mesa_loge("transfer failed: draw src=0x%" PRIx64 " size=%" PRIu64
              " count_address=0x%" PRIx64 " stride=%u max_draw_count=%u recorded_count=%u\n",
              cmd->d.arguments.argument_address, cmd->d.arguments.argument_size,
              cmd->d.arguments.count_address, cmd->d.arguments.stride,
              cmd->d.arguments.max_draw_count, draw_count);
      break;
   case IR_CMD_COPY: {
      const struct ir_copy *c = &cmd->copy;
      uint64_t src = c->src_offset ? (uintptr_t)frame->device + c->src_offset : c->src;
      mesa_loge("transfer failed: %s dst=0x%" PRIx64 " src=0x%" PRIx64
              " size=%" PRIu64 " rows=%u layers=%u element_bytes=%u src_stride=%u dst_stride=%u"
              " src_row_stride=%" PRIu64 " dst_row_stride=%" PRIu64
              " src_layer_stride=%" PRIu64 " dst_layer_stride=%" PRIu64 " byte_mask=0x%x\n",
              c->rows ? "copy_rows" : c->element_bytes ? "copy_elements" : "copy",
              c->dst, src, c->size, c->rows, c->layers, c->element_bytes, c->src_stride, c->dst_stride,
              c->src_row_stride, c->dst_row_stride, c->src_layer_stride, c->dst_layer_stride, c->byte_mask);
      break;
   }
   case IR_CMD_TIMESTAMP:
      mesa_loge("transfer failed: timestamp dst=0x%" PRIx64 "\n", cmd->query.counter);
      break;
   case IR_CMD_QUERY:
      mesa_loge("transfer failed: query op=%u src=0x%" PRIx64 " dst=0x%" PRIx64
              " availability=0x%" PRIx64 " count=%u stride=%u source_stride=%u flags=0x%x\n",
              cmd->query.op, cmd->query.counter, cmd->query.result, cmd->query.availability,
              cmd->query.count, cmd->query.stride, cmd->query.source_stride, cmd->query.result_flags);
      break;
   case IR_CMD_RESOLVE: {
      const struct ir_image_copy *r = &cmd->resolve.region;
      mesa_loge("transfer failed: resolve dst=0x%" PRIx64 " src=0x%" PRIx64
              " extent=%ux%ux%u src_row_stride=%" PRIu64 " dst_row_stride=%" PRIu64
              " src_layer_stride=%" PRIu64 " dst_layer_stride=%" PRIu64 " samples=%u mode=%u aspects=0x%x\n",
              r->dst.address, r->src.address, r->extent[0], r->extent[1], r->extent[2],
              r->src.row_stride, r->dst.row_stride, r->src.layer_stride, r->dst.layer_stride,
              r->src.samples, cmd->resolve.mode, cmd->resolve.aspects);
      break;
   }
   case IR_CMD_BLIT: {
      const struct ir_cmd_blit *b = &cmd->blit;
      mesa_loge("transfer failed: blit dst=0x%" PRIx64 " src=0x%" PRIx64
              " layers=%u src_layer=%u dst_layer=%u src_row_stride=%" PRIu64 " dst_row_stride=%" PRIu64
              " src_layer_stride=%" PRIu64 " dst_layer_stride=%" PRIu64
              " src_offsets=(%d,%d,%d)-(%d,%d,%d) dst_offsets=(%d,%d,%d)-(%d,%d,%d) linear=%u\n",
              b->dst.address, b->src.address, b->layer_count, b->src_layer, b->dst_layer,
              b->src.row_stride, b->dst.row_stride, b->src.layer_stride, b->dst.layer_stride,
              b->src_offset[0][0], b->src_offset[0][1], b->src_offset[0][2],
              b->src_offset[1][0], b->src_offset[1][1], b->src_offset[1][2],
              b->dst_offset[0][0], b->dst_offset[0][1], b->dst_offset[0][2],
              b->dst_offset[1][0], b->dst_offset[1][1], b->dst_offset[1][2], b->linear);
      break;
   }
   case IR_CMD_FILL:
      mesa_loge("transfer failed: fill dst=0x%" PRIx64 " size=%" PRIu64 " value=0x%x\n",
              cmd->fill.dst, cmd->fill.size, cmd->fill.value);
      break;
   default:
      mesa_loge("transfer failed: wait_value address=0x%" PRIx64
              " bits=%u value=0x%" PRIx64 "\n", cmd->value.address, cmd->value.bits, cmd->value.value);
      break;
   }
}

/* A ready aggregate module and its immutable canonical variant ordering. */
struct ir_compile_plan {
   struct ir_hip_module *module;
   struct util_dynarray *variants;
   unsigned char key[BLAKE3_OUT_LEN];
};

static bool
ir_submit_query(struct ir_hip *hip, const struct ir_query_command *query)
{
   switch (query->op) {
   case IR_QUERY_RESET:
   case IR_QUERY_BEGIN:
      return ir_hip_fill_buffer(hip, query->counter, 0, MAX2(query->count, 1u) * 16ull);
   case IR_QUERY_END: {
      ir_address availability = query->availability ? query->availability : query->counter + 8;
      return ir_hip_fill_buffer(hip, availability, 0, 8) &&
             ir_hip_fill_buffer(hip, availability, 1, 4);
   }
   case IR_QUERY_COPY_RESULTS:
      return ir_hip_query_copy(hip, query->counter, query->result, query->count,
                               query->stride, query->result_flags, query->source_stride,
                               query->value_offset, query->second_offset, query->availability_offset,
                               query->value_count);
   case IR_QUERY_ADD_DISPATCH:
      if (!query->counter) return true;
      return ir_hip_query_add_dispatch(hip, query->counter, query->result,
                                       query->count, query->dispatch_grid);
   default:
      mesa_loge("submit_query: invalid operation (op=%u)\n", query->op);
      return false;
   }
}

#define IR_SUBMIT_FAIL(message) do { \
   if (ctx->submission.context_owned) { \
      ir_submission_fail(ctx->screen, message); \
      ctx->submit_failed = true; return false; \
   } \
   if (ir_hip_device_reset(hip)) { \
      ir_submission_fail(ctx->screen, message); return false; \
   } \
   ir_reject(message); \
} while (0)

/* Atomic depth epochs scan their target for NaN (bitmap clear zeroes the
 * flag), so updates of positive depths need no returned value. */
static bool
ir_epoch_depth_scan(const struct ir_epoch *epoch)
{
   return epoch->compact && epoch->depth_atomic && !ir_debug(IR_DEBUG_NO_BIN_LIVE) &&
          !ir_rdebug(IR_RDEBUG_DEPTH_RETURN) && !ir_rdebug(IR_RDEBUG_DEPTH_CAS) &&
          !ir_rdebug(IR_RDEBUG_DEPTH_ATOMIC_ITEMS);
}

/* Setup rasterizes small triangles of atomic depth epochs itself; the debug
 * census and the ordered-raster verification need every survivor kept. */
static bool
ir_epoch_depth_inline(const struct ir_epoch *epoch)
{
   return epoch->compact && epoch->depth_atomic && !ir_debug(IR_DEBUG_NO_BIN_LIVE) &&
          !ir_rdebug(IR_RDEBUG_NO_DEPTH_INLINE) && !ir_debug(IR_DEBUG_DEPTH_VERIFY) &&
          !ir_debug(IR_DEBUG_DEPTH_STATS);
}

/* Candidate slices merge with atomicMin; more slices only help when tiles
 * alone underfill. A batch launches one camera's slices per z group. */
static unsigned
ir_raster_vb_slices(const struct ir_bins *bins)
{
   return bins->tiles_x * bins->tiles_y * 16 < 8192 * 2 ? 32 : 16;
}

/* One wave per 16x4 block leaves most SIMDs idle on small targets and the
 * shade is latency-bound. Split waves stripe each block's shading passes; a
 * skipped pass costs only the wave-uniform draw selection, so oversubscribe
 * to four waves per SIMD (power of two, at most 16 waves per block). */
static unsigned
ir_vb_shade_split(struct ir_hip *hip, unsigned blocks, unsigned waves_per_simd)
{
   const struct ir_target *t = ir_hip_target(hip);
   unsigned want = t ? t->cus * t->simds_per_cu * waves_per_simd : 0, split = 1;
   while (split < 16 && blocks * split < want)
      split *= 2;
   return split;
}

/* VB epochs whose whole chain may be launched once per kernel across cameras:
 * vertex, setup, bins, raster, shade, commit, replay and nothing else. */
static bool
ir_epoch_batchable(const struct ir_epoch *e)
{
   return e->target && e->vb && e->vb_shade && !e->transfer && !e->compute && !e->clear &&
          !e->barrier && !e->indirect && !e->tess_groups && !e->tess_batched &&
          !e->geometry_groups && !e->restart && !e->line_stipple && !e->fs_split &&
          !e->depth_only && !e->continuation_chunks && !e->device_draw_count &&
          !e->target->stream_output && e->target->state.layers == 1 && e->primitives &&
          DIV_ROUND_UP(e->primitives, IR_BIN_BATCH) <= e->bin_ranges;
}

static bool ir_copy_record(const struct ir_copy *c, struct ir_hip_copy_record *r);

/* Per-epoch batch tables: setup and shade planes, camera bases, vertex
 * cameras, bin planes. */
static size_t
ir_epoch_batch_bytes(const struct ir_epoch *e, unsigned slots)
{
   size_t bin_plane = e->compact ? sizeof(struct ir_compact_plane) : sizeof(struct ir_frame_plane);
   return align64((size_t)slots * (2 * sizeof(struct ir_frame_plane) + sizeof(void *) +
                  sizeof(struct ir_vertex_camera) +
                  DIV_ROUND_UP(e->primitives, IR_BIN_BATCH) * bin_plane +
                  e->cull_count * sizeof(struct ir_cull_ref)), 64);
}

/* Builds the frame's epochs and descriptors and queues its upload; launches
 * nothing. The epochs stay in the frame until ir_submit_emit and finish. */
static bool
ir_submit_prepare(struct ir_exec_context *ctx, struct ir_frame *frame,
                  struct ir_frame_plane *plane, const struct ir_compile_plan *plan)
{
   struct ir_hip *hip = ctx->screen->hip;
   if (plan) {
      ir_hip_module_destroy_complete(frame->module);
      frame->module = plan->module;
      ir_hip_module_reference(frame->module);
      memcpy(frame->module_key, plan->key, sizeof(frame->module_key));
      util_dynarray_foreach(plan->variants, struct ir_shader *, shader)
         util_dynarray_append(&frame->variants, *shader);
   } else {
      ir_frame_module(ctx, frame, &frame->variants);
   }
   if (ir_hip_device_reset(ctx->screen->hip)) {
      ir_submission_fail(ctx->screen, "frame module preparation");
      return false;
   }
   ralloc_free(frame->cull_cache_mem);
   frame->cull_cache_mem = NULL;
   frame->cull_cache = NULL;
   if (!ir_prepare_epochs(frame, &frame->epochs, &frame->variants, !plane && frame->module != ir_generic_ready(ctx->screen), !plane && ctx->screen->enable_vb, ctx->screen->enable_vb_depthless, ir_hip_target(ctx->screen->hip)->wave_size == 64)) {
      ctx->out_of_memory = true;
      ir_submission_fail(ctx->screen, "epoch preparation allocation");
      return false;
   }
   if (plane && (util_dynarray_num_elements(&frame->epochs, struct ir_epoch) != 1 ||
                 util_dynarray_element(&frame->epochs, struct ir_epoch, 0)->clear))
      ir_reject("batch eligibility/executor mismatch");
   size_t upload_capacity = ir_frame_upload_size(frame) + (plane ? 8 * sizeof(*plane) : 0);
   util_dynarray_foreach(&frame->epochs, struct ir_epoch, epoch) {
      struct ir_hip_copy_record copy;
      if (frame->batch_slots && epoch->transfer && epoch->transfer->type == IR_CMD_COPY &&
          ir_copy_record(&epoch->transfer->copy, &copy)) {
         epoch->batch_table = align64(upload_capacity, 64);
         upload_capacity = epoch->batch_table + frame->batch_slots * sizeof(copy);
      } else if (frame->batch_slots && ir_epoch_batchable(epoch)) {
         epoch->batch_table = align64(upload_capacity, 64);
         upload_capacity = epoch->batch_table + ir_epoch_batch_bytes(epoch, frame->batch_slots);
      }
   }
   if (frame->capacity < upload_capacity) {
      ir_hip_free(hip, frame->device);
      ir_hip_free_pinned(hip, frame->host);
      frame->capacity = MAX2(upload_capacity * 2, 4096);
      frame->host = ir_hip_alloc_pinned(hip, frame->capacity);
      frame->device = ir_hip_alloc(hip, frame->capacity);
      if ((!frame->host || !frame->device) && ctx->submission.context_owned) {
         ir_reclaim_completed_frames(ctx, frame);
         if (!frame->host)
            frame->host = ir_hip_alloc_pinned(hip, frame->capacity);
         if (!frame->device)
            frame->device = ir_hip_alloc(hip, frame->capacity);
      }
      if (!frame->host || !frame->device) {
         if (ctx->submission.context_owned) {
            frame->capacity = 0;
            ctx->out_of_memory = !ir_hip_device_reset(hip);
         }
         IR_SUBMIT_FAIL("frame upload allocation");
      }
   }
   /* Batched (deferred) frames run their epochs side by side: private
    * scratch. Every other frame borrows the context's shared scratch. */
   bool share = !frame->batch_slots && !ir_rdebug(IR_RDEBUG_NO_SHARED_SCRATCH);
   if (share != frame->scratch_shared) {
      if (!frame->scratch_shared)
         ir_hip_free(hip, frame->scratch);
      frame->scratch = NULL;
      frame->scratch_capacity = 0;
      frame->scratch_shared = false;
   }
   if (share) {
      frame->scratch = ctx->shared_scratch;
      frame->scratch_capacity = ctx->shared_scratch_capacity;
      frame->scratch_shared = true;
   }
   if (frame->scratch_capacity < frame->scratch_bytes) {
      ir_hip_free(hip, frame->scratch);
      frame->scratch = NULL;
      if (share) {
         /* Frames still holding the old pointer have all been emitted before
          * this one; ir_hip_free retired the buffer behind their work. */
         for (unsigned i = 0; i < ctx->frame_count; i++)
            if (ctx->frames[i]->scratch_shared && ctx->frames[i] != frame) {
               ctx->frames[i]->scratch = NULL;
               ctx->frames[i]->scratch_capacity = 0;
            }
         ctx->shared_scratch = NULL;
         ctx->shared_scratch_capacity = 0;
      }
      uint64_t available = 0, reserve = 0;
      bool have_memory = ir_hip_owner_memory_info(hip, &available, &reserve);
      available -= MIN2(available, reserve);
      bool repacked = false;
      /* Static epochs may legitimately exceed the draw-boundary 4 GiB
       * target. Shed parallel bin ranges only when free memory requires it. */
      for (;;) {
         frame->scratch_capacity = frame->scratch_bytes;
         if (have_memory && frame->scratch_bytes <= available)
            frame->scratch = ir_hip_alloc(hip, frame->scratch_capacity);
         if (!frame->scratch && ctx->submission.context_owned &&
             !ir_hip_device_reset(hip)) {
            ir_reclaim_completed_frames(ctx, frame);
            have_memory = ir_hip_owner_memory_info(hip, &available, &reserve);
            available -= MIN2(available, reserve);
            if (have_memory && frame->scratch_bytes <= available)
               frame->scratch = ir_hip_alloc(hip, frame->scratch_capacity);
         }
         if (frame->scratch || repacked || ir_hip_device_reset(hip))
            break;
         /* Repack only bin offsets; preparation appends immutable tables. */
         size_t scratch_bytes = 256;
         util_dynarray_foreach(&frame->epochs, struct ir_epoch, epoch) {
            if (!epoch->target || epoch->device_draw_count)
               continue;
            size_t scratch = epoch->primitive_offset +
               (size_t)epoch->primitives * sizeof(struct ir_primitive);
            epoch->bin_ranges = 1;
            epoch->vb = false;
            epoch->compact = false;
            epoch->setup_list = 0;
            for (unsigned i = 0; i < ARRAY_SIZE(epoch->bin_offsets); i++)
               epoch->bin_offsets[i] = ir_scratch_alloc(&scratch, epoch->bin_strides[i]);
            scratch_bytes = MAX2(scratch_bytes, scratch);
         }
         frame->scratch_bytes = scratch_bytes;
         repacked = true;
      }
      if (!frame->scratch) {
         mesa_loge("epoch scratch needs %zu bytes, budget %" PRIu64 "\n",
                 frame->scratch_bytes, available);
         frame->scratch_capacity = 0;
         ctx->out_of_memory = !ir_hip_device_reset(hip);
         IR_SUBMIT_FAIL("frame scratch allocation");
      }
      if (share) {
         ctx->shared_scratch = frame->scratch;
         ctx->shared_scratch_capacity = frame->scratch_capacity;
      }
   }
   /* Immutable descriptors are uploaded with the frame. Separate
    * primitive batches share bin storage, but not descriptor addresses.
    */
   util_dynarray_foreach(&frame->epochs, struct ir_epoch, epoch) {
      if (!epoch->target)
         continue;
      struct ir_epoch_command *commands = ir_frame_data(frame, epoch->commands);
      for (unsigned i = 0; i < epoch->command_count; i++)
         if (commands[i].sample_locations)
            commands[i].state.sample_locations = (uintptr_t)frame->device + commands[i].sample_locations;
      struct ir_frame_plane *descriptors = ir_frame_data(frame, epoch->planes);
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
               .bins = bins, .depth = (void *)(uintptr_t)epoch->target->depth,
               .state = epoch->target->state, .error = frame->device, .layer = layer,
               .setup_work = (void *)((uint8_t *)frame->device + epoch->setup_work),
               .setup_groups = epoch->setup_groups,
               /* Setup marks survivors; compaction scans the dense bitmap
                * instead of every wide primitive record. */
               .bin_live = epoch->compact && !ir_debug(IR_DEBUG_NO_BIN_LIVE) ?
                  (void *)((uint8_t *)frame->scratch + epoch->bin_live) : NULL,
               .depth_inline = ir_epoch_depth_inline(epoch) ? epoch->depth_atomic : 0,
               .setup_list = epoch->setup_list && !plane ?
                  (void *)((uint8_t *)frame->scratch + epoch->setup_list + 2 * sizeof(uint32_t)) : NULL,
               .setup_list_count = !(epoch->setup_list && !plane) ? NULL :
                  epoch->compact && !ir_debug(IR_DEBUG_NO_BIN_LIVE) ?
                  (void *)((uint8_t *)frame->scratch + epoch->bin_live +
                           (DIV_ROUND_UP(epoch->primitives, 64) + 1) * sizeof(uint64_t)) :
                  (void *)((uint8_t *)frame->scratch + epoch->setup_list),
               .depth_nan = ir_epoch_depth_scan(epoch) ? (void *)((uint8_t *)frame->scratch + epoch->bin_live +
                  DIV_ROUND_UP(epoch->primitives, 64) * sizeof(uint64_t)) : NULL,
               .vb_keys = epoch->vb ? (void *)((uint8_t *)frame->scratch + epoch->vb_offset) : NULL,
               .vb_fallback = epoch->vb ? (void *)((uint8_t *)frame->scratch + epoch->vb_fallback_offset) : NULL,
               .vb_replay_count = epoch->vb && !ir_debug(IR_DEBUG_NO_COMPACT_REPLAY) ?
                  (void *)((uint8_t *)frame->scratch + epoch->vb_fallback_offset +
                     ((size_t)bins.tiles_x * bins.tiles_y + 1) * sizeof(uint32_t)) : NULL,
               .vb_replay_tiles = epoch->vb && !ir_debug(IR_DEBUG_NO_COMPACT_REPLAY) ?
                  (void *)((uint8_t *)frame->scratch + epoch->vb_fallback_offset +
                     ((size_t)bins.tiles_x * bins.tiles_y + 2) * sizeof(uint32_t)) : NULL,
               .vb_colors = epoch->vb ? (void *)((uint8_t *)frame->scratch + epoch->vb_color_offset) : NULL,
               .vb_depth = epoch->vb ? (void *)((uint8_t *)frame->scratch + epoch->vb_depth_offset) : NULL,
               .vb_work_offsets = epoch->vb ? (void *)((uint8_t *)frame->scratch + epoch->vb_work_offset) : NULL,
               .raster_ranges = epoch->target->state.layers == 1 ?
                  MIN2(epoch->bin_ranges - slot,
                     DIV_ROUND_UP(epoch->primitives - first, IR_BIN_BATCH)) : 1,
            };
         if (epoch->compact) {
            const struct ir_frame_plane *p = descriptors - 1;
            struct ir_compact_plane *c = ir_frame_data(frame,
               epoch->compact_planes + slot * sizeof(*c));
            *c = (struct ir_compact_plane){
               .plane = *p,
               .compact_capacity = epoch->primitives,
               .compact_ids = (void *)((uint8_t *)frame->scratch + epoch->compact_ids),
               .compact_counts = (void *)((uint8_t *)frame->scratch + epoch->compact_counts),
               .compact_offsets = (void *)((uint8_t *)frame->scratch + epoch->compact_offsets),
               .compact_total = (void *)((uint8_t *)frame->scratch + epoch->compact_total),
               .compact_bins = (void *)((uint8_t *)frame->scratch + epoch->compact_bins + slot * sizeof(struct ir_bins)),
               .depth_atomic = epoch->depth_atomic,
               .depth_work_offsets = epoch->depth_atomic ?
                  (void *)((uint8_t *)frame->scratch + epoch->depth_work_offsets) : NULL,
               .depth_nan = p->depth_nan,
            };
         }
         first += bins.count;
      }
   }
   size_t prefix = frame->recorded ? align64(frame->recorded->upload.size, 16) : 0;
   if (frame->recorded) {
      memcpy(frame->host, frame->recorded->upload.data, frame->recorded->upload.size);
      memset((uint8_t *)frame->host + frame->recorded->upload.size, 0, prefix - frame->recorded->upload.size);
   }
   memcpy((uint8_t *)frame->host + prefix, frame->stream.upload.data, frame->stream.upload.size);
   util_dynarray_foreach(&frame->stream.relocations, struct ir_relocation, rel) {
      void *ptr = (uint8_t *)frame->device + rel->target;
      memcpy((uint8_t *)frame->host + rel->offset, &ptr, sizeof(ptr));
   }
   if (!frame->batch_slots &&
       !ir_hip_copy_h2d_async(hip, frame->device, frame->host, ir_frame_upload_size(frame)))
      IR_SUBMIT_FAIL("frame upload");
   return true;
}

static bool ir_cull_emit(struct ir_exec_context *ctx, struct ir_frame *const *frames,
                         struct ir_epoch *const *epochs, unsigned count,
                         void *upload_device, void *upload_host, size_t upload_bytes);
static bool ir_cull_verify_finish(void);

/* Classified cull launches awaiting their debug verification (INSTINCT_DEBUG=
 * prepassverify), checked once the real setup of the same epochs has run. */
struct ir_cull_verify {
   struct ir_hip_module *module;
   struct ir_cull_batch batch;
   unsigned classify, setup, count;
};
/* Heap-allocated on first use: a static thread-local table this size would
 * exhaust the static TLS block that dlopen of the gallium library needs. */
static _Thread_local struct ir_cull_verify *ir_cull_verify_pending;
static _Thread_local unsigned ir_cull_verify_count;

/* Launches prepared epochs [begin, end) in order. */
static bool
ir_submit_emit(struct ir_exec_context *ctx, struct ir_frame *frame,
               struct ir_frame_plane *plane, struct ir_epoch *begin, struct ir_epoch *end)
{
   struct ir_hip *hip = ctx->screen->hip;
   void *error = frame->device;
   for (struct ir_epoch *epoch = begin; epoch < end; epoch++) {
      if (epoch->barrier)
         continue;
      if (epoch->transfer) {
         struct ir_cmd *cmd = epoch->transfer;
         unsigned transfer_draw_count = epoch->device_draw_count;
         bool success;
         if (cmd->type == IR_CMD_DRAW) {
            unsigned groups = 1;
            while (epoch + groups < end && epoch[groups].device_draw_count)
               groups++;
            success = ir_device_draw_run(ctx, frame, epoch, groups, &frame->variants);
            epoch += groups - 1;
         } else if (cmd->type == IR_CMD_COPY) {
            ir_address src = cmd->copy.src_offset ?
               (uintptr_t)frame->device + cmd->copy.src_offset : cmd->copy.src;
            struct ir_copy copy = cmd->copy;
            copy.src = src;
            success = copy.rows ? ir_hip_copy_rows(hip, &copy) :
               copy.element_bytes ? ir_hip_copy_elements(hip, &copy) :
               ir_hip_copy_buffer(hip, copy.dst, src, copy.size);
         } else if (cmd->type == IR_CMD_TIMESTAMP) {
            success = ir_hip_timestamp_write(hip, cmd->query.counter);
         } else if (cmd->type == IR_CMD_QUERY) {
            success = ir_submit_query(hip, &cmd->query);
         } else if (cmd->type == IR_CMD_RESOLVE) {
            success = ir_hip_resolve_image(hip, &cmd->resolve);
         } else if (cmd->type == IR_CMD_BLIT) {
            success = ir_hip_blit_image(hip, &cmd->blit);
         } else if (cmd->type == IR_CMD_FILL) {
            success = ir_hip_fill_buffer(hip, cmd->fill.dst, cmd->fill.value, cmd->fill.size);
         } else {
            success = ir_hip_wait_value(hip, cmd->value.address, cmd->value.value, cmd->value.bits);
         }
         if (!success) {
            if (!atomic_load_explicit(&ctx->screen->submission_failure_reported, memory_order_relaxed))
               ir_transfer_fail(frame, cmd, transfer_draw_count);
            IR_SUBMIT_FAIL("transfer submission");
         }
         continue;
      }
      if (epoch->compute) {
         struct ir_cmd_dispatch *cs = &epoch->compute->cs;
         void *args[] = {&frame->device, &cs->ubos, &cs->resources};
         if (ir_dispatch_prepared(cs)) {
            /* The kernel retains its module; the command retains the shader
             * until frame recycle, keeping both alive through GPU completion. */
            if (!ir_hip_kernel_launch_on(hip, cs->shader->compute_indirect_kernel,
                                         cs->grid, cs->block,
                                         cs->shader->resources.shared_size, args))
               IR_SUBMIT_FAIL("compute submission");
         } else {
            char entry[sizeof(cs->shader->name) + 8];
            snprintf(entry, sizeof(entry), "kernel_%s", frame->module == ir_generic_ready(ctx->screen) ? "ir_generic_cs" : cs->shader->name);
            if (!ir_hip_launch(frame->module, entry,
                                   cs->grid[0], cs->grid[1], cs->grid[2],
                                   cs->block[0], cs->block[1], cs->block[2],
                                   cs->shader->resources.shared_size, args))
               IR_SUBMIT_FAIL("compute submission");
         }
         continue;
      }
      if (epoch->clear) {
         void *records = (uint8_t *)frame->device + epoch->clear->clear.offset;
         if (!ir_hip_clear_batch(hip, records, &epoch->clear->clear.batch))
            IR_SUBMIT_FAIL("clear submission");
         continue;
      }
      void *commands = (uint8_t *)frame->device + epoch->commands;
      void *vertex_work = (uint8_t *)frame->device + epoch->vertex_work;
      void *tess_work = (uint8_t *)frame->device + epoch->tess_work;
      void *geometry_work = (uint8_t *)frame->device + epoch->geometry_work;
      void *primitives = (uint8_t *)frame->scratch + epoch->primitive_offset;
      if (epoch->fs_split) {
         void *split_args[] = {&frame->scratch, &commands};
         if (!ir_hip_launch(frame->module, "ir_fs_split_reset", 1, 1, 1, 1, 1, 1, 0, split_args))
            IR_SUBMIT_FAIL("fragment queue reset");
      }
      unsigned indirect_done = 0;
      do {
         if (epoch->indirect) {
            void *decode_args[] = {&frame->device, &frame->scratch, &commands, &error};
            if (!ir_hip_launch(frame->module, "ir_indirect_kernel",
                  1, 1, 1, 1, 1, 1, 0, decode_args))
               IR_SUBMIT_FAIL("indirect decode");
         }
         if (epoch->tess_groups) {
            void *patch_args[] = {&frame->device, &frame->scratch,
                                  &commands, &error};
            if (!ir_hip_launch(frame->module, "ir_tess_patch_assemble",
                    epoch->command_count, 1, 1, 1, 1, 1, 0, patch_args))
               IR_SUBMIT_FAIL("tessellation patch assembly");
         }
         void *restart_args[] = {&frame->device, &frame->scratch, &commands, &error};
         if (epoch->restart && !ir_hip_launch(frame->module, "ir_restart_kernel",
               epoch->command_count, 1, 1, IR_EXEC_BLOCK_THREADS, 1, 1, 0, restart_args))
            IR_SUBMIT_FAIL("epoch restart submission");
         if (epoch->restart && epoch->geometry_groups &&
             !ir_hip_launch(frame->module, "ir_geometry_restart",
               epoch->command_count, 1, 1, IR_EXEC_BLOCK_THREADS, 1, 1, 0, restart_args))
            IR_SUBMIT_FAIL("geometry restart assembly");
         void *vs_args[] = {&frame->device, &frame->scratch, &commands, &vertex_work, &error};
         void *gs_args[] = {&frame->device, &frame->scratch, &commands, &geometry_work, &error};
         void *setup_planes = (uint8_t *)frame->device + epoch->planes;
         void *setup_args[] = {&setup_planes};
         if (epoch->cull_count && !ir_cull_emit(ctx, &frame, &epoch, 1, NULL, NULL, 0))
            IR_SUBMIT_FAIL("draw cull submission");
         /* Setup's survivor bitmap (and NaN flag) start clear; setup of
          * vertex_triangles epochs may begin in the triangle kernel's list. */
         /* The bitmap clear also zeroes the NaN flag and the setup list count
          * stored in the two words after it. */
         bool bitmap = !plane && epoch->compact && !ir_debug(IR_DEBUG_NO_BIN_LIVE);
         if (bitmap &&
             !ir_hip_fill_buffer(hip, (uintptr_t)frame->scratch + epoch->bin_live, 0,
                                 (DIV_ROUND_UP(epoch->primitives, 64) + 2) * sizeof(uint64_t)))
            IR_SUBMIT_FAIL("survivor bitmap clear");
         if (!plane && ir_epoch_depth_scan(epoch) &&
             !ir_hip_launch(frame->module, "ir_depth_nan_scan",
                            MIN2(epoch->target->state.height, 4096u), 1, 1, 256, 1, 1, 0, setup_args))
            IR_SUBMIT_FAIL("depth NaN scan");
         bool setup_list = epoch->setup_list && !plane;
         if (setup_list && !bitmap &&
             !ir_hip_fill_buffer(hip, (uintptr_t)frame->scratch + epoch->setup_list, 0, 2 * sizeof(uint32_t)))
            IR_SUBMIT_FAIL("setup list clear");
         if (epoch->vertex_triangles) {
            /* Empty records only where some reader scans slots: atomic depth
             * epochs read survivors only through the setup bitmap. */
            void *records = epoch->compact && epoch->depth_atomic && !ir_debug(IR_DEBUG_NO_BIN_LIVE) &&
               !ir_debug(IR_DEBUG_DEPTH_STATS) && !ir_rdebug(IR_RDEBUG_CULL_RECORDS) ? NULL : primitives;
            void *setup_work = (uint8_t *)frame->device + epoch->setup_work;
            void *list = setup_list ? (uint8_t *)frame->scratch + epoch->setup_list + 2 * sizeof(uint32_t) : NULL;
            void *list_count = !setup_list ? NULL : bitmap ? (uint8_t *)frame->scratch + epoch->bin_live +
               (DIV_ROUND_UP(epoch->primitives, 64) + 1) * sizeof(uint64_t) :
               (uint8_t *)frame->scratch + epoch->setup_list;
            void *tri_args[] = {&frame->device, &frame->scratch, &commands, &setup_work, &records, &error,
                                &list, &list_count};
            if (!ir_hip_launch(frame->module, "ir_vertex_triangles_kernel", epoch->setup_groups, 1, 1,
                               3 * IR_EXEC_BLOCK_THREADS, 1, 1, 0, tri_args))
               IR_SUBMIT_FAIL("triangle vertex submission");
         }
         if (epoch->vertex_groups && !epoch->all_vertex_triangles && !ir_hip_launch(frame->module, "ir_vertex_kernel",
               epoch->vertex_groups, 1, 1, IR_EXEC_BLOCK_THREADS, 1, 1, 0, vs_args))
            IR_SUBMIT_FAIL("epoch vertex submission");
         if (!epoch->tess_patch_group &&
             !ir_tess_submit_phases(frame, epoch, commands, tess_work, error))
            IR_SUBMIT_FAIL("tessellation submission");
         uint64_t tess_total = (uint64_t)epoch->tess_batch.command_count *
                               epoch->tess_batch.patches;
         if (epoch->tess_batched &&
             !ir_device_draw_upload(ctx, frame,
                (uint8_t *)frame->scratch + epoch->tess_batch_offset,
                &epoch->tess_batch, sizeof(epoch->tess_batch)))
            IR_SUBMIT_FAIL("tessellation batch metadata");
         for (uint64_t window = 0;
              window < (epoch->tess_batched ? tess_total : 1);) {
            unsigned packed_chunks = 0;
            unsigned window_count = MIN2(tess_total - window, IR_TESS_WINDOW);
            if (epoch->tess_batched) {
               void *window_args[] = {&frame->scratch, &commands, &window, &window_count};
               unsigned phase = 2;
               void *count_args[] = {&frame->device, &frame->scratch, &commands,
                                    &tess_work, &error, &phase};
               void *pack_args[] = {&frame->scratch, &commands};
               if (!ir_hip_launch(frame->module, "ir_tess_window",
                     DIV_ROUND_UP(window_count, IR_EXEC_BLOCK_THREADS), 1, 1, IR_EXEC_BLOCK_THREADS, 1, 1, 0, window_args) ||
                   !ir_hip_launch(frame->module, "ir_tess_kernel",
                     window_count, 1, 1, 64, 1, 1, 0, count_args) ||
                   !ir_hip_launch(frame->module, "ir_tess_pack",
                     1, 1, 1, 64, 1, 1, 0, pack_args))
                  IR_SUBMIT_FAIL("tessellation window pack");
               void *count = (uint8_t *)frame->scratch + epoch->tess_batch_offset +
                             offsetof(struct ir_tess_batch, chunk_count);
               /* Exactly one host synchronization per <=4096 elements. */
               if (!ir_hip_copy_d2h(hip, &packed_chunks, count, sizeof(packed_chunks)))
                  IR_SUBMIT_FAIL("tessellation window count");
            }
            for (unsigned tess_chunk = 0;
                 tess_chunk < (epoch->tess_batched ? packed_chunks : MAX2(epoch->continuation_chunks, 1u));
                 tess_chunk++) {
               if (epoch->continuation_chunks) {
                  void *continue_args[] = {&frame->scratch, &commands,
                                           &tess_chunk};
                  if (!ir_hip_launch(frame->module,
                                         epoch->tess_batched ? "ir_tess_batch_continue" : "ir_tess_continue",
                                         epoch->tess_batched ? 1 : epoch->command_count,
                                         1, 1, 1, 1, 1, 0, continue_args))
                     IR_SUBMIT_FAIL("tessellation continuation");
               }
               if (epoch->tess_batched) {
                  unsigned phase = 3;
                  void *args[] = {&frame->device, &frame->scratch, &commands,
                                  &tess_work, &error, &phase};
                  if (!ir_hip_launch(frame->module, "ir_tess_kernel",
                        window_count, 1, 1, 64, 1, 1, 0, args))
                     IR_SUBMIT_FAIL("tessellation packed topology");
                  phase = 4;
                  if (!ir_hip_launch(frame->module, "ir_tess_kernel",
                        window_count, 1, 1, 64, 1, 1, 0, args))
                     IR_SUBMIT_FAIL("tessellation packed evaluation");
               } else if (epoch->tess_patch_group &&
                   !ir_tess_submit_phases(frame, epoch, commands, tess_work, error))
                  IR_SUBMIT_FAIL("tessellation submission");
               if (epoch->geometry_groups &&
                   !ir_hip_launch(frame->module, "ir_geometry_kernel",
                       epoch->geometry_groups, 1, 1, IR_EXEC_BLOCK_THREADS, 1, 1, 0, gs_args))
                  IR_SUBMIT_FAIL("epoch geometry submission");
               if (epoch->target->stream_output) {
                  void *so_args[] = {&frame->device, &frame->scratch,
                                     &commands, &epoch->command_count};
                  if (!ir_hip_launch(frame->module,
                                         "ir_stream_output_reserve", 1, 1, 1,
                                         1, 1, 1, 0, so_args))
                     IR_SUBMIT_FAIL("stream output reservation");
               }
               if (!plane && !(setup_list && epoch->all_vertex_triangles) &&
                   !ir_hip_launch(frame->module,
                                      "ir_setup_kernel", epoch->setup_groups,
                                      1, 1, IR_EXEC_BLOCK_THREADS, 1, 1, 0, setup_args))
                  IR_SUBMIT_FAIL("epoch setup submission");
               if (setup_list &&
                   !ir_hip_launch(frame->module, "ir_setup_list_kernel",
                                  MAX2(ir_hip_compute_units(hip) * 4, 1), 1, 1, IR_EXEC_BLOCK_THREADS, 1, 1, 0,
                                  setup_args))
                  IR_SUBMIT_FAIL("listed setup submission");
               if (!plane && !ir_cull_verify_finish())
                  IR_SUBMIT_FAIL("draw cull verification");
               if (!plane && epoch->line_stipple &&
                   !ir_hip_launch(frame->module, "ir_line_stipple_prefix",
                                      epoch->setup_groups, 1, 1, IR_EXEC_BLOCK_THREADS, 1, 1, 0,
                                      setup_args))
                  IR_SUBMIT_FAIL("line stipple prefix");
               if (epoch->compact) {
                  void *compact_planes = (uint8_t *)frame->device + epoch->compact_planes;
                  void *compact_args[] = {&compact_planes};
                  unsigned groups = DIV_ROUND_UP(epoch->primitives, IR_BIN_CHUNK);
                  if (!ir_hip_launch(frame->module, "ir_bin_compact_count_compact", groups, 1, 1,
                                    256, 1, 1, 0, compact_args) ||
                      !ir_hip_launch(frame->module, "ir_bin_compact_prefix_compact", 1, 1, 1,
                                    256, 1, 1, 0, compact_args) ||
                      !ir_hip_launch(frame->module, "ir_bin_compact_scatter_compact", groups, 1, 1,
                                    256, 1, 1, 0, compact_args))
                     IR_SUBMIT_FAIL("stable bin compaction");
               }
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
               struct ir_cmd_draw *target = epoch->target;
               for (unsigned first = 0; first < epoch->primitives;) {
                  bins.first = first;
                  bins.count = MIN2(epoch->primitives - first, IR_BIN_BATCH);
                  bins.chunks = DIV_ROUND_UP(bins.count, IR_BIN_CHUNK);
                  size_t descriptor_offset =
                      epoch->planes + (size_t)(first / IR_BIN_BATCH) *
                                          target->state.layers *
                                          sizeof(struct ir_frame_plane);
                  void *device_planes = (uint8_t *)frame->device +
                      (epoch->compact ? epoch->compact_planes : descriptor_offset);
                  void *fs_args[] = {&device_planes};
                  void *original_planes = (uint8_t *)frame->device + descriptor_offset;
                  if (plane) {
                     *plane = (struct ir_frame_plane){
                         .arena = frame->device,
                         .scratch = frame->scratch,
                         .commands = commands,
                         .primitives = primitives,
                         .bins = bins,
                         .depth = (void *)(uintptr_t)target->depth,
                         .state = target->state,
                         .error = error,
                         .setup_work = (void *)((uint8_t *)frame->device +
                                                epoch->setup_work),
                         .setup_groups = epoch->setup_groups,
                     };
                  } else {
                     const struct ir_frame_plane *host_plane =
                         ir_frame_data(frame, descriptor_offset);
                     unsigned range = first / IR_BIN_BATCH;
                     /* Atomic depth work is enumerated from compacted
                      * survivors and their bounds; tile bins are only read by
                      * the ordered raster (verify) and the census. */
                     bool skip_bins = epoch->compact && epoch->depth_atomic &&
                        !ir_rdebug(IR_RDEBUG_DEPTH_BINS) && !ir_debug(IR_DEBUG_DEPTH_VERIFY) &&
                        !ir_debug(IR_DEBUG_DEPTH_STATS);
                     if (!(range % epoch->bin_ranges) && skip_bins) {
                        /* Nothing to build. */
                     } else if (!(range % epoch->bin_ranges)) {
                        unsigned ranges = MIN2(epoch->bin_ranges,
                           DIV_ROUND_UP(epoch->primitives - first, IR_BIN_BATCH));
                        struct ir_frame_plane *bin_planes = malloc(ranges * sizeof(*bin_planes));
                        if (!bin_planes)
                           IR_SUBMIT_FAIL("bin descriptor allocation");
                        for (unsigned i = 0; i < ranges; i++)
                           bin_planes[i] = host_plane[i * target->state.layers];
                        /* Multilayer epochs retain one range slot. */
                        bool built = ir_bins_build(frame, device_planes, bin_planes, ranges, epoch->compact);
                        free(bin_planes);
                        if (!built)
                           IR_SUBMIT_FAIL("bin submission");
                     } else {
                        first += bins.count;
                        continue;
                     }
                     if (!ir_depth_census(frame, epoch, original_planes, device_planes))
                        IR_SUBMIT_FAIL("depth census");
                     if (epoch->compact && epoch->depth_atomic) {
                        static unsigned verify_count;
                        bool verify = ir_debug(IR_DEBUG_DEPTH_VERIFY) &&
                           __atomic_fetch_add(&verify_count, 1, __ATOMIC_RELAXED) < 26;
                        size_t depth_bytes = (size_t)target->state.depth_stride * target->state.height;
                        void *before = verify ? malloc(depth_bytes) : NULL;
                        void *atomic_depth = verify ? malloc(depth_bytes) : NULL;
                        void *ordered_depth = verify ? malloc(depth_bytes) : NULL;
                        if (verify && (!before || !atomic_depth || !ordered_depth ||
                            !ir_hip_copy_d2h(hip, before, (void *)(uintptr_t)target->depth, depth_bytes)))
                           IR_SUBMIT_FAIL("depth verify allocation/copy");
                        unsigned groups = DIV_ROUND_UP(epoch->primitives, 256);
                        if (!ir_hip_launch(frame->module, "ir_depth_work_count", groups, 1, 1,
                              256, 1, 1, 0, fs_args) ||
                            !ir_hip_launch(frame->module, "ir_depth_work_prefix", 1, 1, 1,
                              256, 1, 1, 0, fs_args) ||
                            !ir_hip_launch(frame->module, "ir_depth_work_prefix_add", groups, 1, 1,
                              256, 1, 1, 0, fs_args) ||

                            !ir_hip_launch(frame->module, ir_rdebug(IR_RDEBUG_DEPTH_ATOMIC_ITEMS) ?
                              "ir_raster_depth_atomic_kernel" : ir_rdebug(IR_RDEBUG_DEPTH_CAS) ?
                              "ir_raster_depth_atomic_chunk_cas_kernel" : ir_rdebug(IR_RDEBUG_DEPTH_RETURN) ?
                              "ir_raster_depth_atomic_chunk_return_kernel" : "ir_raster_depth_atomic_chunk_kernel",
                              MAX2(ir_hip_compute_units(hip) * 8, 1), 1, 1, 256, 1, 1, 0, fs_args))
                           IR_SUBMIT_FAIL("atomic depth work submission");
                        if (verify) {
                           bool ok = ir_hip_copy_d2h(hip, atomic_depth,
                              (void *)(uintptr_t)target->depth, depth_bytes) &&
                              ir_hip_copy_h2d(hip, (void *)(uintptr_t)target->depth, before, depth_bytes) &&
                              ir_hip_launch(frame->module, "ir_raster_depth_kernel_compact",
                                 bins.tiles_x, bins.tiles_y, 1, 16 * bins.tile_height,
                                 1, 1, 0, fs_args) &&
                              ir_hip_copy_d2h(hip, ordered_depth,
                                 (void *)(uintptr_t)target->depth, depth_bytes);
                           if (ok) {
                              size_t differing = 0;
                              for (size_t i = 0; i < depth_bytes; i++)
                                 differing += ((uint8_t *)atomic_depth)[i] != ((uint8_t *)ordered_depth)[i];
                              mesa_logi("DEPTH_VERIFY submitted=%u bytes=%zu differences=%zu\n",
                                 epoch->primitives, depth_bytes, differing);
                              ok = differing == 0;
                           }
                           free(before); free(atomic_depth); free(ordered_depth);
                           if (!ok) IR_SUBMIT_FAIL("atomic depth byte mismatch");
                        }
                        first += bins.count;
                        continue;
                     }
                     if (epoch->vb) {
                        uintptr_t keys = (uintptr_t)frame->scratch + epoch->vb_offset;
                        if (!ir_hip_fill_buffer(hip, keys, ~0u,
                               (size_t)target->state.width * target->state.height * sizeof(uint64_t)) ||
                            !ir_hip_fill_buffer(hip, (uintptr_t)frame->scratch + epoch->vb_fallback_offset, 0,
                               ((size_t)bins.tiles_x * bins.tiles_y + 2) * sizeof(uint32_t)) ||
                            !ir_hip_launch(frame->module, epoch->compact ? "ir_raster_vb_kernel_compact" : "ir_raster_vb_kernel",
                               bins.tiles_x, bins.tiles_y, ir_raster_vb_slices(&bins), 16 * bins.tile_height,
                               1, 1, 0, fs_args))
                           IR_SUBMIT_FAIL("visibility raster submission");
                     }
                     /* VB winners always use dedicated shading; the legacy
                      * raster is only used for ordinary or ordered replay. */
                     assert(!epoch->vb || epoch->vb_shade);
                     bool vb_shade = epoch->vb && epoch->vb_shade;
                     unsigned shade_split = vb_shade ? ir_vb_shade_split(hip,
                        bins.tiles_x * DIV_ROUND_UP(target->state.height, 4) * target->state.layers, 4) : 1;
                     void *shade_args[] = {&original_planes};
                     if (!ir_hip_launch(frame->module, vb_shade ? "ir_vb_shade_kernel" :
                             epoch->depth_only ? (epoch->compact ? "ir_raster_depth_kernel_compact" :
                                "ir_raster_depth_kernel") : "ir_raster_kernel",
                             bins.tiles_x, vb_shade ? DIV_ROUND_UP(target->state.height, 4) : bins.tiles_y,
                             target->state.layers * shade_split, vb_shade ? 64 : 16 * bins.tile_height, 1,
                             1,
                             vb_shade ? 0 : ir_raster_tile_bytes(bins.tile_words,
                                                  bins.tile_height),
                             vb_shade ? shade_args : fs_args))
                        IR_SUBMIT_FAIL("epoch raster submission");
                     unsigned replay_x = bins.tiles_x, replay_y = bins.tiles_y;
                     if (!ir_debug(IR_DEBUG_NO_COMPACT_REPLAY)) {
                        replay_x = ir_vb_replay_grid(hip, 16 * bins.tile_height, 1,
                                                     bins.tiles_x * bins.tiles_y);
                        replay_y = 1;
                     }
                     if (vb_shade && ir_debug(IR_DEBUG_VB_REPLAY_STATS)) {
                        void *census_args[] = {&original_planes, &replay_x, &replay_y};
                        if (!ir_hip_launch(frame->module, "ir_vb_replay_census_kernel",
                              1, 1, 1, 64, 1, 1, 0, census_args))
                           IR_SUBMIT_FAIL("visibility replay census submission");
                     }
                     if (vb_shade &&
                         (!ir_hip_launch(frame->module, "ir_vb_commit_kernel", bins.tiles_x,
                            DIV_ROUND_UP(target->state.height, 4), 1, 64, 1, 1, 0, shade_args) ||
                          !ir_hip_launch(frame->module, epoch->compact ? "ir_vb_replay_kernel_compact" : "ir_vb_replay_kernel", replay_x,
                            replay_y, 1, 16 * bins.tile_height, 1, 1,
                            ir_raster_tile_bytes(bins.tile_words, bins.tile_height), fs_args)))
                        IR_SUBMIT_FAIL("visibility commit/replay submission");
                  }
                  first += bins.count;
               }
            }
            if (epoch->fs_split) {
               void *split_args[] = {&frame->device, &frame->scratch, &commands, &error};
               const struct ir_target *target_info = ir_hip_target(hip);
               if (!ir_hip_launch(frame->module, "ir_fs_split_finish",
                     MAX2(target_info->cus * 4, 1), 1, 1, target_info->wave_size, 1, 1, 0, split_args))
                  IR_SUBMIT_FAIL("fragment continuation submission");
            }
            window += epoch->tess_batched ? window_count : 1;
         }
         if (epoch->indirect && epoch->tess_groups) {
            void *base_args[] = {&frame->device, &frame->scratch, &commands};
            if (!ir_hip_launch(frame->module, "ir_tess_indirect_generated_base",
                                   epoch->command_count, 1, 1, 1, 1, 1, 0, base_args))
               IR_SUBMIT_FAIL("tessellation generated primitive carry");
         }
         if (epoch->indirect) {
            void *done = (uint8_t *)frame->device + epoch->indirect +
                         offsetof(struct ir_indirect, done);
            if (!ir_hip_copy_d2h(hip, &indirect_done, done, sizeof(indirect_done)))
               IR_SUBMIT_FAIL("indirect continuation");
         }
      } while (epoch->indirect && !indirect_done);
   }
   return true;
}
#undef IR_SUBMIT_FAIL

/* Everything the bounds kernel reads for a draw: the index stream (address,
 * size, type, first, count, base vertex, restart) and the cull input's pull
 * element (address, extent, stride, format, divisor). Draws with equal keys
 * within one deferral window fetch identical bounds: admission proves the
 * window's submits disjoint, including their vertex and index buffer reads,
 * so no buffer they read changes inside the window. */
struct ir_cull_key {
   unsigned long long indices, index_bytes;
   unsigned index_size, start, count, restart, restart_index;
   int base_vertex;
   struct ir_vertex_element element;
};

static bool
ir_cull_key(struct ir_frame *frame, const struct ir_epoch_command *c, unsigned input,
            struct ir_cull_key *key)
{
   const struct ir_vertex_state *v = ir_frame_data(frame, c->vertex_state);
   memset(key, 0, sizeof(*key));
   for (unsigned a = 0; a < v->num_elements; a++)
      if (v->elements[a].slot == input - 1) {
         key->element = v->elements[a];
         key->indices = v->indices;
         key->index_bytes = v->index_bytes;
         key->index_size = v->index_size;
         key->start = v->start;
         key->count = v->count;
         key->restart = v->restart;
         key->restart_index = v->restart ? v->restart_index : 0;
         key->base_vertex = v->index_size ? v->base_vertex : 0;
         return true;
      }
   return false;
}

static uint32_t
ir_cull_key_hash(const void *key)
{
   return _mesa_hash_data(key, sizeof(struct ir_cull_key));
}

static bool
ir_cull_key_equal(const void *a, const void *b)
{
   return !memcmp(a, b, sizeof(struct ir_cull_key));
}

/* True if no command of the frame can write any byte the key's bounds read:
 * its index stream and its position element's extent. */
static bool
ir_cull_key_invariant(const struct ir_frame *frame, const struct ir_cull_key *key)
{
   const struct ir_command_stream *s = frame->recorded ? frame->recorded : &frame->stream;
   if (!s->writes_known)
      return false;
   uint64_t reads[2][2] = {
      {key->indices, key->indices + (key->index_size ? key->index_bytes : 0)},
      {key->element.address, key->element.address + key->element.size},
   };
   for (unsigned r = 0; r < 2; r++) {
      if (reads[r][1] < reads[r][0])
         return false;
      for (unsigned i = 0; i < s->write_count; i++)
         if (reads[r][0] < s->writes[2 * i + 1] && s->writes[2 * i] < reads[r][1])
            return false;
   }
   return true;
}

/* Bounds, test and apply for the draw-cull records of `count` cameras of one
 * stage, launched before their vertex work. Launch failure leaves every work
 * entry intact, i.e. nothing is culled. The cull module is separate from the
 * frame module; a frame without one does not cull. */
static bool
ir_cull_emit(struct ir_exec_context *ctx, struct ir_frame *const *frames,
             struct ir_epoch *const *epochs, unsigned count,
             void *upload_device, void *upload_host, size_t upload_bytes)
{
   struct ir_hip *hip = ctx->screen->hip;
   struct ir_hip_module *module = NULL;
   struct ir_cull_batch batch = {{0}};
   STATIC_ASSERT(IR_CULL_BATCH >= IR_MAX_BATCH);
   struct ir_cull_key keys[256];
   struct ir_cull_ref key_owner[256];
   unsigned key_count = 0, vertices = 0, draws = 0, work = 0;
   unsigned classify = 0, classify_setup = 0, classify_vertex = 0;
   size_t owner_bytes = 0;
   for (unsigned i = 0; i < count; i++) {
      struct ir_frame *frame = frames[i];
      struct ir_epoch *e = epochs[i];
      /* Fragment-split epochs replay their single command's primitives
       * through a separate queue, and the line stipple prefix reads every
       * setup work entry's command; leave both untouched. */
      if (!e->cull_count || !e->vertex_groups || e->fs_split || e->line_stipple)
         continue;
      struct ir_hip_module *m = ir_cull_module_get(ctx->screen, frame);
      if (!m || (module && m != module))
         continue;
      module = m;
      /* Host copies of this camera's records; the owner table lives in the
       * upload space reserved after them and is uploaded here. */
      const struct ir_cull_draw *records = ir_frame_data(frame, e->cull_draws);
      const struct ir_epoch_command *commands = ir_frame_data(frame, e->commands);
      struct ir_cull_ref *owners = (void *)((uint8_t *)frame->host + e->cull_draws +
                                            e->cull_count * sizeof(struct ir_cull_draw));
      /* Bounds of an invariant key computed by an earlier epoch of the same
       * frame are complete before this launch (stream order) and still exact. */
      bool reuse = count == 1 && !upload_device && !ir_rdebug(IR_RDEBUG_NO_CULL_REUSE);
      if (reuse && !frame->cull_cache) {
         frame->cull_cache_mem = ralloc_context(NULL);
         frame->cull_cache = frame->cull_cache_mem ?
            _mesa_hash_table_create(frame->cull_cache_mem, ir_cull_key_hash, ir_cull_key_equal) : NULL;
      }
      reuse &= frame->cull_cache != NULL;
      for (unsigned d = 0; d < e->cull_count; d++) {
         struct ir_cull_ref self = {i, d, 0};
         struct ir_cull_key key;
         owners[d] = self;
         if (!ir_cull_key(frame, &commands[records[d].command], records[d].input, &key))
            continue;
         unsigned k = 0;
         while (k < key_count && memcmp(&keys[k], &key, sizeof(key)))
            k++;
         if (k < key_count) {
            owners[d] = key_owner[k];
            continue;
         }
         bool invariant = reuse && ir_cull_key_invariant(frame, &key);
         if (invariant) {
            struct hash_entry *hit = _mesa_hash_table_search(frame->cull_cache, &key);
            if (hit) {
               owners[d] = (struct ir_cull_ref){~0u, ~0u, (uintptr_t)hit->data};
               continue;
            }
         }
         vertices = MAX2(vertices, key.count);
         if (key_count < ARRAY_SIZE(keys)) {
            keys[key_count] = key;
            key_owner[key_count++] = self;
         }
         if (invariant) {
            struct ir_cull_key *stored = ralloc(frame->cull_cache_mem, struct ir_cull_key);
            if (stored) {
               *stored = key;
               _mesa_hash_table_insert(frame->cull_cache, stored, (void *)((uintptr_t)frame->device +
                  e->cull_draws + d * sizeof(struct ir_cull_draw)));
            }
         }
      }
      size_t table = e->cull_draws + e->cull_count * sizeof(struct ir_cull_draw);
      if (upload_device) {
         size_t bytes = e->cull_count * sizeof(struct ir_cull_ref);
         memcpy((uint8_t *)upload_host + upload_bytes + owner_bytes,
                (uint8_t *)frame->host + table, bytes);
         batch.owners[i] = (uintptr_t)upload_device + upload_bytes + owner_bytes;
         owner_bytes += bytes;
      } else if (!ir_hip_copy_h2d_async(hip, (uint8_t *)frame->device + table,
                                       (uint8_t *)frame->host + table,
                                       e->cull_count * sizeof(struct ir_cull_ref))) {
         return false;
      }
      batch.arena[i] = (uintptr_t)frame->device;
      batch.commands[i] = (uintptr_t)frame->device + e->commands;
      batch.draws[i] = (uintptr_t)frame->device + e->cull_draws;
      if (!upload_device)
         batch.owners[i] = (uintptr_t)frame->device + table;
      batch.vertex_work[i] = (uintptr_t)frame->device + e->vertex_work;
      batch.setup_work[i] = (uintptr_t)frame->device + e->setup_work;
      /* Atomic depth epochs read primitive records only through the setup
       * survivor bitmap (compaction, work items, raster): rejected slots are
       * never read, so their empty records need not be written. */
      bool keep_records = !(count == 1 && !upload_device && e->compact && e->depth_atomic &&
                       !ir_debug(IR_DEBUG_NO_BIN_LIVE) && !ir_debug(IR_DEBUG_DEPTH_STATS) &&
                       !ir_rdebug(IR_RDEBUG_CULL_RECORDS) && !ir_debug(IR_DEBUG_PREPASS_VERIFY));
      batch.primitives[i] = keep_records ? (uintptr_t)frame->scratch + e->primitive_offset : 0;
      batch.count[i] = e->cull_count;
      /* Classify the setup groups of large draws (ir_cull_classify_kernel). */
      for (unsigned d = 0; d < e->cull_count && !ir_debug(IR_DEBUG_NO_PREPASS); d++) {
         const struct ir_epoch_command *c = &commands[records[d].command];
         if (c->count < IR_CULL_CLASSIFY_TRIANGLES || batch.classify_count[i] >= IR_CULL_CLASSIFY ||
             c->vertex_triangles)
            continue;
         batch.classify[i][batch.classify_count[i]++] = d;
         classify = MAX2(classify, batch.classify_count[i]);
         classify_setup = MAX2(classify_setup, records[d].setup_count);
         classify_vertex = MAX2(classify_vertex, records[d].vertex_count);
      }
      draws = MAX2(draws, e->cull_count);
      work = MAX2(work, e->cull_work);
   }
   if (upload_device && !ir_hip_copy_h2d_async(hip, upload_device, upload_host,
                                              upload_bytes + owner_bytes))
      return false;
   if (!module || !draws)
      return true;
   if (classify && ir_debug(IR_DEBUG_PREPASS_VERIFY)) {
      /* Skip nothing; ir_cull_verify_finish checks the decisions after setup. */
      if (!ir_cull_verify_pending)
         ir_cull_verify_pending = calloc(IR_CULL_VERIFY_SLOTS, sizeof(*ir_cull_verify_pending));
      if (ir_cull_verify_pending && ir_cull_verify_count < IR_CULL_VERIFY_SLOTS) {
         batch.verify = ir_cull_verify_count + 1;
         ir_cull_verify_pending[ir_cull_verify_count++] = (struct ir_cull_verify){
            module, batch, classify, classify_setup, count};
      } else {
         classify = 0;
      }
   }
   void *args[] = {&batch};
   return (!vertices ||
           ir_hip_launch(module, "ir_cull_bounds_kernel", DIV_ROUND_UP(vertices, 256 * 16),
                         draws, count, 256, 1, 1, 0, args)) &&
          ir_hip_launch(module, "ir_cull_test_kernel", draws, 1, count, 64, 1, 1, 0, args) &&
          ir_hip_launch(module, "ir_cull_apply_kernel", MIN2(work, 64), draws, count, 256, 1, 1, 0, args) &&
          (!classify ||
           (ir_hip_launch(module, "ir_cull_classify_kernel", classify_setup, classify, count, 256, 1, 1, 0, args) &&
            ir_hip_launch(module, "ir_cull_classify_apply_kernel", MIN2(DIV_ROUND_UP(classify_vertex, 256), 32),
                          classify, count, 256, 1, 1, 0, args)));
}

static bool
ir_cull_verify_finish(void)
{
   bool ok = true;
   for (unsigned i = 0; i < ir_cull_verify_count; i++) {
      struct ir_cull_verify *v = &ir_cull_verify_pending[i];
      void *args[] = {&v->batch};
      ok &= ir_hip_launch(v->module, "ir_cull_verify_kernel", v->setup, v->classify, v->count,
                          256, 1, 1, 0, args) &&
            ir_hip_launch(v->module, "ir_cull_verify_report", 1, 1, 1, 1, 1, 1, 0, NULL);
   }
   ir_cull_verify_count = 0;
   return ok;
}

struct ir_batch_member {
   struct ir_frame *frame;
   struct ir_epoch *epoch;
};

/* Admission already proves distinct chains disjoint. A clear stage can keep
 * its ordered resource/rectangle interpreter and simply add a camera axis. */
static bool
ir_emit_clear_cameras(struct ir_exec_context *ctx, struct ir_batch_member *m, unsigned count)
{
   struct ir_hip_clear_cameras batch = {0};
   unsigned blocks = 0, resources = 1;
   STATIC_ASSERT(IR_MAX_BATCH <= IR_HIP_TINY_BATCH);
   for (unsigned i = 0; i < count; i++) {
      const struct ir_cmd *cmd = m[i].epoch->clear;
      const struct ir_hip_clear_batch *b = &cmd->clear.batch;
      batch.camera[i] = (struct ir_hip_clear_camera){
         (uintptr_t)m[i].frame->device + cmd->clear.offset,
         b->pixels, b->resources, b->commands, b->vector_blocks != 0};
      unsigned n = b->vector_blocks ? b->vector_blocks :
         MIN2(DIV_ROUND_UP(b->pixels, 256), 65535);
      blocks = MAX2(blocks, n);
      resources = MAX2(resources, b->vector_blocks ? b->resources : 1);
   }
   return ir_hip_clear_cameras(ctx->screen->hip, &batch, count, blocks, resources);
}

/* Launches one stage of a group of disjoint cameras sharing a module, one
 * launch per kernel. The
 * per-camera order of every kernel is unchanged; only blockIdx.z selects a
 * camera, and each camera reads and writes only its own planes and scratch. */
static bool
ir_emit_batch(struct ir_exec_context *ctx, struct ir_batch_member *m, unsigned count)
{
   struct ir_hip *hip = ctx->screen->hip;
   struct ir_frame *leader = m[0].frame;
   struct ir_hip_module *module = leader->module;
   bool compact = m[0].epoch->compact;
   size_t bin_plane = compact ? sizeof(struct ir_compact_plane) : sizeof(struct ir_frame_plane);
   uint8_t *host = (uint8_t *)leader->host + m[0].epoch->batch_table;
   uint8_t *device = (uint8_t *)leader->device + m[0].epoch->batch_table;
   struct ir_frame_plane *setup = (void *)host, *shade = setup + count;
   const void **cameras = (const void **)(shade + count);
   struct ir_vertex_camera *vertex = (struct ir_vertex_camera *)(cameras + count);
   uint8_t *bin_host = (uint8_t *)(vertex + count);
   unsigned bin_count = 0, setup_groups = 0, tiles_x = 0, tiles_y = 0, rows = 0, blocks = 0, tile_bytes = 0;
   unsigned compact_groups = 0, vertex_groups = 0;
   size_t pixels = 0;
   unsigned bin_total = 0;
   for (unsigned i = 0; i < count; i++)
      bin_total += DIV_ROUND_UP(m[i].epoch->primitives, IR_BIN_BATCH);
   struct ir_frame_plane *bin_planes = malloc(bin_total * sizeof(*bin_planes));
   if (!bin_planes)
      return false;
   bin_total = 0;
   for (unsigned i = 0; i < count; i++) {
      struct ir_frame *frame = m[i].frame;
      struct ir_epoch *e = m[i].epoch;
      unsigned ranges = DIV_ROUND_UP(e->primitives, IR_BIN_BATCH);
      const struct ir_frame_plane *p = ir_frame_data(frame, e->planes);
      setup[i] = shade[i] = *p;
      /* Batched setup visits every work entry: no survivor lists. */
      setup[i].setup_list = setup[i].setup_list_count = NULL;
      /* Feedback reads of attachments must finish across the entire epoch
       * before any shade block publishes stores (legacy commit had this join). */
      bool feedback = ir_epoch_dependency(frame, e->target, e->target);
      unsigned *post = !feedback && e->primitives == 1 && e->setup_groups == 1 && !p->depth &&
         !ir_debug(IR_DEBUG_NO_POST_VB) ?
         p->vb_fallback + (size_t)p->bins.tiles_x * p->bins.tiles_y : NULL;
      setup[i].vb_post = shade[i].vb_post = post;
      if (compact && !ir_debug(IR_DEBUG_NO_BIN_LIVE))
         setup[i].bin_live = (void *)((uint8_t *)frame->scratch + e->bin_live);
      memcpy(bin_host + (size_t)bin_count * bin_plane,
             ir_frame_data(frame, compact ? e->compact_planes : e->planes), ranges * bin_plane);
      for (unsigned r = 0; r < ranges; r++) {
         struct ir_frame_plane *bp = compact ?
            &((struct ir_compact_plane *)(bin_host + (size_t)bin_count * bin_plane))[r].plane :
            &((struct ir_frame_plane *)(bin_host + (size_t)bin_count * bin_plane))[r];
         bp->vb_post = post;
         bp->bin_live = setup[i].bin_live;
      }
      cameras[i] = device + (bin_host - host) + (size_t)bin_count * bin_plane;
      for (unsigned r = 0; r < ranges; r++) {
         bin_planes[bin_total] = p[r];
         bin_planes[bin_total++].vb_post = post;
      }
      bin_count += ranges;
      vertex[i] = (struct ir_vertex_camera){
         .arena = frame->device, .scratch = frame->scratch,
         .commands = (void *)((uint8_t *)frame->device + e->commands),
         .work = (void *)((uint8_t *)frame->device + e->vertex_work),
         .error = frame->device, .groups = e->vertex_groups,
      };
      vertex_groups = MAX2(vertex_groups, e->vertex_groups);
      setup_groups = MAX2(setup_groups, e->setup_groups);
      compact_groups = MAX2(compact_groups, DIV_ROUND_UP(e->primitives, IR_BIN_CHUNK));
      pixels = MAX2(pixels, (size_t)p->state.width * p->state.height);
      tiles_x = MAX2(tiles_x, p->bins.tiles_x);
      tiles_y = MAX2(tiles_y, p->bins.tiles_y);
      rows = MAX2(rows, DIV_ROUND_UP(p->state.height, 4));
      blocks += p->bins.tiles_x * DIV_ROUND_UP(p->state.height, 4);
      tile_bytes = MAX2(tile_bytes, ir_raster_tile_bytes(p->bins.tile_words, p->bins.tile_height));
   }
   size_t bytes = (bin_host - host) + (size_t)bin_count * bin_plane;
   void *setup_planes = device, *shade_planes = device + count * sizeof(*setup);
   void *camera_table = device + 2 * count * sizeof(*setup);
   void *bin_table = device + (bin_host - host);
   /* The per-camera slice rule targets one camera per launch; a batch of count
    * cameras already multiplies the blocks per launch, so split each tile less. */
   unsigned base = ir_raster_vb_slices(&shade[0].bins);
   /* Batched shade waves still wait on one long FS call each: offer more. */
   unsigned slices = CLAMP(2 * base / count, MIN2(4u, base), base), split = ir_vb_shade_split(hip, blocks, 16);
   unsigned raster_threads = 16 * m[0].epoch->bins.tile_height;
   /* Chunk workers each contain one wave. Derive one resident scheduling
    * wave-set from the device SIMD count and raster register budget; the
    * device work-prefix remains the exact bound for the grid-stride loop. */
   const struct ir_target *target = ir_hip_target(hip);
   unsigned chunk_grid = MAX2(ir_hip_compute_units(hip), 1) *
                         MAX2(target->simds_per_cu, 1) *
                         MAX2(ir_target_waves_per_eu(target, IR_KERNEL_RASTER), 1);
   void *setup_args[] = {&setup_planes};
   void *shade_args[] = {&shade_planes, &split};
   void *commit_args[] = {&shade_planes};
   void *raster_args[] = {&camera_table, &slices};
   void *replay_args[] = {&camera_table};
   /* Per-group work that must precede vertex shading goes here. */
   {
      struct ir_frame *frames[IR_MAX_BATCH];
      struct ir_epoch *epochs[IR_MAX_BATCH];
      for (unsigned i = 0; i < count; i++) {
         frames[i] = m[i].frame;
         epochs[i] = m[i].epoch;
      }
      if (!ir_cull_emit(ctx, frames, epochs, count, device, host, bytes))
         goto fail;
   }
   void *vertex_table = device + ((uint8_t *)vertex - host);
   void *vs_args[] = {&vertex_table};
   if (vertex_groups && !ir_hip_launch(module, "ir_vertex_batch_kernel",
          vertex_groups, 1, count, IR_EXEC_BLOCK_THREADS, 1, 1, 0, vs_args))
      goto fail;
   void *compact_args[] = {&camera_table};
   if (compact && !ir_debug(IR_DEBUG_NO_BIN_LIVE) &&
       !ir_hip_launch(module, "ir_bin_live_clear_batch",
                      DIV_ROUND_UP(compact_groups * 4, 256), 1, count,
                      256, 1, 1, 0, compact_args))
      goto fail;
   if (!ir_hip_launch(module, "ir_setup_kernel", setup_groups, 1, count,
                      IR_EXEC_BLOCK_THREADS, 1, 1, 0, setup_args))
      goto fail;
   if (!ir_cull_verify_finish())
      goto fail;
   /* Compact tables of every camera are reached through camera_table. */
   if (compact &&
       (!ir_hip_launch(module, "ir_bin_compact_count_batch", compact_groups, 1, count, 256, 1, 1, 0, compact_args) ||
        !ir_hip_launch(module, "ir_bin_compact_prefix_batch", 1, 1, count, 256, 1, 1, 0, compact_args) ||
        !ir_hip_launch(module, "ir_bin_compact_scatter_batch", compact_groups, 1, count, 256, 1, 1, 0, compact_args)))
      goto fail;
   bool built = ir_bins_build(leader, bin_table, bin_planes, bin_count, compact);
   free(bin_planes);
   if (!built)
      return false;
   bool chunked = !ir_debug(IR_DEBUG_NO_CHUNK_VB);
   if (chunked &&
       !ir_hip_launch(module, compact ? "ir_raster_vb_work_prefix_batch_compact" : "ir_raster_vb_work_prefix_batch",
                      1, 1, count, 256, 1, 1, 0, compact_args))
      return false;
   unsigned replay_x = tiles_x, replay_y = tiles_y;
   if (!ir_debug(IR_DEBUG_NO_COMPACT_REPLAY)) {
      replay_x = ir_vb_replay_grid(hip, raster_threads, count, tiles_x * tiles_y);
      replay_y = 1;
   }
   void *clear_args[] = {&shade_planes};
   bool census = ir_debug(IR_DEBUG_VB_REPLAY_STATS);
   void *census_args[] = {&shade_planes, &replay_x, &replay_y};
   return ir_hip_launch(module, "ir_vb_clear_batch_kernel", MIN2(DIV_ROUND_UP(pixels, 256), 2048), 1, count,
                        256, 1, 1, 0, clear_args) &&
          (chunked ?
           ir_hip_launch(module, compact ? "ir_raster_vb_chunk_batch_kernel_compact" : "ir_raster_vb_chunk_batch_kernel",
                         chunk_grid, 1, count, 64, 1, 1, 0, compact_args) :
           ir_hip_launch(module, compact ? "ir_raster_vb_batch_kernel_compact" : "ir_raster_vb_batch_kernel",
                         tiles_x, tiles_y, slices * count, raster_threads, 1, 1, 0, raster_args)) &&
          ir_hip_launch(module, "ir_vb_shade_batch_kernel", tiles_x, rows, count * split, 64, 1, 1, 0, shade_args) &&
          (!census || ir_hip_launch(module, "ir_vb_replay_census_kernel",
                                   1, 1, count, 64, 1, 1, 0, census_args)) &&
          ir_hip_launch(module, "ir_vb_commit_kernel", tiles_x, rows, count, 64, 1, 1, 0, commit_args) &&
          ir_hip_launch(module, compact ? "ir_vb_replay_batch_kernel_compact" : "ir_vb_replay_batch_kernel",
                        replay_x, replay_y, count, raster_threads, 1, 1, tile_bytes, replay_args);
fail:
   free(bin_planes);
   return false;
}

/* Deferred frames are prepared and uploaded but launch nothing until flushed;
 * they may only be emitted serially or batched with frames of other submits. */
static bool
ir_frame_batchable(const struct ir_frame *frame)
{
   util_dynarray_foreach(&frame->epochs, struct ir_epoch, e) {
      if (e->transfer) {
         struct ir_hip_copy_record copy;
         if (e->transfer->type != IR_CMD_COPY || !ir_copy_record(&e->transfer->copy, &copy))
            return false;
      }
      if (e->compute || e->device_draw_count || e->indirect || e->tess_batched || e->fs_split)
         return false;
   }
   return true;
}

/* Epoch s of deferred chain c (a submit's frames concatenated), or NULL. */
static struct ir_epoch *
ir_chain_epoch(struct ir_exec_context *ctx, unsigned c, unsigned s, struct ir_frame **frame)
{
   for (unsigned i = ctx->chain_first[c]; i < ctx->chain_first[c + 1]; i++) {
      unsigned n = util_dynarray_num_elements(&ctx->deferred[i]->epochs, struct ir_epoch);
      if (s < n) {
         *frame = ctx->deferred[i];
         return util_dynarray_element(&ctx->deferred[i]->epochs, struct ir_epoch, s);
      }
      s -= n;
   }
   return NULL;
}

/* Preparation fixes every arena-relative pointer before this pack. Upload the
 * immutable frame arenas in one pinned block, then scatter to their original
 * addresses in one launch. Keeping those addresses avoids rebasing descriptors
 * and preserves scratch/recording ABI. The leader shares every frame's fence,
 * so neither host staging nor the device block can be reused while in flight. */
static bool
ir_deferred_upload(struct ir_exec_context *ctx)
{
   struct ir_hip *hip = ctx->screen->hip;
   for (unsigned first = 0; first < ctx->deferred_count; first += IR_HIP_TINY_BATCH) {
      unsigned count = MIN2(ctx->deferred_count - first, IR_HIP_TINY_BATCH);
      struct ir_frame *leader = ctx->deferred[first];
      if (count == 1) {
         if (!ir_hip_copy_h2d_async(hip, leader->device, leader->host, ir_frame_upload_size(leader)))
            return false;
         continue;
      }
      size_t bytes = align64(count * sizeof(struct ir_hip_copy_record), 64);
      for (unsigned i = 0; i < count; i++) {
         size_t n = align64(ir_frame_upload_size(ctx->deferred[first + i]), 64);
         if (n > SIZE_MAX - bytes)
            return false;
         bytes += n;
      }
      if (leader->batch_upload_capacity < bytes) {
         ir_hip_free(hip, leader->batch_upload_device);
         ir_hip_free_pinned(hip, leader->batch_upload_host);
         leader->batch_upload_host = ir_hip_alloc_pinned(hip, bytes);
         leader->batch_upload_device = ir_hip_alloc(hip, bytes);
         leader->batch_upload_capacity = bytes;
      }
      if (!leader->batch_upload_host || !leader->batch_upload_device)
         return false;
      struct ir_hip_copy_record *records = leader->batch_upload_host;
      size_t offset = align64(count * sizeof(*records), 64);
      uint64_t max_bytes = 0;
      for (unsigned i = 0; i < count; i++) {
         struct ir_frame *frame = ctx->deferred[first + i];
         size_t n = ir_frame_upload_size(frame);
         memcpy((uint8_t *)leader->batch_upload_host + offset, frame->host, n);
         records[i] = (struct ir_hip_copy_record){(uintptr_t)frame->device,
            (uintptr_t)leader->batch_upload_device + offset, n};
         max_bytes = MAX2(max_bytes, n);
         offset += align64(n, 64);
      }
      if (!ir_hip_copy_h2d_async(hip, leader->batch_upload_device, leader->batch_upload_host, bytes) ||
          !ir_hip_copy_batch(hip, leader->batch_upload_device, count, max_bytes))
         return false;
   }
   return true;
}

/* Emits deferred submits as a wavefront: epoch s of every submit, then s + 1.
 * Each submit's epochs still run in order on the one stream, so per-camera
 * scratch aliasing and intra-submit order are unchanged; submits are disjoint
 * by admission. Batchable VB epochs of a stage that share a module and tile
 * shape launch each kernel once with z over cameras; every other epoch is
 * emitted per camera exactly as before. Unbatchable frames emit serially. */
static bool
ir_submit_emit_deferred(struct ir_exec_context *ctx)
{
   struct ir_hip *hip = ctx->screen->hip;
   if (!ir_deferred_upload(ctx))
      return false;
   bool wavefront = ctx->deferred_chains > 1;
   for (unsigned i = 0; wavefront && i < ctx->deferred_count; i++)
      wavefront = ir_frame_batchable(ctx->deferred[i]);
   if (!wavefront) {
      for (unsigned i = 0; i < ctx->deferred_count; i++) {
         struct ir_frame *frame = ctx->deferred[i];
         if (!ir_submit_emit(ctx, frame, NULL, frame->epochs.data, util_dynarray_end(&frame->epochs)))
            return false;
      }
      return true;
   }
   unsigned chains = ctx->deferred_chains;
   for (unsigned s = 0;; s++) {
      bool done[IR_MAX_FRAMES] = {0}, any = false;
      for (unsigned c = 0; c < chains; c++) {
         struct ir_frame *leader;
         struct ir_epoch *e = done[c] ? NULL : ir_chain_epoch(ctx, c, s, &leader);
         if (!e)
            continue;
         any = true;
         struct ir_batch_member group[IR_MAX_BATCH] = {{leader, e}};
         unsigned count = 1;
         if (e->transfer && e->batch_table && e->transfer->type == IR_CMD_COPY) {
            struct ir_hip_copy_record *host = (void *)((uint8_t *)leader->host + e->batch_table);
            void *device = (uint8_t *)leader->device + e->batch_table;
            if (!ir_copy_record(&e->transfer->copy, &host[0]))
               return false;
            uint64_t bytes = host[0].bytes;
            for (unsigned d = c + 1; d < chains && count < IR_MAX_BATCH; d++) {
               struct ir_frame *frame;
               struct ir_epoch *o = done[d] ? NULL : ir_chain_epoch(ctx, d, s, &frame);
               if (o && o->transfer && o->batch_table && o->transfer->type == IR_CMD_COPY &&
                   ir_copy_record(&o->transfer->copy, &host[count])) {
                  bytes = MAX2(bytes, host[count].bytes);
                  done[d] = true;
                  count++;
               }
            }
            if (count > 1) {
               if (!ir_hip_copy_h2d_async(hip, device, host, count * sizeof(*host)) ||
                   !ir_hip_copy_batch(hip, device, count, bytes))
                  return false;
               continue;
            }
         }
         if (e->clear) {
            for (unsigned d = c + 1; d < chains && count < IR_MAX_BATCH; d++) {
               struct ir_frame *frame;
               struct ir_epoch *o = done[d] ? NULL : ir_chain_epoch(ctx, d, s, &frame);
               if (o && o->clear) {
                  done[d] = true;
                  group[count++] = (struct ir_batch_member){frame, o};
               }
            }
            if (count > 1) {
               if (!ir_emit_clear_cameras(ctx, group, count))
                  return false;
               continue;
            }
         }
         bool batchable = e->batch_table && ir_epoch_batchable(e);
         for (unsigned d = c + 1; batchable && d < chains && count < IR_MAX_BATCH; d++) {
            struct ir_frame *frame;
            struct ir_epoch *o = done[d] ? NULL : ir_chain_epoch(ctx, d, s, &frame);
            if (o && o->batch_table && ir_epoch_batchable(o) && frame->module == leader->module &&
                o->cull_count <= e->cull_count &&
                o->compact == e->compact &&
                o->bins.tile_height == e->bins.tile_height && o->bins.tile_words == e->bins.tile_words &&
                ir_raster_vb_slices(&o->bins) == ir_raster_vb_slices(&e->bins) &&
                DIV_ROUND_UP(o->primitives, IR_BIN_BATCH) <= DIV_ROUND_UP(e->primitives, IR_BIN_BATCH)) {
               done[d] = true;
               group[count++] = (struct ir_batch_member){frame, o};
            }
         }
         if (count > 1 ? !ir_emit_batch(ctx, group, count) :
             !ir_submit_emit(ctx, leader, NULL, e, e + 1))
            return false;
         if (count > 1 && ir_debug(IR_DEBUG_HAZARDS))
            mesa_logi("batch: emitted %u cameras in one visibility launch", count);
      }
      if (!any)
         return true;
   }
}

/* The screen submission mutex also protects its context recorder list. */
static void
ir_submit_execute(struct ir_exec_context *ctx, struct ir_fence **fence,
                  struct ir_frame_plane *plane, const struct ir_compile_plan *plan)
{
   struct ir_hip *hip = ctx->screen->hip;
   struct ir_frame *frame = ctx->frames[ctx->current_frame];
   if (ir_hip_device_reset(hip)) {
      ir_submission_fail(ctx->screen, "device already lost before frame submission");
      if (fence)
         ir_fence_reference(fence, NULL);
      return;
   }
   if (!frame->fence)
      ir_command_stream_finish_clears(&frame->stream);
#define IR_SUBMIT_FAIL(message) do { \
   if (ctx->submission.context_owned) { \
      ir_submission_fail(ctx->screen, message); \
      ctx->submit_failed = true; goto device_lost; \
   } \
   if (ir_hip_device_reset(hip)) { \
      ir_submission_fail(ctx->screen, message); goto device_lost; \
   } \
   ir_reject(message); \
} while (0)
   bool pending = !frame->fence && frame->stream.commands.size;
   if (!pending && !fence)
      return;
   if (pending) {
      if (!ir_submit_prepare(ctx, frame, plane, plan) ||
          !ir_submit_emit(ctx, frame, plane, frame->epochs.data,
                          util_dynarray_end(&frame->epochs)))
         goto device_lost;
      if (!plane && !ir_hip_copy_d2h_async(hip, frame->host, frame->device, sizeof(uint32_t)))
         IR_SUBMIT_FAIL("frame status submission");
   }
   util_dynarray_clear(&frame->variants);
   util_dynarray_clear(&frame->epochs);
   if (plane)
      return;
   struct ir_fence *f = CALLOC_STRUCT(ir_fence);
   if (!f)
      IR_SUBMIT_FAIL("fence allocation");
   f->refs = 1;
   f->event = ir_hip_event_record(hip);
   if (!f->event) {
      FREE(f);
      IR_SUBMIT_FAIL("frame event submission");
   }
   if (pending) {
      ir_fence_reference(&frame->fence, f);
      ctx->current_frame = (ctx->current_frame + 1) % ctx->frame_count;
   }
   if (fence)
      ir_fence_reference(fence, f);
   ir_fence_reference(&f, NULL);
   return;
device_lost:
   /* A native software failure may leave stream-ordered metadata uploads queued
    * without a completion fence. Retire them before recycling their host bytes. */
   if (ctx->submit_failed && !ir_hip_device_reset(hip))
      ir_hip_synchronize(hip);
   /* Failed queue work is not successful rendering. Stop submitting immediately;
    * the reset callback reports UNKNOWN and fences remain unfulfilled. */
   util_dynarray_clear(&frame->variants);
   util_dynarray_clear(&frame->epochs);
   if (fence)
      ir_fence_reference(fence, NULL);
#undef IR_SUBMIT_FAIL
}

void
ir_exec_submit(struct ir_exec_context *ctx, struct ir_fence **fence)
{
   ir_submit_execute(ctx, fence, NULL, NULL);
}

/* Bound the first package to independent, single-epoch frame planes. Shared
 * immutable mesh/texture reads are allowed; imported aliases use resource_alias.
 * No frame waits for a batch window; only work already recorded is eligible.
 */
static bool
ir_batch_eligible(struct ir_exec_context *ctx, struct ir_bins *shape)
{
   struct ir_frame *frame = ctx->frames[ctx->current_frame];
   if (frame->stream.statistics || ctx->robust || frame->fence || ctx->active_occlusion || ctx->active_primitive_queries)
      return false;
   ir_command_stream_finish_clears(&frame->stream);
   struct ir_cmd_draw *target = NULL;
   unsigned primitives = 0;
   util_dynarray_foreach(&frame->stream.commands, struct ir_cmd, cmd) {
      if (cmd->type == IR_CMD_DISPATCH || cmd->type == IR_CMD_BARRIER)
         return false;
      if ((cmd->type == IR_CMD_DRAW)) {
         if (!target)
            target = &cmd->d;
         if (cmd->d.state.depth_only || cmd->d.program->gs || cmd->d.indirect || cmd->d.stream_output ||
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
   struct ir_cmd *head = util_dynarray_element(&frame->stream.commands, struct ir_cmd, 0);
   if (!(head->type == IR_CMD_DRAW) && (util_dynarray_num_elements(&frame->stream.commands, struct ir_cmd) < 2 ||
       !(util_dynarray_element(&frame->stream.commands, struct ir_cmd, 1)->type == IR_CMD_DRAW)))
      return false;
   util_dynarray_foreach(&frame->stream.commands, struct ir_cmd, cmd) {
      if (!(cmd->type == IR_CMD_DRAW)) {
         if (!ir_epoch_clear_compatible(frame, cmd, target) ||
             cmd->clear.batch.commands > IR_BIN_BATCH - primitives)
            return false;
         primitives += cmd->clear.batch.commands;
      }
   }
   unsigned words = 0;
   for (unsigned rt = 0; rt < target->state.nr_cbufs; rt++)
      words += MAX2(DIV_ROUND_UP(target->state.cbufs[rt].bytes, 4), 1);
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
   util_dynarray_foreach(&frame->stream.commands, struct ir_cmd, cmd) {
      if ((cmd->type == IR_CMD_DRAW) && index >= cmd->d.read_start && index < cmd->d.read_end)
         return true;
   }
   return false;
}

static bool
ir_batch_disjoint(struct ir_frame *a, struct ir_frame *b)
{
   unsigned i = 0;
   util_dynarray_foreach(&a->stream.resources, struct ir_resource_use, x) {
      unsigned j = 0;
      bool read = ir_batch_reference_reads(a, i++);
      util_dynarray_foreach(&b->stream.resources, struct ir_resource_use, y) {
         bool other_read = ir_batch_reference_reads(b, j++);
         if (!(read && other_read) && ir_resource_use_alias(x, y))
            return false;
      }
   }
   return true;
}

void
ir_exec_submit_batch(struct ir_exec_context *ctx, struct ir_fence **fence)
{
   enum { MAX_PLANES = 8 };
   struct ir_exec_context *contexts[MAX_PLANES] = {ctx};
   struct ir_frame *frames[MAX_PLANES] = {ctx->frames[ctx->current_frame]};
   struct ir_frame_plane planes[MAX_PLANES];
   struct ir_bins shape;
   struct ir_exec_device *screen = ctx->screen;
   struct ir_hip *hip = screen->hip;
   if (ir_hip_device_reset(hip)) {
      ir_submission_fail(screen, "device already lost before batch submission");
      if (fence)
         ir_fence_reference(fence, NULL);
      return;
   }
   unsigned count = 1;
   uint64_t tiles = 0;
   if (!ir_batch_eligible(ctx, &shape)) {
      ir_exec_submit(ctx, fence);
      return;
   }
   tiles = (uint64_t)shape.tiles_x * shape.tiles_y;
   struct util_dynarray variants = UTIL_DYNARRAY_INIT;
   ir_frame_module(ctx, frames[0], &variants);
   util_dynarray_fini(&variants);
   if (ir_hip_device_reset(hip)) {
      ir_submission_fail(screen, "batch initial frame module preparation");
      if (fence) ir_fence_reference(fence, NULL);
      return;
   }
   for (struct ir_exec_context *other = *ir_exec_contexts(screen->hip); other && count < MAX_PLANES;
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
      struct ir_frame *frame = other->frames[other->current_frame];
      bool independent = true;
      for (unsigned i = 0; i < count; i++)
         independent &= ir_batch_disjoint(frames[i], frame);
      /* Do not opportunistically advance a candidate past any other recorder's
       * pending resource users. Dependency/interop paths still use ir_submit.
       */
      for (struct ir_exec_context *pending = *ir_exec_contexts(screen->hip); pending; pending = pending->next) {
         if (pending == other || pending == ctx)
            continue;
         struct ir_frame *recorded = pending->frames[pending->current_frame];
         if (!recorded->fence && (recorded->stream.commands.size || recorded->stream.clears.size))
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
      ir_exec_submit(ctx, fence);
      return;
   }
   struct util_dynarray aggregate_variants = UTIL_DYNARRAY_INIT;
   struct ir_compile_plan plan = {.variants = &aggregate_variants};
   struct ir_fence *f = NULL;
#define IR_BATCH_FAIL(message) do { \
   if (ir_hip_device_reset(hip)) { \
      ir_submission_fail(screen, message); goto device_lost; \
   } \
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
      bool dynamic_samples = false, advanced_blend = false, depth_bounds = false, device_indirect = false, statistics = false;
      for (unsigned i = 0; i < count; i++) {
         dynamic_samples |= ir_frame_dynamic_samples(frames[i]);
         advanced_blend |= ir_frame_advanced_blend(frames[i]);
         depth_bounds |= ir_frame_depth_bounds(frames[i]);
         device_indirect |= ir_frame_device_indirect(frames[i]);
         statistics |= ir_frame_statistics(frames[i]);
      }
      ir_variants_key(&aggregate_variants, plan.key, dynamic_samples, advanced_blend, depth_bounds, device_indirect, statistics);
      plan.module = ir_module_get(screen, &aggregate_variants, plan.key, false, dynamic_samples, advanced_blend, depth_bounds, device_indirect, statistics, true);
      if (ir_hip_device_reset(hip)) {
         ir_submission_fail(screen, "batch module preparation");
         goto device_lost;
      }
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
      ir_exec_submit(ctx, fence);
      return;
   }
   for (unsigned i = 0; i < count; i++) {
      ir_submit_execute(contexts[i], NULL, &planes[i], plan.module ? &plan : NULL);
      if (ir_hip_device_reset(hip)) {
         ir_submission_fail(screen, "batch frame submission");
         goto device_lost;
      }
   }
   ir_hip_module_destroy_complete(plan.module);
   plan.module = NULL;
   util_dynarray_fini(&aggregate_variants);
   /* Reserved beyond upload.size: never mutate bytes in an in-flight upload. */
   size_t offset = ir_frame_upload_size(frames[0]);
   /* The descriptor is owned by the first frame slot, retained through the
    * shared completion event. Each other slot owns its arena/module/resources.
    */
   memcpy((uint8_t *)frames[0]->host + offset, planes, count * sizeof(planes[0]));
   void *device_planes = (uint8_t *)frames[0]->device + offset;
   if (!ir_hip_copy_h2d_async(hip, device_planes,
                            (uint8_t *)frames[0]->host + offset, count * sizeof(planes[0])))
      IR_BATCH_FAIL("batch descriptor upload");
   void *args[] = {&device_planes};
   unsigned setup_groups = 0;
   bool line_stipple = false;
   for (unsigned i = 0; i < count; i++) {
      setup_groups = MAX2(setup_groups, planes[i].setup_groups);
      util_dynarray_foreach(&frames[i]->stream.commands, struct ir_cmd, cmd)
         line_stipple |= (cmd->type == IR_CMD_DRAW) && cmd->d.state.line_stipple_factor &&
                         (cmd->d.state.primitive_kind == IR_PRIMITIVE_LINE ||
                          cmd->d.state.fill_front == IR_POLYGON_MODE_LINE || cmd->d.state.fill_back == IR_POLYGON_MODE_LINE);
   }
   if (!ir_hip_launch(frames[0]->module, "ir_setup_kernel",
                          setup_groups, 1, count, IR_EXEC_BLOCK_THREADS, 1, 1, 0, args))
      IR_BATCH_FAIL("batch setup submission");
   if (!ir_cull_verify_finish())
      IR_BATCH_FAIL("draw cull verification");
   if (line_stipple && !ir_hip_launch(frames[0]->module, "ir_line_stipple_prefix",
                          setup_groups, 1, count, IR_EXEC_BLOCK_THREADS, 1, 1, 0, args))
      IR_BATCH_FAIL("batch line stipple prefix");
   if (!ir_bins_build(frames[0], device_planes, planes, count, false))
      IR_BATCH_FAIL("batch bin submission");
   if (!ir_hip_launch(frames[0]->module, "ir_raster_kernel",
                          shape.tiles_x, shape.tiles_y, count,
                          16 * shape.tile_height, 1, 1,
                          ir_raster_tile_bytes(shape.tile_words, shape.tile_height), args))
      IR_BATCH_FAIL("batch raster submission");
   for (unsigned i = 0; i < count; i++) {
      if (!ir_hip_copy_d2h_async(hip, frames[i]->host, frames[i]->device, sizeof(uint32_t)))
         IR_BATCH_FAIL("batch frame status submission");
   }
   f = CALLOC_STRUCT(ir_fence);
   if (!f)
      IR_BATCH_FAIL("batch fence allocation");
   f->refs = 1;
   f->event = ir_hip_event_record(hip);
   if (!f->event)
      IR_BATCH_FAIL("batch completion event");
   if (ir_hip_device_reset(hip)) {
      ir_submission_fail(screen, "batch completion reset");
      goto device_lost;
   }
   for (unsigned i = 0; i < count; i++) {
      ir_fence_reference(&frames[i]->fence, f);
      contexts[i]->current_frame = (contexts[i]->current_frame + 1) % contexts[i]->frame_count;
   }
   if (fence)
      ir_fence_reference(fence, f);
   ir_fence_reference(&f, NULL);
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
      ir_fence_reference(fence, NULL);
#undef IR_BATCH_FAIL
}

void
ir_exec_device_init(struct ir_exec_device *screen, struct ir_hip *hip)
{
   screen->hip = hip;
   screen->enable_vb = !ir_debug(IR_DEBUG_NO_VB);
   screen->enable_vb_depthless = !ir_debug(IR_DEBUG_NO_VB_DEPTHLESS);
   screen->submit_mutex = ir_hip_submission_mutex(hip);
   mtx_init(&screen->compile_mutex, mtx_plain);
   mtx_init(&screen->cull_mutex, mtx_plain);
   mtx_init(&screen->ready_mutex, mtx_plain);
   atomic_init(&screen->shader_jobs, 0);
   atomic_init(&screen->submission_failure_reported, false);
   util_queue_init(&screen->shader_queue, "ir_emit", IR_COMPILE_JOBS, 1,
                   UTIL_QUEUE_INIT_USE_MINIMUM_PRIORITY, NULL);
   util_queue_init(&screen->compile_queue, "ir_compile", IR_COMPILE_JOBS, 1,
                   UTIL_QUEUE_INIT_USE_MINIMUM_PRIORITY, NULL);
   mtx_init(&screen->completion_mutex, mtx_plain);
   u_cnd_monotonic_init(&screen->completion);
   atomic_init(&screen->generic_done, false);
   atomic_init(&screen->generic_started, false);
   atomic_init(&screen->generic_used, false);
   atomic_init(&screen->generic_cancel, false);
   util_queue_init(&screen->generic_queue, "ir_generic", 1, 1,
                   UTIL_QUEUE_INIT_RESIZE_IF_FULL |
                   UTIL_QUEUE_INIT_USE_MINIMUM_PRIORITY, NULL);
   char *error = NULL;
   screen->blend_source = ir_nir_blend_source(&error);
   if (!screen->blend_source)
      ir_reject(error ? error : "advanced blend source allocation");
   free(error);
}
void
ir_exec_device_finish(struct ir_exec_device *screen)
{
   ir_compile_destroy(screen);
   free(screen->blend_source);
}
void
ir_exec_context_init(struct ir_exec_context *ctx, struct ir_exec_device *screen)
{
   ctx->screen = screen;
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->ring); i++)
      ctx->frames[i] = &ctx->ring[i];
   ctx->frame_count = ARRAY_SIZE(ctx->ring);
   ctx->submission.device = screen;
   ctx->submission.context = ctx;
   ctx->next = *ir_exec_contexts(screen->hip);
   *ir_exec_contexts(screen->hip) = ctx;
}
/* Inserts an empty slot at the recording position, keeping ring order. */
bool
ir_exec_context_grow(struct ir_exec_context *ctx)
{
   unsigned limit = ctx->frame_limit ? ctx->frame_limit : ARRAY_SIZE(ctx->frames);
   if (ctx->frame_count >= limit)
      return false;
   struct ir_frame *frame = calloc(1, sizeof(*frame));
   if (!frame)
      return false;
   memmove(&ctx->frames[ctx->current_frame + 1], &ctx->frames[ctx->current_frame],
           (ctx->frame_count++ - ctx->current_frame) * sizeof(ctx->frames[0]));
   ctx->frames[ctx->current_frame] = frame;
   return true;
}
void
ir_exec_context_finish(struct ir_exec_context *ctx)
{
   struct ir_exec_context **link = ir_exec_contexts(ctx->screen->hip);
   while (*link != ctx)
      link = &(*link)->next;
   *link = ctx->next;
   ir_hip_event_destroy(ctx->submission.event);
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->device_draw_arena); i++) {
      struct ir_indirect_allocation *a = &ctx->device_draw_arena[i];
      if (a->pointer) {
         ir_hip_free(ctx->screen->hip, a->pointer);
         ir_hip_raster_account(ctx->screen->hip, a->size, false);
      }
   }
   for (unsigned i = 0; i < ctx->frame_count; i++) {
      struct ir_frame *frame = ctx->frames[i];
      ir_frame_recycle(ctx->screen, frame);
      util_dynarray_fini(&frame->stream.commands);
      util_dynarray_fini(&frame->stream.copy_groups);
      util_dynarray_fini(&frame->stream.clears);
      util_dynarray_fini(&frame->stream.resources);
      util_dynarray_fini(&frame->stream.upload);
      util_dynarray_fini(&frame->stream.relocations);
      ir_hip_free(ctx->screen->hip, frame->device);
      ir_hip_free(ctx->screen->hip, frame->batch_upload_device);
      ir_hip_free_pinned(ctx->screen->hip, frame->batch_upload_host);
      if (!frame->scratch_shared)
         ir_hip_free(ctx->screen->hip, frame->scratch);
      util_dynarray_foreach(&frame->indirect_allocations, struct ir_indirect_allocation, allocation) {
         ir_hip_free(ctx->screen->hip, allocation->pointer);
         if (allocation->raster && allocation->pointer)
            ir_hip_raster_account(ctx->screen->hip, allocation->size, false);
      }
      util_dynarray_fini(&frame->indirect_allocations);
      util_dynarray_fini(&frame->indirect_retired);
      util_dynarray_fini(&frame->indirect_metadata);
      ir_hip_module_destroy_complete(frame->module);
      ir_hip_free_pinned(ctx->screen->hip, frame->host);
      util_dynarray_fini(&frame->epochs);
      util_dynarray_fini(&frame->variants);
      ralloc_free(frame->cull_cache_mem);
      if (frame < ctx->ring || frame >= ctx->ring + ARRAY_SIZE(ctx->ring))
         free(frame);
   }
   ir_hip_free(ctx->screen->hip, ctx->shared_scratch);
}

void
ir_exec_device_enable_bc(struct ir_exec_device *device)
{
   device->enable_bc = true;
}

struct ir_exec_device *ir_exec_device_create(struct ir_hip *hip)
{
   struct ir_exec_device *device = calloc(1, sizeof(*device));
   if (device)
      ir_exec_device_init(device, hip);
   return device;
}
void
ir_exec_device_destroy(struct ir_exec_device *device)
{
   if (device) {
      ir_exec_device_finish(device);
      free(device);
   }
}
struct ir_command_stream *ir_command_stream_create(void)
{
   return calloc(1, sizeof(struct ir_command_stream));
}
void
ir_command_stream_reset(struct ir_command_stream *stream)
{
   stream->resident_valid = false;
   util_dynarray_foreach(&stream->commands, struct ir_cmd, cmd) {
      if ((cmd->type == IR_CMD_DRAW))
         ir_program_release(cmd->d.program);
      else if ((cmd->type == IR_CMD_DISPATCH))
         ir_shader_release(cmd->cs.shader);
   }
   util_dynarray_clear(&stream->resources);
   util_dynarray_clear(&stream->commands);
   util_dynarray_clear(&stream->copy_groups);
   util_dynarray_clear(&stream->clears);
   util_dynarray_clear(&stream->upload);
   memset(stream->last_resources, 0, sizeof(stream->last_resources));
   memset(stream->last_generic, 0, sizeof(stream->last_generic));
   util_dynarray_clear(&stream->relocations);
   stream->sealed = false;
   stream->statistics = false;
   free(stream->writes);
   stream->writes = NULL;
   stream->write_count = 0;
   stream->writes_known = false;
}
void
ir_command_stream_destroy(struct ir_command_stream *stream)
{
   if (!stream) return;
   ir_command_stream_reset(stream);
   if (stream->resident_hip) {
      ir_hip_free(stream->resident_hip, stream->resident_device);
      ir_hip_free_pinned_complete(stream->resident_hip, stream->resident_host);
      ir_hip_release(stream->resident_hip);
   }
   util_dynarray_fini(&stream->commands);
   util_dynarray_fini(&stream->copy_groups);
   util_dynarray_fini(&stream->clears);
   util_dynarray_fini(&stream->resources);
   util_dynarray_fini(&stream->upload);
   util_dynarray_fini(&stream->relocations);
   free(stream);
}
void
ir_command_stream_set_writes(struct ir_command_stream *stream,
                             const uint64_t *ranges, unsigned count)
{
   free(stream->writes);
   stream->writes = count ? malloc((size_t)count * 2 * sizeof(uint64_t)) : NULL;
   stream->writes_known = !count || stream->writes;
   stream->write_count = stream->writes ? count : 0;
   if (stream->writes)
      memcpy(stream->writes, ranges, (size_t)count * 2 * sizeof(uint64_t));
}
bool
ir_command_stream_begin(struct ir_command_stream *stream)
{
   if (stream->sealed || stream->commands.size || stream->clears.size)
      return false;
   if (!stream->upload.size)
      ir_command_stream_alloc(stream, NULL, 16);
   return true;
}
void *ir_command_stream_map(struct ir_command_stream *stream, ir_offset offset)
{
   assert(!stream->sealed && offset < stream->upload.size);
   return (uint8_t *)stream->upload.data + offset;
}
struct ir_cmd *ir_command_stream_append(struct ir_command_stream *stream, enum ir_command_type type)
{
   assert(!stream->sealed);
   if (type != IR_CMD_DRAW && type != IR_CMD_DISPATCH && type != IR_CMD_BARRIER &&
       type != IR_CMD_COPY && type != IR_CMD_FILL && type != IR_CMD_WAIT_VALUE && type != IR_CMD_BLIT && type != IR_CMD_RESOLVE &&
       type != IR_CMD_TIMESTAMP && type != IR_CMD_QUERY && type != IR_CMD_CLEAR)
      return NULL;
   if (!stream->upload.size) ir_command_stream_begin(stream);
   ir_command_stream_finish_clears(stream);
   struct ir_cmd *cmd = util_dynarray_grow(&stream->commands, struct ir_cmd, 1);
   if (cmd) {
      cmd->type = type;
      if (type == IR_CMD_DRAW) {
         /* The producer fills raster state in place; do not zero it twice. */
         memset(&cmd->d, 0, offsetof(struct ir_cmd_draw, state));
         size_t end = offsetof(struct ir_cmd_draw, state) + sizeof(cmd->d.state);
         memset((char *)&cmd->d + end, 0, sizeof(cmd->d) - end);
      } else if (type == IR_CMD_DISPATCH) {
         memset(&cmd->cs, 0, sizeof(cmd->cs));
      } else if (type == IR_CMD_CLEAR) {
         memset(&cmd->clear, 0, sizeof(cmd->clear));
      } else if (type == IR_CMD_COPY) {
         memset(&cmd->copy, 0, sizeof(cmd->copy));
      } else if (type == IR_CMD_FILL) {
         memset(&cmd->fill, 0, sizeof(cmd->fill));
      } else if (type == IR_CMD_TIMESTAMP || type == IR_CMD_QUERY) {
         memset(&cmd->query, 0, sizeof(cmd->query));
      } else if (type == IR_CMD_RESOLVE) {
         memset(&cmd->resolve, 0, sizeof(cmd->resolve));
      } else if (type == IR_CMD_BLIT) {
         memset(&cmd->blit, 0, sizeof(cmd->blit));
      } else if (type == IR_CMD_WAIT_VALUE) {
         memset(&cmd->value, 0, sizeof(cmd->value));
      } else {
         memset(&cmd->barrier, 0, sizeof(cmd->barrier));
      }
   }
   return cmd;
}
/* Bounding interval for barriers/arena validation, including all row/layer
 * gaps and packed element strides. Reject overflow before forming an address.
 * Transfers are unconditional epoch boundaries, not range-filtered hazards.
 */
static bool
ir_copy_extent(const struct ir_copy *copy, bool source, uint64_t *extent)
{
   *extent = 0;
   if (!copy->size)
      return true;
   uint64_t bytes = copy->size;
   if (copy->element_bytes) {
      unsigned stride = source ? copy->src_stride : copy->dst_stride;
      if (!stride || copy->size - 1 > (UINT64_MAX - copy->element_bytes) / stride)
         return false;
      bytes = (copy->size - 1) * stride + copy->element_bytes;
   }
   if (copy->rows) {
      if (!copy->layers)
         return false;
      uint64_t row = source ? copy->src_row_stride : copy->dst_row_stride;
      uint64_t layer = source ? copy->src_layer_stride : copy->dst_layer_stride;
      if (copy->rows > 1 && row > (UINT64_MAX - bytes) / (copy->rows - 1))
         return false;
      bytes += (uint64_t)(copy->rows - 1) * row;
      if (copy->layers > 1 && layer > (UINT64_MAX - bytes) / (copy->layers - 1))
         return false;
      bytes += (uint64_t)(copy->layers - 1) * layer;
   }
   *extent = bytes;
   return true;
}

bool
ir_command_stream_record(struct ir_command_stream *stream, const struct ir_cmd *command)
{
   if (stream->sealed) return false;
   if (command->type == IR_CMD_DRAW && !command->d.program) return false;
   if (command->type == IR_CMD_DISPATCH && !command->cs.shader) return false;
   if (command->type == IR_CMD_COPY) {
      const struct ir_copy *copy = &command->copy;
      if (copy->element_bytes &&
          (copy->src_offset || copy->element_bytes > 16 ||
           copy->src_stride < copy->element_bytes || copy->dst_stride < copy->element_bytes ||
           !copy->byte_mask || (copy->byte_mask >> copy->element_bytes)))
         return false;
      uint64_t src_extent, dst_extent;
      if (!ir_copy_extent(copy, true, &src_extent) || !ir_copy_extent(copy, false, &dst_extent))
         return false;
      if (copy->size &&
          (!copy->dst || (!!copy->src == !!copy->src_offset) ||
           copy->dst > UINT64_MAX - dst_extent ||
           (copy->src && copy->src > UINT64_MAX - src_extent) ||
           (copy->src_offset && (copy->src_offset > stream->upload.size ||
                                src_extent > stream->upload.size - copy->src_offset))))
         return false;
   }
   if (command->type == IR_CMD_FILL &&
       ((command->fill.dst | command->fill.size) & 3 ||
        (command->fill.size && !command->fill.dst)))
      return false;
   if (command->type == IR_CMD_WAIT_VALUE &&
       (!command->value.address || (command->value.bits != 32 && command->value.bits != 64) ||
        command->value.address % (command->value.bits / 8) ||
        command->value.compare != IR_VALUE_EQUAL))
      return false;
   if (command->type == IR_CMD_EPOCH_BEGIN || command->type == IR_CMD_EPOCH_END) {
      /* Explicit rendering boundaries must not merge with neighboring epochs.
       * Clear loads use the existing tiled-clear recorder, including empty
       * renderings. Load/store traffic elision is a separate executor phase. */
      struct ir_cmd barrier = {.type = IR_CMD_BARRIER};
      if (!ir_command_stream_record(stream, &barrier))
         return false;
      if (command->type == IR_CMD_EPOCH_END)
         return true;
      const struct ir_rendering *r = &command->rendering;
      if (r->color_count > IR_MAX_RENDER_TARGETS)
         return false;
      for (unsigned i = 0; i < r->color_count + 2; i++) {
         ir_offset offset = i < r->color_count ?
                            r->color_attachments + i * sizeof(struct ir_attachment) :
                            i == r->color_count ? r->depth_attachment : r->stencil_attachment;
         if (!offset)
            continue;
         if (offset > stream->upload.size || sizeof(struct ir_attachment) > stream->upload.size - offset)
            return false;
         struct ir_attachment attachment;
         memcpy(&attachment, ir_command_stream_map(stream, offset), sizeof(attachment));
         if (!attachment.view.address || attachment.load_op != IR_LOAD_OP_CLEAR)
            continue;
         struct ir_cmd clear = {.type = IR_CMD_CLEAR};
         clear.clear.region.view = attachment.view;
         clear.clear.region.offset[0] = r->x;
         clear.clear.region.offset[1] = r->y;
         clear.clear.region.extent[0] = r->width;
         clear.clear.region.extent[1] = r->height;
         clear.clear.region.extent[2] = r->layers;
         memcpy(clear.clear.region.value, attachment.clear_value, sizeof(attachment.clear_value));
         if (attachment.clear_mask[0] || attachment.clear_mask[1] ||
             attachment.clear_mask[2] || attachment.clear_mask[3])
            memcpy(clear.clear.region.mask, attachment.clear_mask, sizeof(attachment.clear_mask));
         else
            memset(clear.clear.region.mask, 0xff, sizeof(clear.clear.region.mask));
         uint32_t views = r->view_mask;
         do {
            if (r->view_mask) {
               clear.clear.region.offset[2] = u_bit_scan(&views);
               clear.clear.region.extent[2] = 1;
            }
            if (!ir_command_stream_record(stream, &clear))
               return false;
         } while (views);
      }
      return true;
   }
   if (command->type == IR_CMD_CLEAR) {
      const struct ir_cmd_clear *c = &command->clear.region;
      if (c->attachment) {
         struct ir_cmd *clear = ir_command_stream_append(stream, IR_CMD_CLEAR);
         if (clear)
            *clear = *command;
         return clear != NULL;
      }
      if (!c->view.address || !c->view.element_bytes ||
          c->view.element_bytes > 16 || !c->view.samples)
         return false;
      struct ir_hip_clear_cmd clear = {
         .dst = (void *)(uintptr_t)c->view.address,
         .row_stride = c->view.row_stride, .layer_stride = c->view.layer_stride,
         .x = c->offset[0], .y = c->offset[1], .z = c->offset[2],
         .width = c->extent[0], .height = c->extent[1], .depth = c->extent[2],
         .element_bytes = c->view.element_bytes, .sample_count = c->view.samples,
      };
      memcpy(clear.value, c->value, sizeof(clear.value));
      memcpy(clear.mask, c->mask, sizeof(clear.mask));
      ir_command_stream_clear(stream, &clear);
      return true;
   }
   struct ir_cmd *cmd = ir_command_stream_append(stream, command->type);
   if (!cmd) return false;
   *cmd = *command;
   if (cmd->type == IR_CMD_DRAW) cmd->d.program->refs++;
   else if (cmd->type == IR_CMD_DISPATCH) atomic_fetch_add(&cmd->cs.shader->refs, 1);
   return true;
}
static ir_offset
ir_rebase_offset(ir_offset offset, ir_offset base)
{
   return offset ? offset + base : 0;
}

static void
ir_rebase_command(struct ir_cmd *cmd, ir_offset base)
{
   switch (cmd->type) {
   case IR_CMD_DRAW: {
      struct ir_cmd_draw *d = &cmd->d;
      /* Draw constant words are reserved; Vulkan uses them for statistics. */
      unsigned *offsets[] = {&d->vertex_state, &d->indices, &d->edge_masks,
                             &d->indirect, &d->stream_output, &d->viewports,
                             &d->sample_locations};
      for (unsigned i = 0; i < ARRAY_SIZE(offsets); i++)
         *offsets[i] = ir_rebase_offset(*offsets[i], base);
      for (unsigned i = 0; i < IR_NUM_STAGES; i++) {
         d->ubos[i] = ir_rebase_offset(d->ubos[i], base);
         d->resources[i] = ir_rebase_offset(d->resources[i], base);
         d->descriptor_tables[i].arena_offset =
            ir_rebase_offset(d->descriptor_tables[i].arena_offset, base);
      }
      d->program->refs++;
      break;
   }
   case IR_CMD_DISPATCH:
      cmd->cs.constants = ir_rebase_offset(cmd->cs.constants, base);
      cmd->cs.ubos = ir_rebase_offset(cmd->cs.ubos, base);
      cmd->cs.resources = ir_rebase_offset(cmd->cs.resources, base);
      cmd->cs.descriptor_table.arena_offset =
         ir_rebase_offset(cmd->cs.descriptor_table.arena_offset, base);
      atomic_fetch_add(&cmd->cs.shader->refs, 1);
      break;
   case IR_CMD_CLEAR:
      cmd->clear.offset = ir_rebase_offset(cmd->clear.offset, base);
      break;
   case IR_CMD_COPY:
      cmd->copy.src_offset = ir_rebase_offset(cmd->copy.src_offset, base);
      break;
   case IR_CMD_FILL:
   case IR_CMD_WAIT_VALUE:
   case IR_CMD_BARRIER:
   case IR_CMD_BLIT:
   case IR_CMD_RESOLVE:
   case IR_CMD_TIMESTAMP:
   case IR_CMD_QUERY:
      break;
   default:
      UNREACHABLE("unsupported sealed command");
   }
}

bool
ir_command_stream_execute(struct ir_command_stream *dst, const struct ir_command_stream *src)
{
   if (dst == src || dst->sealed || !src->sealed)
      return false;
   if (!src->upload.size && !src->commands.size)
      return true;
   /* Reserve all storage before changing logical content, including the pending
    * clear batch that must precede the appended recording.
    */
   uint64_t clears = util_dynarray_num_elements(&dst->clears, struct ir_hip_clear_cmd);
   uint64_t base = align64(dst->upload.size, 16);
   if (clears)
      base = align64(base + clears * 2 * sizeof(struct ir_hip_clear_record), 16);
   uint64_t commands = dst->commands.size + (clears ? sizeof(struct ir_cmd) : 0) +
                       (uint64_t)src->commands.size;
   uint64_t resources = (uint64_t)dst->resources.size + src->resources.size;
   uint64_t relocations = (uint64_t)dst->relocations.size + src->relocations.size;
   if (base + src->upload.size > UINT_MAX || commands > UINT_MAX ||
       resources > UINT_MAX || relocations > UINT_MAX)
      return false;
   if (!util_dynarray_ensure_cap(&dst->upload, base + src->upload.size) ||
       !util_dynarray_ensure_cap(&dst->commands, commands) ||
       (resources && !util_dynarray_ensure_cap(&dst->resources, resources)) ||
       (relocations && !util_dynarray_ensure_cap(&dst->relocations, relocations)))
      return false;
   ir_command_stream_finish_clears(dst);
   memset((uint8_t *)dst->upload.data + dst->upload.size, 0, base - dst->upload.size);
   memcpy((uint8_t *)dst->upload.data + base, src->upload.data, src->upload.size);
   dst->upload.size = base + src->upload.size;
   dst->statistics |= src->statistics;
   unsigned first = dst->commands.size;
   if (src->commands.size)
      memcpy((uint8_t *)dst->commands.data + first, src->commands.data, src->commands.size);
   dst->commands.size = commands;
   for (unsigned offset = first; offset < dst->commands.size; offset += sizeof(struct ir_cmd))
      ir_rebase_command((struct ir_cmd *)((uint8_t *)dst->commands.data + offset), base);
   if (src->resources.size)
      memcpy((uint8_t *)dst->resources.data + dst->resources.size,
             src->resources.data, src->resources.size);
   dst->resources.size = resources;
   util_dynarray_foreach(&src->relocations, struct ir_relocation, rel) {
      struct ir_relocation rebased = {rel->offset + base, rel->target + base};
      util_dynarray_append(&dst->relocations, rebased);
   }
   return true;
}

bool
ir_command_stream_execute_rendering(struct ir_command_stream *dst,
                                     const struct ir_command_stream *src,
                                     const struct ir_rendering *rendering)
{
   struct ir_attachment colors[IR_MAX_RENDER_TARGETS] = {0};
   if (rendering->color_count > IR_MAX_RENDER_TARGETS)
      return false;
   if (rendering->color_count)
      memcpy(colors, ir_command_stream_map(dst, rendering->color_attachments),
             rendering->color_count * sizeof(colors[0]));
   unsigned first = util_dynarray_num_elements(&dst->commands, struct ir_cmd);
   if (!ir_command_stream_execute(dst, src))
      return false;
   for (unsigned i = first; i < util_dynarray_num_elements(&dst->commands, struct ir_cmd); i++) {
      struct ir_cmd *cmd = util_dynarray_element(&dst->commands, struct ir_cmd, i);
      if (cmd->type == IR_CMD_CLEAR && cmd->clear.region.attachment) {
         struct ir_cmd_clear *clear = &cmd->clear.region;
         unsigned index = clear->attachment_index;
         ir_offset attachment = index < rendering->color_count ?
            rendering->color_attachments + index * sizeof(struct ir_attachment) :
            index == IR_MAX_RENDER_TARGETS ? rendering->depth_attachment :
            index == IR_MAX_RENDER_TARGETS + 1 ? rendering->stencil_attachment : 0;
         if (!attachment)
            return false;
         clear->view = ((const struct ir_attachment *)ir_command_stream_map(dst, attachment))->view;
         clear->attachment = false;
         struct ir_hip_clear_cmd packed = {
            .dst = (void *)(uintptr_t)clear->view.address,
            .row_stride = clear->view.row_stride, .layer_stride = clear->view.layer_stride,
            .x = clear->offset[0], .y = clear->offset[1], .z = clear->offset[2],
            .width = clear->extent[0], .height = clear->extent[1], .depth = clear->extent[2],
            .element_bytes = clear->view.element_bytes, .sample_count = clear->view.samples,
         };
         memcpy(packed.value, clear->value, sizeof(packed.value));
         memcpy(packed.mask, clear->mask, sizeof(packed.mask));
         struct ir_hip_clear_record records[2];
         if (!ir_hip_pack_clears(&packed, 1, records, &cmd->clear.batch))
            return false;
         cmd->clear.offset = ir_command_stream_alloc(dst, records, sizeof(records));
         if (!cmd->clear.offset)
            return false;
      }
      if (cmd->type != IR_CMD_DRAW || !cmd->d.inherit_rendering)
         continue;
      struct ir_cmd_draw *draw = &cmd->d;
      draw->inherit_rendering = false;
      draw->state.width = rendering->x + rendering->width;
      draw->state.height = rendering->y + rendering->height;
      draw->state.layers = MAX2(rendering->layers, 1);
      draw->state.layered = rendering->layers > 1;
      draw->state.nr_cbufs = draw->remap_color_attachments ? IR_MAX_RENDER_TARGETS : rendering->color_count;
      for (unsigned rt = 0; rt < draw->state.nr_cbufs; rt++) {
         struct ir_color_state *color = &draw->state.cbufs[rt];
         unsigned physical = draw->remap_color_attachments ? draw->color_attachment_map[rt] : rt + 1;
         if (!physical || physical > rendering->color_count) {
            color->address = 0;
            continue;
         }
         const struct ir_image_view *view = &colors[physical - 1].view;
         color->address = view->address;
         color->stride = view->row_stride;
         color->layer_stride = view->layer_stride;
         color->layers = view->layers;
         color->format = view->format;
         color->bytes = view->element_bytes;
      }
      ir_offset ds = rendering->depth_attachment ? rendering->depth_attachment : rendering->stencil_attachment;
      if (ds) {
         const struct ir_image_view *view = &((const struct ir_attachment *)ir_command_stream_map(dst, ds))->view;
         draw->depth = view->address;
         draw->state.depth_stride = view->row_stride;
         draw->state.depth_layer_stride = view->layer_stride;
         draw->state.depth_layers = view->layers;
         draw->state.depth_format = view->format == IR_TEXTURE_Z16 ? IR_RASTER_DEPTH_Z16 :
            view->format == IR_TEXTURE_Z24 ? IR_RASTER_DEPTH_Z24S8 :
            view->format == IR_TEXTURE_Z32F ? (view->element_bytes == 8 ? IR_RASTER_DEPTH_Z32FS8 : IR_RASTER_DEPTH_Z32F) : 0;
         draw->state.stencil_bytes = rendering->stencil_attachment ? view->element_bytes : 0;
      }
      if (!rendering->stencil_attachment)
         draw->state.stencil_enable = false;
      struct ir_viewport_state *viewports = ir_command_stream_map(dst, draw->viewports);
      unsigned count = draw->state.viewport_slot ? IR_MAX_VIEWPORTS : 1;
      for (unsigned v = 0; v < count; v++) {
         viewports[v].minx = MAX2(viewports[v].minx, rendering->x);
         viewports[v].miny = MAX2(viewports[v].miny, rendering->y);
         viewports[v].maxx = MIN2(viewports[v].maxx, draw->state.width);
         viewports[v].maxy = MIN2(viewports[v].maxy, draw->state.height);
      }
   }
   return true;
}

void
ir_command_stream_mark_statistics(struct ir_command_stream *stream)
{
   stream->statistics = true;
}

bool
ir_command_stream_has_statistics(const struct ir_command_stream *stream)
{
   return stream->statistics;
}

uint32_t
ir_command_stream_count(struct ir_command_stream *stream)
{
   ir_command_stream_finish_clears(stream);
   return util_dynarray_num_elements(&stream->commands, struct ir_cmd);
}

void
ir_command_stream_inherit_statistics(struct ir_command_stream *stream, uint32_t first,
                                      ir_address counter, uint32_t view_mask)
{
   for (unsigned i = first; i < ir_command_stream_count(stream); i++) {
      struct ir_cmd *cmd = util_dynarray_element(&stream->commands, struct ir_cmd, i);
      if (cmd->type == IR_CMD_DRAW && cmd->d.statistics == UINT64_MAX)
         cmd->d.statistics = counter ? counter +
            util_bitcount(view_mask & ((1u << cmd->d.state.view_index) - 1)) * 88ull : 0;
      if (cmd->type == IR_CMD_QUERY && cmd->query.op == IR_QUERY_ADD_DISPATCH &&
          cmd->query.counter == UINT64_MAX) {
         if (counter) cmd->query.counter = counter + 80;
         else cmd->query.counter = 0;
      }
   }
}

/* Normalize only packed byte copies. Padded rows and element masks keep their
 * existing kernels; overflow and arena-relative sources are not admitted. */
static bool
ir_copy_record(const struct ir_copy *c, struct ir_hip_copy_record *r)
{
   if (c->src_offset || c->element_bytes || !c->size)
      return false;
   uint64_t bytes = c->size;
   if (c->rows) {
      if (!c->layers || c->size > UINT64_MAX / c->rows ||
          c->src_row_stride != c->size || c->dst_row_stride != c->size ||
          c->src_layer_stride != c->size * c->rows ||
          c->dst_layer_stride != c->size * c->rows ||
          c->size * c->rows > UINT64_MAX / c->layers)
         return false;
      bytes *= (uint64_t)c->rows * c->layers;
   }
   if (!c->src || !c->dst || bytes > UINT64_MAX - c->src || bytes > UINT64_MAX - c->dst)
      return false;
   *r = (struct ir_hip_copy_record){c->dst, c->src, bytes};
   return true;
}

static bool
ir_copy_overlap(uint64_t a, uint64_t an, uint64_t b, uint64_t bn)
{
   return a < b + bn && b < a + an;
}

/* Copy-only command buffers have no shader/query/wait side effects. Barriers
 * in this path only order memory on our coherent single stream: independent
 * copies can cross them, but RAW, WAR and WAW overlap split the run. Preserve
 * the original commands for every non-native/unbatched executor. Tables are
 * immutable resident upload bytes, reused safely by overlapping submissions. */
static void
ir_stream_pack_copies(struct ir_command_stream *stream)
{
   util_dynarray_foreach(&stream->commands, struct ir_cmd, cmd)
      if (cmd->type != IR_CMD_COPY && cmd->type != IR_CMD_BARRIER)
         return;
   unsigned total = util_dynarray_num_elements(&stream->commands, struct ir_cmd);
   for (unsigned first = 0; first < total;) {
      struct ir_hip_copy_record records[512];
      unsigned n = 0, end = first;
      uint64_t bytes = 0;
      for (; end < total; end++) {
         const struct ir_cmd *cmd = util_dynarray_element(&stream->commands, struct ir_cmd, end);
         if (cmd->type == IR_CMD_BARRIER)
            continue;
         struct ir_hip_copy_record r;
         if (n == ARRAY_SIZE(records) || !ir_copy_record(&cmd->copy, &r) ||
             ir_copy_overlap(r.dst, r.bytes, r.src, r.bytes))
            break;
         bool independent = true;
         for (unsigned i = 0; i < n && independent; i++)
            independent = !ir_copy_overlap(r.dst, r.bytes, records[i].src, records[i].bytes) &&
                          !ir_copy_overlap(r.src, r.bytes, records[i].dst, records[i].bytes) &&
                          !ir_copy_overlap(r.dst, r.bytes, records[i].dst, records[i].bytes);
         if (!independent)
            break;
         records[n++] = r;
         bytes = MAX2(bytes, r.bytes);
      }
      if (n > 1) {
         unsigned offset = ir_command_stream_alloc(stream, records, n * sizeof(*records));
         util_dynarray_append(&stream->copy_groups,
                              ((struct ir_native_copy_group){first, end, offset, n, bytes}));
      }
      first = end > first ? end : first + 1;
   }
}

bool
ir_command_stream_seal(struct ir_command_stream *stream)
{
   if (stream->sealed) return false;
   ir_command_stream_finish_clears(stream);
   ir_stream_pack_copies(stream);
   stream->sealed = true;
   return true;
}
void
ir_command_stream_reference(struct ir_command_stream *stream, const struct ir_resource_use *use)
{
   assert(!stream->sealed);
   if (!stream->upload.size) ir_command_stream_begin(stream);
   util_dynarray_append(&stream->resources, *use);
}
uint32_t
ir_command_stream_resource_count(const struct ir_command_stream *stream)
{
   return util_dynarray_num_elements(&stream->resources, struct ir_resource_use);
}
void
ir_command_stream_clear(struct ir_command_stream *stream, const struct ir_hip_clear_cmd *clear)
{
   assert(!stream->sealed);
   if (!stream->upload.size) ir_command_stream_begin(stream);
   util_dynarray_append(&stream->clears, *clear);
}
ir_offset ir_command_stream_resources(struct ir_command_stream *stream, unsigned stage,
                                     struct ir_shader_resources *resources,
                                     const struct ir_generic_shader *generic)
{
   if (!generic)
      return ir_stream_alloc_shared(stream, &stream->last_resources[stage], resources, sizeof(*resources));
   unsigned code = 0;
   if (stream->last_generic[stage] != generic) {
      stream->last_generic[stage] = generic;
      stream->last_generic_code[stage] = ir_command_stream_alloc(stream, generic,
         sizeof(*generic) + generic->instructions * sizeof(generic->code[0]));
   }
   code = stream->last_generic_code[stage];
   resources->generic_shader = code;
   unsigned last = stream->last_resources[stage];
   unsigned offset = ir_stream_alloc_shared(stream, &stream->last_resources[stage], resources, sizeof(*resources));
   if (offset != last)
      ir_command_stream_relocate(stream, offset + offsetof(struct ir_shader_resources, generic_shader), code);
   return offset;
}
bool
ir_command_stream_pending(const struct ir_command_stream *stream)
{
   return stream->commands.size || stream->clears.size;
}
struct ir_exec_context *ir_exec_context_create(struct ir_exec_device *screen, bool robust)
{
   struct ir_exec_context *ctx = calloc(1, sizeof(*ctx));
   if (!ctx) return NULL;
   ctx->robust = robust;
   ir_exec_context_init(ctx, screen);
   return ctx;
}
void
ir_exec_context_destroy(struct ir_exec_context *ctx)
{
   ir_exec_context_finish(ctx);
   free(ctx);
}
struct ir_command_stream *ir_exec_context_recording(struct ir_exec_context *ctx, unsigned *slot)
{
   *slot = ctx->current_frame;
   struct ir_frame *frame = ctx->frames[*slot];
   if (!frame->fence && !frame->stream.upload.size) {
      ir_command_stream_begin(&frame->stream);
      frame->scratch_bytes = 256;
   }
   return &frame->stream;
}
unsigned
ir_exec_context_recording_slot(const struct ir_exec_context *ctx)
{
   return ctx->current_frame;
}
bool
ir_exec_context_inflight(struct ir_exec_context *ctx, unsigned slot)
{
   return ctx->frames[slot]->fence != NULL;
}
void
ir_exec_context_recycle(struct ir_exec_context *ctx, unsigned slot)
{
   ir_frame_recycle(ctx->screen, ctx->frames[slot]);
}
void
ir_exec_context_queries(struct ir_exec_context *ctx, unsigned occlusion, unsigned primitives)
{
   ctx->active_occlusion = occlusion;
   ctx->active_primitive_queries = primitives;
}
void
ir_exec_context_submit(struct ir_exec_context *ctx, bool batch, struct ir_hip_event **event)
{
   struct ir_frame *frame = ctx->frames[ctx->current_frame];
   if (!event && (frame->fence || !ir_command_stream_pending(&frame->stream)))
      return;
   struct ir_command_stream *stream = &frame->stream;
   struct ir_submission *submission = &ctx->submission;
   submission->batch = batch;
   if (!ir_submission_submit(submission, &stream, 1, true, NULL, 0, event) &&
       !ir_hip_device_reset(ctx->screen->hip))
      ir_reject("queue submission");
   if (event && *event) ir_hip_event_reference(*event);
}
void
ir_exec_device_check_completed(struct ir_exec_device *screen)
{
   ir_exec_check_completed(screen);
}
struct ir_shader *ir_shader_create(struct ir_exec_device *device, struct nir_shader *nir,
                                   const struct ir_shader_options *opts)
{
   struct ir_shader *shader = calloc(1, sizeof(*shader));
   if (!shader) { ralloc_free(nir); return NULL; }
   shader->nir = nir;
   shader->emit_screen = device;
   if (opts) {
      shader->null_descriptors = opts->null_descriptors;
      shader->rt_megakernel = opts->rt_megakernel;
      shader->rt_occupancy = opts->rt_occupancy;
      shader->rt_lean = opts->rt_lean;
   }
   atomic_init(&shader->refs, 1);
   atomic_init(&shader->emitted, false);
   util_queue_fence_init(&shader->emit_fence);
   unsigned pending = atomic_load(&device->shader_jobs);
   while (pending < IR_COMPILE_JOBS && util_queue_is_initialized(&device->shader_queue)) {
      if (atomic_compare_exchange_weak(&device->shader_jobs, &pending, pending + 1)) {
         shader->emit_queued = true;
         atomic_fetch_add(&shader->refs, 1);
         util_queue_add_job(&device->shader_queue, shader, &shader->emit_fence,
                            ir_shader_emit_execute, ir_shader_emit_cleanup, 0);
         break;
      }
   }
   return shader;
}
bool
ir_shader_compile(struct ir_shader *shader, char **error)
{
   if (shader->emit_queued) util_queue_fence_wait(&shader->emit_fence);
   else if (!atomic_load_explicit(&shader->emitted, memory_order_acquire))
      ir_shader_emit_execute(shader, NULL, -1);
   if (error) *error = shader->source ? NULL : (shader->emit_error ? strdup(shader->emit_error) : NULL);
   return shader->source != NULL;
}
void
ir_shader_prewarm(struct ir_exec_device *device, struct ir_shader *const shaders[3])
{
   ir_exec_prewarm(device, shaders);
}

bool
ir_shader_prepare_compute(struct ir_exec_device *device, struct ir_shader *shader)
{
   if (!shader || !atomic_load_explicit(&shader->emitted, memory_order_acquire) ||
       !shader->source || shader->nir->info.stage != MESA_SHADER_COMPUTE)
      return false;
   struct util_dynarray variants = UTIL_DYNARRAY_INIT;
   if (!util_dynarray_grow(&variants, struct ir_shader *, 1))
      return false;
   *(struct ir_shader **)variants.data = shader;
   unsigned char key[BLAKE3_OUT_LEN];
   ir_variants_key(&variants, key, false, false, false, false, false);
   struct ir_hip_module *module = ir_module_get(device, &variants, key, true, false, false, false, false, false, false);
   mtx_lock(&device->compile_mutex);
   if (module && !shader->compute_kernel && !shader->compute_indirect_kernel) {
      char entry[sizeof(shader->name) + 8];
      snprintf(entry, sizeof(entry), "direct_%s", shader->name);
      shader->compute_kernel = ir_hip_kernel_create(module, entry);
      snprintf(entry, sizeof(entry), "kernel_%s", shader->name);
      shader->compute_indirect_kernel = ir_hip_kernel_create(module, entry);
      if (!shader->compute_kernel || !shader->compute_indirect_kernel) {
         ir_hip_kernel_destroy(shader->compute_kernel);
         ir_hip_kernel_destroy(shader->compute_indirect_kernel);
         shader->compute_kernel = shader->compute_indirect_kernel = NULL;
      }
   }
   bool success = shader->compute_kernel && shader->compute_indirect_kernel;
   mtx_unlock(&device->compile_mutex);
   ir_hip_module_destroy_complete(module);
   util_dynarray_fini(&variants);
   return success;
}

struct ir_submission *ir_submission_create(struct ir_exec_device *device)
{
   struct ir_submission *submission = calloc(1, sizeof(*submission));
   if (!submission) return NULL;
   submission->context = ir_exec_context_create(device, false);
   if (!submission->context) { free(submission); return NULL; }
   submission->device = device;
   submission->context_owned = true;
   submission->context->submission.context_owned = true;
   return submission;
}
void
ir_submission_set_frame_limit(struct ir_submission *submission, unsigned limit)
{
   struct ir_exec_context *ctx = submission->context;
   assert(ctx->frame_count == ARRAY_SIZE(ctx->ring));
   ctx->frame_limit = CLAMP(limit, ARRAY_SIZE(ctx->ring), ARRAY_SIZE(ctx->frames));
}

void
ir_submission_destroy(struct ir_submission *submission)
{
   if (!submission) return;
   ir_submission_flush(submission);
   ir_submission_wait(submission, OS_TIMEOUT_INFINITE);
   ir_hip_event_destroy(submission->event);
   if (submission->context_owned) ir_exec_context_destroy(submission->context);
   free(submission);
}
void
ir_submission_reap(struct ir_submission *submission)
{
   struct ir_exec_context *ctx = submission->context;
   for (unsigned i = 0; i < ctx->frame_count; i++) {
      struct ir_frame *frame = ctx->frames[i];
      if (frame->fence && (ir_hip_device_reset(submission->device->hip) ||
                          ir_hip_event_ready(frame->fence->event)))
         ir_frame_recycle(submission->device, frame);
   }
}

bool
ir_submission_wait(struct ir_submission *submission, uint64_t timeout_ns)
{
   if (ir_hip_device_reset(submission->device->hip)) return false;
   return !submission->event || ir_hip_event_wait(submission->event, timeout_ns);
}
static bool
ir_stream_native(const struct ir_command_stream *stream)
{
   if (!stream->sealed)
      return false;
   util_dynarray_foreach(&stream->commands, struct ir_cmd, cmd) {
      if (cmd->type == IR_CMD_DISPATCH) {
         if (!cmd->cs.native || !cmd->cs.shader->compute_kernel)
            return false;
      } else if (cmd->type != IR_CMD_BARRIER && cmd->type != IR_CMD_COPY &&
                 cmd->type != IR_CMD_FILL && cmd->type != IR_CMD_WAIT_VALUE &&
                 cmd->type != IR_CMD_CLEAR && cmd->type != IR_CMD_BLIT && cmd->type != IR_CMD_RESOLVE &&
                 cmd->type != IR_CMD_TIMESTAMP && cmd->type != IR_CMD_QUERY) {
         return false;
      }
   }
   return true;
}

static bool
ir_stream_make_resident(struct ir_command_stream *stream, struct ir_hip *hip)
{
   if (stream->resident_hip && stream->resident_hip != hip)
      return false;
   if (stream->resident_valid)
      return true;
   if (stream->resident_capacity < stream->upload.size) {
      void *host = ir_hip_alloc_pinned(hip, stream->upload.size);
      void *device = ir_hip_alloc(hip, stream->upload.size);
      if (!host || !device) {
         ir_hip_free_pinned_complete(hip, host);
         ir_hip_free(hip, device);
         return false;
      }
      ir_hip_free(hip, stream->resident_device);
      ir_hip_free_pinned_complete(hip, stream->resident_host);
      stream->resident_host = host;
      stream->resident_device = device;
      stream->resident_capacity = stream->upload.size;
   }
   if (!stream->resident_hip) {
      stream->resident_hip = hip;
      ir_hip_reference(hip);
   }
   void *host = stream->resident_host, *device = stream->resident_device;
   memcpy(host, stream->upload.data, stream->upload.size);
   util_dynarray_foreach(&stream->relocations, struct ir_relocation, rel) {
      void *pointer = (uint8_t *)device + rel->target;
      memcpy((uint8_t *)host + rel->offset, &pointer, sizeof(pointer));
   }
   if (!ir_hip_copy_h2d_async(hip, device, host, stream->upload.size)) {
      ir_hip_synchronize(hip);
      return false;
   }
   stream->resident_valid = true;
   return true;
}

static bool
ir_submission_native(struct ir_submission *submission, struct ir_command_stream *const *streams,
                      uint32_t count, struct ir_hip_event **signal)
{
   struct ir_hip *hip = submission->device->hip;
   for (unsigned i = 0; i < count; i++) {
      struct ir_command_stream *stream = streams[i];
      if (!ir_stream_make_resident(stream, hip))
         return ir_submission_fail(submission->device, "native stream residency");
      unsigned total = util_dynarray_num_elements(&stream->commands, struct ir_cmd);
      unsigned group_index = 0;
      for (unsigned command = 0; command < total; command++) {
         if (group_index < util_dynarray_num_elements(&stream->copy_groups, struct ir_native_copy_group)) {
            const struct ir_native_copy_group *group = util_dynarray_element(
               &stream->copy_groups, struct ir_native_copy_group, group_index);
            if (command == group->first) {
               void *records = (uint8_t *)stream->resident_device + group->offset;
               if (!ir_hip_copy_batch(hip, records, group->count, group->bytes))
                  return ir_submission_fail(submission->device, "native copy batch");
               command = group->end - 1;
               group_index++;
               continue;
            }
         }
         struct ir_cmd *cmd = util_dynarray_element(&stream->commands, struct ir_cmd, command);
         switch (cmd->type) {
         case IR_CMD_DISPATCH: {
            struct ir_cmd_dispatch *cs = &cmd->cs;
            void *args[] = {&stream->resident_device, &cs->ubos, &cs->resources};
            struct ir_hip_kernel *kernel = cs->arguments.indirect_address ?
               cs->shader->compute_indirect_kernel : cs->shader->compute_kernel;
            if (!ir_hip_kernel_launch_on(hip, kernel, cs->grid, cs->block,
                                          cs->shader->resources.shared_size, args))
               return ir_submission_fail(submission->device, "native compute dispatch");
            break;
         }
         case IR_CMD_COPY: {
            ir_address src = cmd->copy.src_offset ?
               (uintptr_t)stream->resident_device + cmd->copy.src_offset : cmd->copy.src;
            struct ir_copy copy = cmd->copy;
            copy.src = src;
            bool success = copy.rows ? ir_hip_copy_rows(hip, &copy) :
               copy.element_bytes ? ir_hip_copy_elements(hip, &copy) :
               ir_hip_copy_buffer(hip, copy.dst, src, copy.size);
            if (!success)
               return ir_submission_fail(submission->device, "native buffer copy");
            break;
         }
         case IR_CMD_TIMESTAMP:
            if (!ir_hip_timestamp_write(hip, cmd->query.counter))
               return ir_submission_fail(submission->device, "native timestamp write");
            break;
         case IR_CMD_QUERY:
            if (!ir_submit_query(hip, &cmd->query))
               return ir_submission_fail(submission->device, "native query submission");
            break;
         case IR_CMD_RESOLVE:
            if (!ir_hip_resolve_image(hip, &cmd->resolve))
               return ir_submission_fail(submission->device, "native image resolve");
            break;
         case IR_CMD_BLIT:
            if (!ir_hip_blit_image(hip, &cmd->blit))
               return ir_submission_fail(submission->device, "native image blit");
            break;
         case IR_CMD_FILL:
            if (!ir_hip_fill_buffer(hip, cmd->fill.dst, cmd->fill.value, cmd->fill.size))
               return ir_submission_fail(submission->device, "native buffer fill");
            break;
         case IR_CMD_CLEAR: {
            void *records = (uint8_t *)stream->resident_device + cmd->clear.offset;
            if (!ir_hip_clear_batch(hip, records, &cmd->clear.batch))
               return ir_submission_fail(submission->device, "native clear submission");
            break;
         }
         case IR_CMD_WAIT_VALUE:
            if (!ir_hip_wait_value(hip, cmd->value.address, cmd->value.value, cmd->value.bits))
               return ir_submission_fail(submission->device, "native wait on value");
            break;
         case IR_CMD_BARRIER:
            break;
         default:
            UNREACHABLE("native stream command");
         }
      }
   }
   struct ir_hip_event *event = ir_hip_event_record(hip);
   if (!event)
      return ir_submission_fail(submission->device, "native completion event");
   ir_hip_event_destroy(submission->event);
   submission->event = event;
   if (signal)
      *signal = event;
   return true;
}

bool
ir_submission_out_of_memory(struct ir_submission *submission)
{
   return submission->context->out_of_memory;
}

/* Wait for the in-flight frame about to be reused with the owner lock
 * released, so reap/reset on other threads never queue behind the GPU. Only
 * the wait is unlocked; the event is referenced across it and the frame state
 * is re-read afterwards (another thread may have recycled the slot). */
static void
ir_submission_wait_slot(struct ir_frame *frame, const struct ir_submit_lock *lock)
{
   if (!lock || !frame->fence || !frame->fence->event)
      return;
   struct ir_hip_event *event = frame->fence->event;
   ir_hip_event_reference(event);
   lock->unlock(lock->data);
   ir_hip_event_wait(event, UINT64_MAX);
   lock->lock(lock->data);
   ir_hip_event_destroy(event);
}

bool
ir_submission_submit(struct ir_submission *submission,
                     struct ir_command_stream *const *streams, uint32_t count,
                     bool consume, struct ir_hip_event *const *waits,
                     uint32_t wait_count, struct ir_hip_event **signal)
{
   return ir_submission_submit_unlocking(submission, streams, count, consume, waits,
                                         wait_count, signal, NULL);
}

/* Moves or borrows a stream into the recording slot, recycling the slot's
 * previous frame. A slot still holding deferred work grows the ring or flushes. */
static struct ir_frame *
ir_submission_take_slot(struct ir_submission *submission, struct ir_command_stream *stream,
                        bool consume, bool grow, const struct ir_submit_lock *lock)
{
   struct ir_exec_context *ctx = submission->context;
   struct ir_frame *slot = ctx->frames[ctx->current_frame];
   /* Deferring submits grow past in-flight slots so preparation overlaps the GPU. */
   if ((slot->deferred || (grow && ctx->frame_count <= 2 * IR_MAX_BATCH && slot->fence &&
         !ir_hip_event_ready(slot->fence->event))) &&
       !ir_exec_context_grow(ctx) && slot->deferred && !ir_submission_flush(submission))
      return NULL;
   struct ir_frame *frame = ctx->frames[ctx->current_frame];
   if (!consume && stream == &frame->stream) { ir_submission_fail(submission->device, "reusing current frame stream without consuming"); return NULL; }
   if (stream != &frame->stream) {
      ir_submission_wait_slot(frame, lock);
      if (frame->fence || frame->recorded) ir_frame_recycle(ctx->screen, frame);
      if (ir_command_stream_pending(&frame->stream)) { ir_submission_fail(submission->device, "frame stream pending"); return NULL; }
      if (!consume && !stream->sealed) { ir_submission_fail(submission->device, "unsealed stream"); return NULL; }
      if (consume) {
         struct ir_command_stream empty = frame->stream;
         frame->stream = *stream;
         *stream = empty;
         frame->stream.sealed = false;
      } else {
         util_dynarray_fini(&frame->stream.commands);
         util_dynarray_fini(&frame->stream.resources);
         util_dynarray_fini(&frame->stream.relocations);
         frame->recorded = stream;
         frame->stream.statistics = stream->statistics;
         frame->stream.commands = stream->commands;
         frame->stream.resources = stream->resources;
         frame->stream.relocations = stream->relocations;
      }
      frame->scratch_bytes = 256;
   }
   return frame;
}

struct ir_hip_event *
ir_submission_event(struct ir_submission *submission)
{
   return submission->event;
}

bool
ir_submission_deferred(const struct ir_submission *submission)
{
   return submission->context->deferred_count != 0;
}

/* Emits every deferred frame, then completes them all with one event. */
bool
ir_submission_flush(struct ir_submission *submission)
{
   struct ir_exec_context *ctx = submission->context;
   struct ir_hip *hip = submission->device->hip;
   if (!ctx->deferred_count)
      return true;
   ctx->submit_failed = false;
   if (ctx->deferred_count > ctx->chain_first[ctx->deferred_chains])
      ctx->chain_first[++ctx->deferred_chains] = ctx->deferred_count;
   if (ir_debug(IR_DEBUG_HAZARDS))
      mesa_logi("batch: flush %u submits, %u frames", ctx->deferred_chains, ctx->deferred_count);
   bool ok = !ir_hip_device_reset(hip) && ir_submit_emit_deferred(ctx);
   for (unsigned first = 0; ok && first < ctx->deferred_count; first += IR_HIP_TINY_BATCH) {
      unsigned count = MIN2(ctx->deferred_count - first, IR_HIP_TINY_BATCH);
      struct ir_hip_status_batch batch = {0};
      for (unsigned i = 0; i < count; i++) {
         batch.address[i] = (uintptr_t)ctx->deferred[first + i]->device;
         if (i)
            memset(ctx->deferred[first + i]->host, 0, sizeof(uint32_t));
      }
      /* All frames share the completion event. OR preserves any error, which
       * the first frame checks before its storage is recycled. */
      ok = (count == 1 || ir_hip_status_batch(hip, &batch, count)) &&
           ir_hip_copy_d2h_async(hip, ctx->deferred[first]->host,
                                 ctx->deferred[first]->device, sizeof(uint32_t));
   }
   struct ir_fence *f = ok ? CALLOC_STRUCT(ir_fence) : NULL;
   if (f) {
      f->refs = 1;
      f->event = ir_hip_event_record(hip);
   }
   for (unsigned i = 0; i < ctx->deferred_count; i++) {
      struct ir_frame *frame = ctx->deferred[i];
      frame->deferred = false;
      if (f && f->event)
         ir_fence_reference(&frame->fence, f);
      util_dynarray_clear(&frame->variants);
      util_dynarray_clear(&frame->epochs);
   }
   ctx->deferred_count = ctx->deferred_chains = 0;
   if (!f || !f->event) {
      if (f)
         FREE(f);
      if (ctx->submit_failed && !ir_hip_device_reset(hip))
         ir_hip_synchronize(hip);
      return ir_submission_fail(submission->device, "deferred frame execution");
   }
   ir_hip_event_destroy(submission->event);
   submission->event = f->event;
   ir_hip_event_reference(submission->event);
   ir_fence_reference(&f, NULL);
   return true;
}

/* Prepares one submit's streams as a chain of deferred frames. A frame that
 * cannot be emitted out of line flushes everything deferred, itself included. */
bool
ir_submission_defer(struct ir_submission *submission, struct ir_command_stream *const *streams,
                    uint32_t count, const struct ir_submit_lock *lock)
{
   struct ir_exec_context *ctx = submission->context;
   struct ir_hip *hip = submission->device->hip;
   ctx->out_of_memory = false;
   if (ir_hip_device_reset(hip)) return ir_submission_fail(submission->device, "device already lost");
   bool batchable = true;
   for (unsigned i = 0; i < count; i++) {
      struct ir_frame *frame = ir_submission_take_slot(submission, streams[i], false, true, lock);
      if (!frame)
         return false;
      ir_command_stream_finish_clears(&frame->stream);
      if (!frame->stream.commands.size)
         continue;
      ctx->submit_failed = false;
      frame->batch_slots = IR_MAX_BATCH;
      bool prepared = ir_submit_prepare(ctx, frame, NULL, NULL);
      frame->batch_slots = 0;
      if (!prepared) {
         if (ctx->submit_failed && !ir_hip_device_reset(hip))
            ir_hip_synchronize(hip);
         util_dynarray_clear(&frame->variants);
         util_dynarray_clear(&frame->epochs);
         return ir_submission_fail(submission->device, "deferred frame preparation");
      }
      frame->deferred = true;
      ctx->deferred[ctx->deferred_count++] = frame;
      ctx->current_frame = (ctx->current_frame + 1) % ctx->frame_count;
      batchable &= ir_frame_batchable(frame);
   }
   if (ctx->deferred_count > ctx->chain_first[ctx->deferred_chains])
      ctx->chain_first[++ctx->deferred_chains] = ctx->deferred_count;
   return batchable || ir_submission_flush(submission);
}

bool
ir_submission_submit_unlocking(struct ir_submission *submission,
                               struct ir_command_stream *const *streams, uint32_t count,
                               bool consume, struct ir_hip_event *const *waits,
                               uint32_t wait_count, struct ir_hip_event **signal,
                               const struct ir_submit_lock *lock)
{
   struct ir_exec_context *ctx = submission->context;
   struct ir_hip *hip = submission->device->hip;
   ctx->out_of_memory = false;
   if (signal) *signal = NULL;
   if (ir_hip_device_reset(hip)) return ir_submission_fail(submission->device, "device already lost");
   if (!ir_submission_flush(submission)) return false;
   for (unsigned i = 0; i < wait_count; i++)
      if (!ir_hip_event_queue_wait(hip, waits[i])) return ir_submission_fail(submission->device, "wait on external event");
   bool native = !consume && count > 0;
   for (unsigned i = 0; native && i < count; i++)
      native &= ir_stream_native(streams[i]);
   if (native)
      return ir_submission_native(submission, streams, count, signal);
   struct ir_fence *fence = NULL;
   for (unsigned i = 0; i < count; i++) {
      if (!ir_submission_take_slot(submission, streams[i], consume, false, lock))
         return false;
      ctx->submit_failed = false;
      ctx->out_of_memory = false;
      if (submission->batch) ir_exec_submit_batch(ctx, &fence);
      else ir_exec_submit(ctx, &fence);
      if (ctx->submit_failed || ir_hip_device_reset(hip)) { ir_fence_reference(&fence, NULL); return ir_submission_fail(submission->device, "frame execution"); }
   }
   ir_hip_event_destroy(submission->event);
   submission->event = NULL;
   if (fence) {
      submission->event = fence->event;
      ir_hip_event_reference(submission->event);
      ir_fence_reference(&fence, NULL);
   } else if (count || wait_count || signal) {
      submission->event = ir_hip_event_record(hip);
   }
   if (signal) *signal = submission->event;
   return !(count || wait_count || signal) || submission->event != NULL ||
          ir_submission_fail(submission->device, "completion event recording");
}

struct util_queue *
ir_exec_device_background_queue(struct ir_exec_device *device)
{
   return &device->generic_queue;
}
