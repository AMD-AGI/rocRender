/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

#ifndef IR_TEXTURE_H
#define IR_TEXTURE_H

#define IR_MAX_LOD_BIAS 16.0f
#define IR_MAX_SAMPLERS 16
#define IR_MAX_TEXTURE_LEVELS 16
#define IR_MAX_CONST_BUFFERS 16

/* buffers stays first to preserve the device function's pointer-table ABI. */
struct ir_ubo_table {
   const unsigned char *buffers[IR_MAX_CONST_BUFFERS];
   unsigned sizes[IR_MAX_CONST_BUFFERS];
};

enum ir_wrap_mode {
   IR_WRAP_REPEAT,
   IR_WRAP_CLAMP,
   IR_WRAP_EDGE,
   IR_WRAP_BORDER,
   IR_WRAP_MIRROR,
   IR_WRAP_MIRROR_EDGE,
};

enum ir_mip_filter {
   IR_MIP_NONE,
   IR_MIP_NEAREST,
   IR_MIP_LINEAR,
};

enum ir_texture_format {
   IR_TEXTURE_RGBA8,
   IR_TEXTURE_BGRA8,
   IR_TEXTURE_RGBX8,
   IR_TEXTURE_BGRX8,
   IR_TEXTURE_B5G6R5,
   IR_TEXTURE_B4G4R4A4,
   IR_TEXTURE_B5G5R5A1,
   IR_TEXTURE_Z16,
   IR_TEXTURE_Z24,
   IR_TEXTURE_Z32F,
};

/* Plain color, texture and image formats share width/count/type metadata
 * derived from util_format_description; no per-format device catalog. */
#define IR_TEXTURE_BUFFER 0x10000u
#define IR_TEXTURE_BUFFER_UINT 0x1000u
#define IR_TEXTURE_BUFFER_SINT 0x2000u
#define IR_TEXTURE_BUFFER_FLOAT 0x3000u
#define IR_TEXTURE_BUFFER_SNORM 0x4000u
#define IR_TEXTURE_BUFFER_TYPE 0x7000u
/* Plain BGR storage permutes R/B in the shared load/store codecs. */
#define IR_TEXTURE_BUFFER_BGR 0x8000u
/* Retain full floating filtering precision for frontend conversion planes.
 * Width occupies bits0..2; bit3 is ignored by the ordinary storage codecs. */
#define IR_TEXTURE_FILTER_FLOAT 0x8u

/* Packed formats use the same identifiers for sampling and color storage. */
#define IR_FORMAT_R11G11B10F 0x40000u
#define IR_FORMAT_RGB9E5 0x40001u
#define IR_FORMAT_RGB10A2 0x40002u
#define IR_FORMAT_RGB10A2UI 0x40003u
/* Storage permutations of the established 565/4444/1555 codecs. */
#define IR_FORMAT_BGR565 0x40004u
#define IR_FORMAT_RGBA4444 0x40005u
#define IR_FORMAT_BGRA4444 0x40006u
#define IR_FORMAT_RGBA5551 0x40007u
#define IR_FORMAT_BGRA5551 0x40008u
#define IR_FORMAT_ABGR1555 0x40009u
#define IR_FORMAT_ALPHA8 0x4000au
#define IR_FORMAT_BGR10A2 0x4000bu
#define IR_FORMAT_BGR10A2UI 0x4000cu
#define IR_FORMAT_ABGR4444 0x4000du
#define IR_FORMAT_PACKED_LAST IR_FORMAT_ABGR4444
/* Single-channel 64-bit integer storage images: raw texels, no codec. */
#define IR_FORMAT_R64UI 0x40010u
#define IR_FORMAT_R64I 0x40011u
/* BC blocks remain raw memory. Low bits select BC1RGB/RGBA,BC2/3,BC4/5
 * unsigned/signed,BC6 unsigned/signed,BC7; sRGB lives in the view descriptor. */
#define IR_FORMAT_BC 0x100000u
#define IR_FORMAT_BC_TYPE 15u
/* Alpha8 and the packed32 permutations are not in the packed16 range. */
#define IR_FORMAT_IS_PACKED16(f) \
   (((f) >= IR_FORMAT_BGR565 && (f) <= IR_FORMAT_ABGR1555) || (f) == IR_FORMAT_ABGR4444)

/* Stencil views retain the packed resource stride and select one byte. */
#define IR_TEXTURE_STENCIL 0x80000u
#define IR_TEXTURE_STENCIL_OFFSET 7u

#define IR_TEXTURE_IS_INTEGER(format) \
   (((format) & IR_TEXTURE_STENCIL) || (format) == IR_FORMAT_RGB10A2UI || \
    (format) == IR_FORMAT_BGR10A2UI || (format) == IR_FORMAT_R64UI || \
    (format) == IR_FORMAT_R64I || (((format) & IR_TEXTURE_BUFFER) && \
    (((format) & IR_TEXTURE_BUFFER_TYPE) == IR_TEXTURE_BUFFER_UINT || \
     ((format) & IR_TEXTURE_BUFFER_TYPE) == IR_TEXTURE_BUFFER_SINT)))

/* Fixed-size device-memory descriptor ABI, shared verbatim by host and HIP.
 * ir_texture is both a sampled-image descriptor and storage-image descriptor;
 * image views use one level and no sampler swizzle. ir_sampler is separate so
 * frontends can independently bind image/sampler arrays. ir_shader_buffer is a
 * bounded buffer descriptor (address + byte size). All unused fields are zero.
 * Address fields are device VAs; they never name frontend objects.
 */
struct ir_texture_level {
   unsigned long long address;
   unsigned width, height, stride, depth;
   unsigned long long layer_stride;
};

struct ir_texture {
   struct ir_texture_level levels[IR_MAX_TEXTURE_LEVELS];
   unsigned last_level, layers, dimension, sample_count;
   unsigned format, bytes, cube, srgb;
   unsigned swizzle[4];
};

struct ir_sampler {
   unsigned wrap_s, wrap_t, wrap_r, min_linear, mag_linear, mip_filter;
   unsigned unnormalized, compare, compare_func, seamless_cube;
   float lod_bias, min_lod, max_lod;
   float border[4];
   /* Zero/one retains isotropic sampling; optional runtime gradient path. */
   float max_anisotropy;
};

#define IR_MAX_IMAGES 16

#define IR_MAX_SHADER_BUFFERS 16

struct ir_shader_buffer {
   unsigned long long address;
   unsigned size, reserved;
};

/* GL descriptor tables are copied from bound state into the recording arena
 * and uploaded unchanged with the submission. Dynamic format/filter dispatch
 * remains exactly the baseline path. Shader descriptor-index loads address these
 * fixed arrays; future set-base/byte-offset lowering can point at the same ABI.
 */
/* Shared prefix allows native compute to upload only the system values it
 * needs. The complete GL descriptor table layout remains byte-identical.
 */
struct ir_compute_resources {
   struct ir_shader_buffer buffers[IR_MAX_SHADER_BUFFERS];
   unsigned grid_base[3];
   /* Zero means workgroup counts; otherwise indirect X is invocation count. */
   unsigned indirect_x_divisor;
   struct ir_shader_buffer indirect_grid;
};

struct ir_shader_resources {
   struct ir_shader_buffer buffers[IR_MAX_SHADER_BUFFERS];
   unsigned grid_base[3];
   /* Zero means workgroup counts; otherwise indirect X is invocation count. */
   unsigned indirect_x_divisor;
   struct ir_shader_buffer indirect_grid;
   struct ir_texture images[IR_MAX_IMAGES];
   struct ir_texture textures[IR_MAX_SAMPLERS];
   struct ir_sampler samplers[IR_MAX_SAMPLERS];
   unsigned needs_texture_gradients;
   /* Immutable arena shader bytecode for the startup generic executor. */
   unsigned long long generic_shader;
};

#ifdef __cplusplus
static_assert(sizeof(ir_compute_resources) == 288, "compute resource prefix ABI");
static_assert(sizeof(ir_shader_buffer) == 16, "buffer descriptor ABI");
static_assert(sizeof(void *) == 8 && sizeof(ir_ubo_table) == 192,
              "uniform table descriptor ABI");
static_assert(sizeof(ir_texture_level) == 32 && sizeof(ir_texture) == 560 &&
              sizeof(ir_sampler) == 72, "texture descriptor ABI");
#else
_Static_assert(sizeof(struct ir_compute_resources) == 288, "compute resource prefix ABI");
_Static_assert(sizeof(struct ir_shader_buffer) == 16, "buffer descriptor ABI");
_Static_assert(sizeof(void *) == 8 && sizeof(struct ir_ubo_table) == 192,
               "uniform table descriptor ABI");
_Static_assert(sizeof(struct ir_texture_level) == 32 &&
               sizeof(struct ir_texture) == 560 && sizeof(struct ir_sampler) == 72,
               "texture descriptor ABI");
#endif

#endif
