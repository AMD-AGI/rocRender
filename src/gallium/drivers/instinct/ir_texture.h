#ifndef IR_TEXTURE_H
#define IR_TEXTURE_H

#define IR_MAX_SAMPLERS 16
#define IR_MAX_TEXTURE_LEVELS 16

enum ir_wrap_mode {
   IR_WRAP_REPEAT,
   IR_WRAP_CLAMP,
   IR_WRAP_EDGE,
   IR_WRAP_BORDER,
   IR_WRAP_MIRROR,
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
   IR_TEXTURE_R8,
   IR_TEXTURE_B5G6R5,
   IR_TEXTURE_B4G4R4A4,
   IR_TEXTURE_B5G5R5A1,
   IR_TEXTURE_R16F,
   IR_TEXTURE_RG16F,
   IR_TEXTURE_RGBA16F,
   IR_TEXTURE_R32F,
   IR_TEXTURE_RG32F,
   IR_TEXTURE_RGBA32F,
   IR_TEXTURE_Z16,
   IR_TEXTURE_Z24,
   IR_TEXTURE_Z32F,
};

/* Shared verbatim by the host and runtime-compiled HIP source. */
struct ir_texture_level {
   unsigned long long address;
   unsigned width, height, stride, layer_stride, depth;
};

struct ir_texture {
   struct ir_texture_level levels[IR_MAX_TEXTURE_LEVELS];
   unsigned last_level, layers, dimension, sample_count;
   unsigned format, bytes;
   unsigned swizzle[4];
};

struct ir_sampler {
   unsigned wrap_s, wrap_t, wrap_r, min_linear, mag_linear, mip_filter;
   unsigned unnormalized, compare, compare_func;
   float lod_bias, min_lod, max_lod;
   float border[4];
};

struct ir_shader_resources {
   struct ir_texture textures[IR_MAX_SAMPLERS];
   struct ir_sampler samplers[IR_MAX_SAMPLERS];
   unsigned needs_texture_gradients;
};

#ifdef __cplusplus
static_assert(sizeof(ir_texture_level) == 32 && sizeof(ir_texture) == 552 &&
              sizeof(ir_sampler) == 64, "texture descriptor ABI");
#else
_Static_assert(sizeof(struct ir_texture_level) == 32 &&
               sizeof(struct ir_texture) == 552 && sizeof(struct ir_sampler) == 64,
               "texture descriptor ABI");
#endif

#endif
