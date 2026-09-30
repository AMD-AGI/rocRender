#ifndef IR_TEXTURE_H
#define IR_TEXTURE_H

#define IR_MAX_SAMPLERS 16

enum ir_wrap_mode {
   IR_WRAP_REPEAT,
   IR_WRAP_CLAMP,
   IR_WRAP_EDGE,
   IR_WRAP_BORDER,
   IR_WRAP_MIRROR,
};

/* Shared verbatim by the host and runtime-compiled HIP source. */
struct ir_texture {
   unsigned long long address;
   unsigned width, height, stride;
   unsigned bgra, opaque;
   unsigned swizzle[4];
};

struct ir_sampler {
   unsigned wrap_s, wrap_t, linear;
   float border[4];
};

struct ir_shader_resources {
   struct ir_texture textures[IR_MAX_SAMPLERS];
   struct ir_sampler samplers[IR_MAX_SAMPLERS];
};

#ifdef __cplusplus
static_assert(sizeof(ir_texture) == 48 && sizeof(ir_sampler) == 28,
              "texture descriptor ABI");
#else
_Static_assert(sizeof(struct ir_texture) == 48 && sizeof(struct ir_sampler) == 28,
               "texture descriptor ABI");
#endif

#endif
