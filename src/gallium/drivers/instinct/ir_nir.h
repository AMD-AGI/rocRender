#ifndef IR_NIR_H
#define IR_NIR_H

#include <stdint.h>

struct nir_shader;
struct ir_generic_shader;

struct ir_nir_resources {
   uint64_t output_slots;
   uint32_t buffers;
   uint32_t writes_memory;
   uint32_t images;
   uint32_t shared_size;
   uint32_t textures;
   /* Buffer views may be NULL for legal incomplete buffer textures. */
   uint32_t buffer_textures;
   uint32_t samplers;
   /* Gather ignores image/mipmap filtering; other sampler ops need it. */
   uint32_t filtered_samplers;
   uint32_t implicit_samplers;
   uint32_t cube_samplers;
   uint32_t volume_samplers;
   uint32_t needs_quads;
   /* Only these implicit samplers need quad reconvergence if mipmapped. */
   uint32_t divergent_implicit_samplers;
   uint32_t per_sample;
};

/* Returns malloc-owned HIP source, or NULL and a malloc-owned diagnostic.
 * Does not modify the input shader. Generated ABI:
 *   __device__ bool NAME(const float4 *inputs, float4 *outputs,
 *                        const unsigned char *const *ubos,
 *                        const struct ir_shader_resources *resources,
 *                        struct ir_draw_id draw_id, bool helper);
 * 64 input/output vec4 slots use Mesa semantic locations (data.location),
 * including VERT_ATTRIB_*, VARYING_SLOT_* and FRAG_RESULT_* as appropriate.
 * UBO offsets are bytes. true = completed, false = discarded fragment.
 */
char *ir_nir_emit(const struct nir_shader *shader, const char *name,
                  struct ir_nir_resources *resources, char **error);

/* Optional generic bytecode is derived from the same lowered/validated NIR.
 * NULL bytecode means non-admission, not failure of specialized compilation. */
char *ir_nir_emit_with_generic(const struct nir_shader *shader, const char *name,
                  struct ir_nir_resources *resources,
                  struct ir_generic_shader **generic, char **error);
char *ir_nir_generic_source(char **error);

/* Mesa's shared advanced-blend equations emitted for the existing tile executor. */
char *ir_nir_blend_source(char **error);

#endif
