#ifndef IR_NIR_H
#define IR_NIR_H

#include <stdint.h>

struct nir_shader;

struct ir_nir_resources {
   uint32_t textures;
   uint32_t samplers;
   uint32_t implicit_samplers;
   uint32_t cube_samplers;
   uint32_t volume_samplers;
   uint32_t needs_quads;
   uint32_t has_control_flow;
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

#endif
