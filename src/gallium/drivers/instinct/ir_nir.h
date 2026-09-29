#ifndef IR_NIR_H
#define IR_NIR_H

struct nir_shader;

/* Returns malloc-owned HIP source, or NULL and a malloc-owned diagnostic.
 * Does not modify the input shader. Generated ABI:
 *   __device__ bool NAME(const float4 *inputs, float4 *outputs,
 *                        const unsigned char *const *ubos,
 *                        unsigned vertex_id, unsigned instance_id);
 * 64 input/output vec4 slots use Mesa semantic locations (data.location),
 * including VERT_ATTRIB_*, VARYING_SLOT_* and FRAG_RESULT_* as appropriate.
 * UBO offsets are bytes. true = completed, false = discarded fragment.
 */
char *ir_nir_emit(const struct nir_shader *shader, const char *name,
                  char **error);

#endif
