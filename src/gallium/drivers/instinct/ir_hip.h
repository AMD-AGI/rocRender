#ifndef IR_HIP_H
#define IR_HIP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct ir_hip;
struct ir_hip_event;
struct ir_hip_module;

struct ir_hip *
ir_hip_create(void);

void
ir_hip_destroy(struct ir_hip *hip);

void *
ir_hip_alloc(struct ir_hip *hip, size_t bytes);

void
ir_hip_free(struct ir_hip *hip, void *ptr);

bool
ir_hip_copy_h2d(struct ir_hip *hip, void *dst, const void *src, size_t bytes);

bool
ir_hip_copy_d2h(struct ir_hip *hip, void *dst, const void *src, size_t bytes);

bool
ir_hip_copy_d2d_async(struct ir_hip *hip, void *dst, const void *src,
                      size_t bytes);

void *
ir_hip_alloc_pinned(struct ir_hip *hip, size_t bytes);

void
ir_hip_free_pinned(struct ir_hip *hip, void *ptr);

bool
ir_hip_copy2d_h2d(struct ir_hip *hip, void *dst, size_t dst_pitch,
                  const void *src, size_t src_pitch, size_t width_bytes,
                  size_t height);

bool
ir_hip_copy2d_d2h(struct ir_hip *hip, void *dst, size_t dst_pitch,
                  const void *src, size_t src_pitch, size_t width_bytes,
                  size_t height);

/* The caller frees *error on compile failure. It may be NULL on OOM. */
struct ir_hip_module *
ir_hip_compile(struct ir_hip *hip, const char *source, char **error);

bool
ir_hip_launch(struct ir_hip_module *module, const char *name,
              unsigned grid_x, unsigned grid_y, unsigned grid_z,
              unsigned block_x, unsigned block_y, unsigned block_z,
              unsigned shared_bytes, void **args);

struct ir_hip_clear_cmd {
   void *dst;
   size_t row_stride, layer_stride;
   unsigned x, y, z, width, height, depth, element_bytes, sample_count;
   uint8_t value[16], mask[16];
};

struct ir_hip_clear_record {
   uint64_t dst, row_stride, layer_stride, first, pixels;
   uint32_t x, y, z, width, height, depth, element_bytes, resource, sample_count;
   uint8_t value[16], mask[16];
};

struct ir_hip_clear_batch {
   unsigned resources, commands;
   uint64_t pixels;
};

/* records has space for 2 * count records; storage belongs to the caller. */
bool
ir_hip_pack_clears(const struct ir_hip_clear_cmd *commands, unsigned count,
                   struct ir_hip_clear_record *records,
                   struct ir_hip_clear_batch *batch);

bool
ir_hip_clear_batch(struct ir_hip *hip, void *records,
                   const struct ir_hip_clear_batch *batch);

/* Pinned host and device allocations must remain alive until completion. */
bool
ir_hip_copy_h2d_async(struct ir_hip *hip, void *dst, const void *src, size_t bytes);

bool
ir_hip_copy_d2h_async(struct ir_hip *hip, void *dst, const void *src, size_t bytes);

/* All kernels referencing this module must have completed before this call. */
void
ir_hip_module_destroy_complete(struct ir_hip_module *module);

bool
ir_hip_synchronize(struct ir_hip *hip);

struct ir_hip_event *
ir_hip_event_record(struct ir_hip *hip);

bool
ir_hip_event_wait(struct ir_hip_event *event, uint64_t timeout_ns);

bool
ir_hip_event_ready(struct ir_hip_event *event);

void
ir_hip_event_destroy(struct ir_hip_event *event);

#endif
