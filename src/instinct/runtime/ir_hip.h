/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

#ifndef IR_HIP_H
#define IR_HIP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdatomic.h>
#include "util/simple_mtx.h"

struct ir_hip;
struct ir_target;
const struct ir_target *ir_hip_target(const struct ir_hip *hip);
struct ir_hip_event;
struct ir_hip_module;
struct ir_hip_kernel;

/** Device virtual address, never a frontend object or a CPU pointer. */
typedef uint64_t ir_address;
/** Byte offset within a recording arena. Zero denotes an absent block. */
typedef uint32_t ir_offset;

/** Linear subresource view; format is an IR format, strides are bytes. */
struct ir_image_view {
   ir_address address;
   uint64_t row_stride, layer_stride;
   uint32_t width, height, layers, samples, format, element_bytes;
   uint32_t base_level, level_count;
   /** Optional device ir_texture layout for multilevel operations; otherwise
    * this view describes one level. Packed D/S views share the storage base and
    * format; a separate stencil plane may have its own address/stride.
    * Component masks preserve the other aspect during packed D/S stores.
    */
   ir_address layout_address;
};

struct ir_copy {
   ir_address src, dst;
   uint64_t size;
   /* An arena source is uploaded with the recording (e.g. host updates).
    * Exactly one of src/src_offset is nonzero for a nonempty copy.
    */
   ir_offset src_offset;
   /* Optional packed-element copy. size is the element count; zero bytes
    * retains the contiguous byte copy. Unselected destination bytes survive.
    */
   uint8_t element_bytes, src_stride, dst_stride;
   uint16_t byte_mask;
   /* Optional strided region: size is bytes (or elements) per row. rows == 0
    * keeps the 1D copy and ignores all row/layer fields.
    */
   uint32_t rows, layers;
   uint64_t src_row_stride, dst_row_stride;
   uint64_t src_layer_stride, dst_layer_stride;
};

struct ir_image_copy {
   struct ir_image_view src, dst;
   uint32_t src_offset[3], dst_offset[3], extent[3];
};

enum ir_resolve_mode {
   IR_RESOLVE_AVERAGE,
   IR_RESOLVE_SAMPLE_ZERO,
   IR_RESOLVE_MIN,
   IR_RESOLVE_MAX,
};

struct ir_cmd_blit {
   struct ir_image_view src, dst;
   int32_t src_offset[2][3], dst_offset[2][3];
   uint32_t src_layer, dst_layer, layer_count;
   uint8_t src_swizzle[4], dst_swizzle[4];
   bool linear, src_srgb, dst_srgb, src_3d, dst_3d;
};

struct ir_cmd_resolve {
   struct ir_image_copy region;
   uint32_t aspects;
   enum ir_resolve_mode mode;
   bool srgb;
};

simple_mtx_t *
ir_hip_submission_mutex(struct ir_hip *hip);

enum ir_hip_recorder_kind {
   IR_HIP_RECORDER_EXEC,
   IR_HIP_RECORDER_FRONTEND,
};
/* Per-owner recorder lists; protected by the submission mutex, interpreted only by the caller. */
void **
ir_hip_recorder_list(struct ir_hip *hip, enum ir_hip_recorder_kind kind);

struct ir_hip *
ir_hip_create(void);

/* Discovery uses HIP-visible ordinals and does not create streams or compile
 * kernels. A missing runtime or no visible devices yields a zero count.
 * Calls are thread-safe and preserve the caller's current HIP context.
 */
struct ir_hip_device_info {
   int ordinal;
   char name[256];
   uint8_t uuid[16];
   uint64_t memory_size;
   uint32_t pci_device_id;
   uint32_t pci_domain, pci_bus, pci_device, pci_function;
   uint32_t block_size[3], grid_size[3];
   uint32_t max_threads, shared_size, subgroup_size, timestamp_khz;
   uint32_t simd_count;
   /* Optional occupancy/LDS queries; zero means unavailable. */
   uint32_t shared_size_per_cu, max_threads_per_cu, compute_units;
};
bool ir_hip_enumerate_devices(uint32_t *count);
bool ir_hip_get_device_info(int ordinal, struct ir_hip_device_info *info);
#define IR_HIP_MEMORY_RESERVE_FLOOR (UINT64_C(1) << 30)
uint64_t ir_hip_memory_reserve(int ordinal);
bool ir_hip_get_memory_info(int ordinal, uint64_t *free_bytes, uint64_t *total_bytes);
bool ir_hip_owner_memory_info(struct ir_hip *hip, uint64_t *free_bytes,
                              uint64_t *reserve_bytes);
unsigned ir_hip_compute_units(struct ir_hip *hip);
/* Cached device limits. */
void ir_hip_block_limits(struct ir_hip *hip, unsigned *threads, unsigned *shared_bytes);
struct ir_hip *ir_hip_module_owner(struct ir_hip_module *module);
void ir_hip_raster_account(struct ir_hip *hip, size_t bytes, bool allocate);

/* Explicit device owner with one ordered stream. Shares HIP's primary context
 * and on-disk compiler cache with other owners, but not GL's recorder registry
 * or stream. Queue submission is externally serialized using submission_mutex;
 * allocations and compilation may run concurrently. Plain create retains its
 * current-device, process-wide GL deduplication policy.
 */
/* Two scheduling bands: priorities below .5 use HIP least priority, otherwise
 * HIP greatest priority. Existing GL/default owners remain unchanged. */
struct ir_hip *ir_hip_create_device_priority(int ordinal, float priority);

/* Launch a prepared kernel on another ordered owner sharing its HIP primary
 * context. Kernel/module lifetime remains independent of the target queue. */
bool ir_hip_kernel_launch_on(struct ir_hip *hip, struct ir_hip_kernel *kernel,
                            const uint32_t grid[3], const uint32_t block[3],
                            uint32_t shared_bytes, void **args);

/* Sticky device-loss observation; ordinary API/compile errors do not set it. */
bool
ir_hip_device_reset(struct ir_hip *hip);

/* First HIP status that made device loss sticky, or zero if none. */
int ir_hip_device_reset_status(struct ir_hip *hip);

/* Nonblocking queue probe; NOT_READY is normal, device faults are sticky. */
bool
ir_hip_poll_reset(struct ir_hip *hip);

uint64_t
ir_hip_safe_timestamp(struct ir_hip *hip);

bool
ir_hip_event_device_reset(struct ir_hip_event *event);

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

void *
ir_hip_alloc_pinned(struct ir_hip *hip, size_t bytes);

/* CPU/GPU share coherent storage. Free the host pointer with free_pinned;
 * the device alias is borrowed for the lifetime of the host allocation.
 */
void *
ir_hip_alloc_coherent(struct ir_hip *hip, size_t bytes, void **device);

void
ir_hip_free_pinned(struct ir_hip *hip, void *ptr);

/* All transfers referencing ptr must have completed. */
void
ir_hip_free_pinned_complete(struct ir_hip *hip, void *ptr);

/* Caller retains source and destination until stream completion. */
bool
ir_hip_copy2d_h2d_async(struct ir_hip *hip, void *dst, size_t dst_pitch,
                  const void *src, size_t src_pitch, size_t width_bytes,
                  size_t height);

bool
ir_hip_copy2d_d2h_async(struct ir_hip *hip, void *dst, size_t dst_pitch,
                  const void *src, size_t src_pitch, size_t width_bytes,
                  size_t height);

bool
ir_hip_copy2d_d2d_async(struct ir_hip *hip, void *dst, size_t dst_pitch,
                  const void *src, size_t src_pitch, size_t width_bytes,
                  size_t height);

/* Compilation jobs retain the runtime binding independently of the screen. */
void ir_hip_reference(struct ir_hip *hip);
void ir_hip_release(struct ir_hip *hip);
void ir_hip_module_reference(struct ir_hip_module *module);

/* The caller frees *error on compile failure. It may be NULL on OOM. */
struct ir_hip_module *
ir_hip_compile(struct ir_hip *hip, const char *source, char **error);
struct ir_hip_module *
ir_hip_compile_priority(struct ir_hip *hip, const char *source, char **error, bool low_priority, const atomic_bool *cancel);

/* Prewarm only when the frontend records transfer commands. The caller holds
 * submission_mutex; unchanged GL never compiles this module.
 */
bool ir_hip_prepare_transfers(struct ir_hip *hip);
bool ir_hip_copy_buffer(struct ir_hip *hip, uint64_t dst, uint64_t src, uint64_t bytes);
struct ir_hip_copy_record { uint64_t dst, src, bytes; };
bool ir_hip_copy_batch(struct ir_hip *hip, void *records, unsigned count, uint64_t bytes);
bool ir_hip_copy_elements(struct ir_hip *hip, const struct ir_copy *copy);
bool ir_hip_copy_rows(struct ir_hip *hip, const struct ir_copy *copy);
bool ir_hip_fill_buffer(struct ir_hip *hip, uint64_t dst, uint32_t value, uint64_t bytes);
bool ir_hip_wait_value(struct ir_hip *hip, uint64_t address, uint64_t value, uint32_t bits);
bool ir_hip_resolve_image(struct ir_hip *hip, const struct ir_cmd_resolve *resolve);
bool ir_hip_blit_image(struct ir_hip *hip, const struct ir_cmd_blit *blit);
bool ir_hip_timestamp_write(struct ir_hip *hip, uint64_t address);
bool ir_hip_query_copy(struct ir_hip *hip, uint64_t src, uint64_t dst, uint32_t count,
                        uint32_t stride, uint32_t flags, uint32_t source_stride,
                       uint32_t value_offset, uint32_t second_offset, uint32_t availability_offset,
                       uint32_t value_count);
bool ir_hip_query_add_dispatch(struct ir_hip *hip, uint64_t counter, uint64_t indirect,
                               uint32_t invocations, const uint32_t grid[3]);

/* Resource admission only; non-admitted shaders retain HIP specialization. */
bool
ir_hip_kernel_admitted(struct ir_hip_module *module, const char *name,
                       unsigned block_threads, unsigned shared_bytes);

/* A resolved kernel retains its module; resolve at pipeline compilation, not
 * at every launch. Destruction requires all using submissions complete.
 */
struct ir_hip_kernel *ir_hip_kernel_create(struct ir_hip_module *module, const char *name);
void ir_hip_kernel_destroy(struct ir_hip_kernel *kernel);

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
   unsigned vector_blocks; /* Nonzero only for packed, whole-resource clears. */
};

#define IR_HIP_TINY_BATCH 16
struct ir_hip_clear_camera {
   uint64_t records, pixels;
   uint32_t resources, commands, vectorized;
};
struct ir_hip_clear_cameras { struct ir_hip_clear_camera camera[IR_HIP_TINY_BATCH]; };
bool ir_hip_clear_cameras(struct ir_hip *hip, const struct ir_hip_clear_cameras *batch,
                          unsigned count, unsigned blocks, unsigned resources);
struct ir_hip_status_batch { uint64_t address[IR_HIP_TINY_BATCH]; };
bool ir_hip_status_batch(struct ir_hip *hip, const struct ir_hip_status_batch *batch, unsigned count);

/* records has space for 2 * count records; storage belongs to the caller. */
bool
ir_hip_pack_clears(const struct ir_hip_clear_cmd *commands, unsigned count,
                   struct ir_hip_clear_record *records,
                   struct ir_hip_clear_batch *batch);

bool
ir_hip_clear_batch(struct ir_hip *hip, void *records,
                   const struct ir_hip_clear_batch *batch);

/* Nearest stencil blits share the clear module and only touch stencil bytes.
 * Pointers already select the first layer and stencil component. */
struct ir_hip_stencil_blit {
   uint64_t src, dst, src_row, dst_row, src_layer, dst_layer;
   int32_t src_x, src_y, src_width, src_height;
   int32_t dst_x, dst_y, dst_width, dst_height;
   int32_t x, y, width, height;
   uint32_t depth, src_bytes, dst_bytes, src_samples, dst_samples;
   uint32_t src_bound_width, src_bound_height;
};

/* Caller retains both resources until stream completion. */
bool
ir_hip_blit_stencil(struct ir_hip *hip, const struct ir_hip_stencil_blit *blit);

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
uint64_t
ir_hip_wavelog_address(struct ir_hip *hip);
unsigned
ir_hip_device_tenants(struct ir_hip *hip);

struct ir_hip_event *
ir_hip_event_record(struct ir_hip *hip);

/* Optional KFD/GPU steady clock in nanoseconds; now never waits for GPU. */
bool
ir_hip_timestamp_supported(struct ir_hip *hip);

uint64_t *
ir_hip_timestamp_alloc(struct ir_hip *hip);

/* Caller retains the mapped sample until its following event completes. */
bool
ir_hip_timestamp_record(struct ir_hip *hip, uint64_t *sample);

bool
ir_hip_timestamp_result(struct ir_hip *hip, uint64_t ticks,
                         uint64_t *nanoseconds);

struct ir_hip_event *
ir_hip_event_record_timed(struct ir_hip *hip);

bool
ir_hip_event_elapsed(struct ir_hip_event *start, struct ir_hip_event *end,
                      uint64_t *nanoseconds);

bool
ir_hip_event_wait(struct ir_hip_event *event, uint64_t timeout_ns);

bool
ir_hip_event_ready(struct ir_hip_event *event);

void ir_hip_event_reference(struct ir_hip_event *event);
bool ir_hip_event_queue_wait(struct ir_hip *hip, struct ir_hip_event *event);

void
ir_hip_event_destroy(struct ir_hip_event *event);

struct ir_hip_memory;

bool
ir_hip_memory_supported(struct ir_hip *hip);

struct ir_hip_memory *
ir_hip_memory_create(struct ir_hip *hip, size_t size);

struct ir_hip_memory *
ir_hip_memory_import(struct ir_hip *hip, int fd);

void
ir_hip_memory_destroy(struct ir_hip_memory *memory);

void *
ir_hip_memory_address(struct ir_hip_memory *memory, size_t *size);

int
ir_hip_memory_export(struct ir_hip_memory *memory);

void
ir_hip_device_uuid(struct ir_hip *hip, void *uuid);

bool
ir_hip_stream_valid(struct ir_hip *hip, void *stream, const void *runtime_id);

/* The stream must first pass ir_hip_stream_valid. */
bool
ir_hip_external_stream(struct ir_hip *hip, void *stream, bool acquire);

#endif
