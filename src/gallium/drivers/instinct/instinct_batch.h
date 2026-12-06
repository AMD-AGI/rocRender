/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

#ifndef INSTINCT_BATCH_H
#define INSTINCT_BATCH_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define INSTINCT_BATCH_VERSION 1
struct instinct_batch;
struct instinct_batch_mesh;
struct instinct_batch_texture;
struct instinct_batch_output;
struct instinct_batch_fence;

/* First native contract: indexed triangle lists, float attributes, opaque
 * depth-tested RGBA8, optional normalized RGBA8 2D nearest/clamp texture.
 * No GL/EGL context is created. All resources/shaders/draws use Gallium and the
 * ordinary instinct executor. Objects belong to one batch; calls are serialized
 * by the caller on its creating thread/device. Destroy children before batch.
 * Runtime/device must already be selected (initialize ROCm PyTorch first).
 */
struct instinct_batch_vertex {
   float position[3], normal[3], uv[2], color[4];
};
struct instinct_batch_material {
   float color[4];
   /* Lighting = ambient + diffuse * max(dot(normalize(N), direction), 0).
    * Direction is unit length in the supplied normal-transform coordinate space.
    * Unlit material: ambient=1, diffuse=0. Alpha is not lit. */
   float direction[3], ambient, diffuse;
   struct instinct_batch_texture *texture;
};
struct instinct_batch_instance {
   struct instinct_batch_mesh *mesh;
   struct instinct_batch_material material;
   /* Column-major object->world and inverse-transpose normal->lighting space.
    * Supply the normal transform explicitly; no CPU matrix inversion. */
   float model[16], normal[16];
};
struct instinct_batch_scene {
   const struct instinct_batch_instance *instances;
   uint32_t count;
};
struct instinct_batch_camera {
   /* Column-major world->clip, GL clip depth [-w,w]. Cameras are shared by
    * every scene; bake scene-specific camera transforms into instance.model. */
   float view_projection[16];
   float clear_color[4];
};
struct instinct_batch_layout {
   uint64_t allocation_offset, size;
   uint32_t planes, width, height, channels, row_stride, plane_stride;
};

/* NULL / -1 denotes failure. fd import borrows the fd (never consumes it).
 * The fd must be a validated HIP VMM allocation from the same runtime/device.
 * Each plane is a disjoint pipe texture. Layout is [scene,camera,y,x,RGBA],
 * flattened [N*M,H,W,4], uint8, 64-byte padded rows, bottom-up GL rows.
 * Offset is a multiple of 64; imported allocation bounds are checked. */
/* Set each size to sizeof(the corresponding public structure); mismatched
 * bindings/ABI revisions are rejected before reading any scene data. */
struct instinct_batch_config {
   uint32_t version, size, vertex_size, material_size, instance_size;
   uint32_t scene_size, camera_size, layout_size;
};
struct instinct_batch *instinct_batch_create(const struct instinct_batch_config *);
void instinct_batch_destroy(struct instinct_batch *batch);
struct instinct_batch_mesh *instinct_batch_mesh_create(struct instinct_batch *,
   const struct instinct_batch_vertex *, uint32_t vertices,
   const uint32_t *indices, uint32_t index_count);
void instinct_batch_mesh_destroy(struct instinct_batch_mesh *);
struct instinct_batch_texture *instinct_batch_texture_create(struct instinct_batch *,
   uint32_t width, uint32_t height, const uint8_t *rgba, uint32_t row_stride);
void instinct_batch_texture_destroy(struct instinct_batch_texture *);
struct instinct_batch_output *instinct_batch_output_import(struct instinct_batch *,
   int fd, uint64_t offset, uint32_t planes, uint32_t width, uint32_t height);
int instinct_batch_output_layout(struct instinct_batch_output *, struct instinct_batch_layout *);
void instinct_batch_output_destroy(struct instinct_batch_output *);
/* Validates the complete request before recording. Records at most eight
 * cameras at a time then explicitly invokes the existing same-screen batcher.
 * Large/mixed frames fall back to the same serial executor, not another renderer.
 * Submission is asynchronous; first use may wait for ordinary shader compilation.
 * Mesh/texture handles may be destroyed after return: frame slots retain pipe
 * resources. Keep output alive through external access. */
int instinct_batch_render(struct instinct_batch *, const struct instinct_batch_scene *,
   uint32_t scenes, const struct instinct_batch_camera *, uint32_t cameras,
   struct instinct_batch_output *, struct instinct_batch_fence **);
int instinct_batch_fence_wait(struct instinct_batch_fence *, uint64_t timeout_ns);
void instinct_batch_fence_destroy(struct instinct_batch_fence *);
/* operation is INSTINCT_INTEROP_ACQUIRE or RELEASE from instinct_interop.h.
 * Uses that same validated runtime identity / ordinary non-null HIP stream
 * event bridge. RELEASE orders submitted output -> consumer, ACQUIRE orders
 * preceding consumer work -> subsequent rendering; neither waits on CPU. */
int instinct_batch_output_stream(struct instinct_batch_output *, uint32_t operation,
   uint64_t stream, uint64_t runtime);

/* Additive RGB/depth/segmentation contract. The v1 config and structures above
 * are unchanged. One borrowed HIP VMM fd contains three disjoint regions;
 * offsets are 64-byte aligned. Every region has the same padded byte row pitch
 * (align(width*4,64)) and plane pitch. Color is RGBA8, depth is float32 GL
 * window depth [0,1] (not metric distance), segmentation is uint32 instance ID.
 * All three attachments are written by the same ordinary raster pass.
 * Background depth=1 and segmentation=0; callers may use any uint32 ID.
 */
#define INSTINCT_BATCH_PLANES_VERSION 1
enum instinct_batch_output_kind {
   INSTINCT_BATCH_COLOR,
   INSTINCT_BATCH_DEPTH,
   INSTINCT_BATCH_SEGMENTATION,
   INSTINCT_BATCH_OUTPUT_KINDS,
};
struct instinct_batch_output_desc {
   uint32_t version, size;
   int32_t fd;
   uint32_t planes, width, height;
   uint64_t offsets[INSTINCT_BATCH_OUTPUT_KINDS];
};
struct instinct_batch_render_desc {
   uint32_t version, size;
   const struct instinct_batch_scene *scenes;
   uint32_t scene_count, camera_count;
   const struct instinct_batch_camera *cameras;
   /* One ID array per scene, each with scenes[s].count entries. NULL means
    * all IDs zero. Values are copied during recording, never retained. */
   const uint32_t *const *instance_ids;
};
struct instinct_batch_output *instinct_batch_output_import_planes(struct instinct_batch *,
   const struct instinct_batch_output_desc *);
int instinct_batch_output_plane_layout(struct instinct_batch_output *, uint32_t kind,
   struct instinct_batch_layout *);
int instinct_batch_render_planes(struct instinct_batch *, const struct instinct_batch_render_desc *,
   struct instinct_batch_output *, struct instinct_batch_fence **);

/* Additive scene-major camera grid. Existing render descriptors retain shared
 * cameras. scene_stride counts camera elements (not bytes), and must be >= M.
 * camera_elements bounds the supplied array, including padding between scenes.
 * The final used index is (N-1)*scene_stride + M-1; checked before recording.
 * Output order remains [scene,camera,y,x,C]. Works with v1 color-only or typed
 * output; IDs require typed output. All request data is borrowed for this call.
 */
#define INSTINCT_BATCH_GRID_VERSION 1
struct instinct_batch_camera_grid_desc {
   uint32_t version, size;
   const struct instinct_batch_scene *scenes;
   uint32_t scene_count, camera_count;
   const struct instinct_batch_camera *cameras;
   uint64_t scene_stride, camera_elements;
   const uint32_t *const *instance_ids;
};
int instinct_batch_render_grid(struct instinct_batch *, const struct instinct_batch_camera_grid_desc *,
   struct instinct_batch_output *, struct instinct_batch_fence **);

#ifdef __cplusplus
}
#endif
#endif
