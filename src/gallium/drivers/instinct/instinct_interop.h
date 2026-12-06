/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

#ifndef INSTINCT_INTEROP_H
#define INSTINCT_INTEROP_H

#include <stdint.h>

#define INSTINCT_INTEROP_VERSION 1

enum instinct_interop_operation {
   INSTINCT_INTEROP_QUERY,
   INSTINCT_INTEROP_ACQUIRE,
   INSTINCT_INTEROP_RELEASE,
};

/* MesaGLInteropEGLExportObject in.out_driver_data points to this structure.
 * Check out_driver_data_written and status, not just the Mesa return value.
 * A recognized request suppresses fd export; export separately with no driver
 * data to obtain an owned fd. Only HIP VMM allocations imported through
 * GL_EXT_memory_object_fd are supported. QUERY describes a mip's linear,
 * sample-interleaved layout; size covers only that mip (all its layers).
 * Keep the GL object alive during external access.
 *
 * runtime is the address of hipGetDevice from the caller's loaded runtime.
 * stream is an ordinary non-null hipStream_t from that runtime/device (not
 * a default/per-thread stream sentinel). The caller retains stream ownership.
 * RELEASE submits preceding GL users and enqueues a driver-created event wait
 * on the consumer stream. ACQUIRE records an event on the producer stream and
 * makes subsequent GL work wait for it. Call ACQUIRE before recording GL work
 * which reads or overwrites externally accessed storage. Neither operation
 * waits on the CPU or accepts an unvalidated opaque event pointer.
 */
struct instinct_interop {
   uint32_t version;
   uint32_t operation;
   uint32_t level;
   int32_t status;
   uint64_t stream;
   uint64_t runtime;
   uint64_t allocation_offset;
   uint64_t size;
   uint32_t row_stride;
   uint32_t layer_stride;
   uint32_t sample_count;
   uint32_t reserved;
};

#endif
