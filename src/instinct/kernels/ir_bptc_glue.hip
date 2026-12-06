/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

/* Mesa BPTC fetch decoder/table adaptation for the neutral HIP codec.
 * Source: src/util/format/texcompress_bptc_tmp.h; no encoder paths. */
static __device__ int ir_bc_sign_extend(unsigned value, unsigned bits);

