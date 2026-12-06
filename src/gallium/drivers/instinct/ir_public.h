/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

#ifndef IR_PUBLIC_H
#define IR_PUBLIC_H

struct pipe_screen;
struct sw_winsys;

struct pipe_screen *
instinct_create_screen(struct sw_winsys *winsys);

#endif
