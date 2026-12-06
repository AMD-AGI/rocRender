/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

/* OpenCL spelling compatibility; topology and ABI types come from Mesa poly. */
#define global
#define constant const
#define private
#define DEVICE(type_) type_ *
#define PACKED __attribute__((packed, aligned(4)))
typedef unsigned char uchar;
typedef unsigned uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned long long uintptr_t;
typedef unsigned atomic_uint;

static __device__ inline unsigned
atomic_fetch_add(volatile unsigned *p, unsigned v)
{
   return atomicAdd((unsigned *)p, v);
}

static __device__ inline unsigned
align(unsigned n, unsigned a)
{
   return (n + a - 1) & ~(a - 1);
}

static __device__ inline unsigned
sub_sat(unsigned a, unsigned b)
{
   return a > b ? a - b : 0;
}

static __device__ inline float
clamp(float v, float a, float b)
{
   return fminf(fmaxf(v, a), b);
}

static __device__ inline float
mad(float a, float b, float c)
{
   return fmaf(a, b, c);
}

static __device__ inline unsigned
clz(unsigned v)
{
   return v ? __clz(v) : 32;
}

static __device__ inline uint3
operator+(unsigned a, uint3 b)
{
   return make_uint3(a + b.x, a + b.y, a + b.z);
}

static __device__ inline void
vstore3(uint3 v, unsigned offset, unsigned *p)
{
   p[3 * offset] = v.x;
   p[3 * offset + 1] = v.y;
   p[3 * offset + 2] = v.z;
}

#define POLY_TES_PATCH_ID_STRIDE 8192
