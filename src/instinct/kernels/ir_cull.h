/* SPDX-License-Identifier: MIT */
#ifndef IR_CULL_H
#define IR_CULL_H

/* Conservative draw-level frustum cull. Everything here is appended after the
 * complete frame module source, so the rendering kernels and the shared
 * ir_run_vs dispatch are compiled from exactly the same source with or without
 * culling. A culled draw is skipped through data the rendering kernels already
 * honour: its vertex and setup work entries become ~0u and its primitive
 * records are written empty, as setup writes them for a rejected primitive. */

/* One cull-eligible command of an epoch. lo/hi/invalid accumulate the
 * order-encoded xyz bounds of the cull input over every referenced vertex;
 * the host uploads them empty (lo = ~0u, hi = 0, invalid = 0) with every
 * frame, so no accumulator state survives between emissions. */
struct ir_cull_draw {
   unsigned command, input, planes;
   unsigned vertex_first, vertex_count, setup_first, setup_count;
   unsigned lo[3], hi[3], invalid, culled;
};

/* A draw of one camera of a cull launch. */
struct ir_cull_ref {
   unsigned camera, draw;
   /* camera == ~0u: bounds already accumulated in this ir_cull_draw (device
    * address) by an earlier launch of the same frame. */
   unsigned long long bounds;
};

/* Per-camera inputs of one cull launch (by value). owners[i] names the draw
 * whose bounds draw i reuses (itself if it owns its bounds key). */
#define IR_CULL_BATCH 16
#define IR_CULL_CLASSIFY 4
#define IR_CULL_VERIFY_SLOTS 8
struct ir_cull_batch {
   unsigned long long arena[IR_CULL_BATCH], commands[IR_CULL_BATCH], draws[IR_CULL_BATCH];
   unsigned long long owners[IR_CULL_BATCH];
   unsigned long long vertex_work[IR_CULL_BATCH], setup_work[IR_CULL_BATCH], primitives[IR_CULL_BATCH];
   unsigned count[IR_CULL_BATCH];
   /* Large draws of each camera whose setup groups are classified. */
   unsigned classify[IR_CULL_BATCH][IR_CULL_CLASSIFY];
   unsigned classify_count[IR_CULL_BATCH];
   /* Debug: nonzero records skip decisions in slot verify - 1 without
    * skipping, for ir_cull_verify_kernel after setup. */
   unsigned verify;
};

/* Outward float intervals enclosing every value the vertex shader can
 * compute for an accepted position chain, fused or unfused, with or without
 * FTZ/DAZ, and regardless of this kernel's own denormal mode.
 *
 * Invariant: no finite endpoint lies in the open band (-FLT_MIN, FLT_MIN);
 * such endpoints are pushed out to -FLT_MIN (lo) or FLT_MIN (hi). Hence an
 * interval containing any tiny value contains 0 and both tiny signs, so a
 * flushed (DAZ) operand or a flushed (FTZ) result stays enclosed, and
 * endpoints are never subnormal or zero, so 0*inf never occurs in products.
 *
 * Each operation rounds to nearest and then steps one float outward with
 * integer arithmetic: next_down(nearest(y)) <= y <= next_up(nearest(y)), and
 * rounding is monotone, so any computed result of the same operation on
 * enclosed operands (one rounding for FMA, two for mul+add) is enclosed. A
 * flushed tiny result of this kernel, or a wrong-direction step from +-0, is
 * corrected by the band rule above. NaN endpoints become unbounded, so an
 * unbounded or nonfinite final result keeps the draw. */
struct ir_cull_interval { float lo, hi; };
#ifdef __HIP_DEVICE_COMPILE__
#define IR_CULL_MIN 0x1p-126f
#define IR_CULL_MAX 0x1.fffffep127f
static __device__ __forceinline__ ir_cull_interval ir_cull_unknown()
{ return {-__builtin_inff(), __builtin_inff()}; }
static __device__ __forceinline__ ir_cull_interval ir_cull_band(float lo, float hi)
{
   lo = fabsf(lo) < IR_CULL_MIN ? -IR_CULL_MIN : lo;
   hi = fabsf(hi) < IR_CULL_MIN ? IR_CULL_MIN : hi;
   /* NaN (from inf - inf) compares false above: make it unbounded. */
   lo = lo == lo ? lo : -__builtin_inff();
   hi = hi == hi ? hi : __builtin_inff();
   return {lo, hi};
}
static __device__ __forceinline__ ir_cull_interval ir_cull_widen(float lo, float hi)
{
   /* One float outward; +-0 may step the wrong way, which the band fixes.
    * Infinities and NaN are handled by the band, not stepped. */
   unsigned l = __float_as_uint(lo), h = __float_as_uint(hi);
   bool lf = fabsf(lo) <= IR_CULL_MAX, hf = fabsf(hi) <= IR_CULL_MAX;
   lo = lf ? __uint_as_float(lo > 0.f ? l - 1 : l + 1) : lo;
   hi = hf ? __uint_as_float(hi < 0.f ? h - 1 : h + 1) : hi;
   return ir_cull_band(lo, hi);
}
static __device__ __forceinline__ ir_cull_interval ir_cull_point(float x)
{ return isfinite(x) ? ir_cull_band(x, x) : ir_cull_unknown(); }
/* Exact fetched bounds of the vertex input; only the band rule applies. */
static __device__ __forceinline__ ir_cull_interval ir_cull_box(float lo, float hi)
{ return ir_cull_band(lo, hi); }
static __device__ __forceinline__ ir_cull_interval ir_cull_neg(ir_cull_interval a)
{ return {-a.hi, -a.lo}; }
static __device__ __forceinline__ ir_cull_interval ir_cull_add(ir_cull_interval a, ir_cull_interval b)
{ return ir_cull_widen(a.lo + b.lo, a.hi + b.hi); }
static __device__ __forceinline__ ir_cull_interval ir_cull_mul(ir_cull_interval a, ir_cull_interval b)
{
   /* Endpoints are never 0 or NaN, so no product is 0*inf. */
   float x = a.lo * b.lo, y = a.lo * b.hi, z = a.hi * b.lo, w = a.hi * b.hi;
   return ir_cull_widen(fminf(fminf(x, y), fminf(z, w)), fmaxf(fmaxf(x, y), fmaxf(z, w)));
}
/* p is the exact 32-bit float the shader loaded. A normal finite p gives a
 * monotone map: two products. Otherwise use its band interval. */
static __device__ __forceinline__ ir_cull_interval ir_cull_pmul(float p, ir_cull_interval b)
{
   if (!(fabsf(p) >= IR_CULL_MIN && fabsf(p) <= IR_CULL_MAX))
      return ir_cull_mul(ir_cull_point(p), b);
   float x = p * b.lo, y = p * b.hi;
   return p > 0.f ? ir_cull_widen(x, y) : ir_cull_widen(y, x);
}
#endif /* __HIP_DEVICE_COMPILE__ */

#endif
