/* SPDX-License-Identifier: MIT */
#ifndef IVK_HAZARD_H
#define IVK_HAZARD_H
/* Per-command-buffer memory hazard summaries.
 *
 * A summary lists the device VA ranges a sealed command buffer may write (W)
 * and read (R) as half-open [lo, hi) intervals, sorted and coalesced. It is an
 * allowlist: anything the recorder cannot describe makes the command buffer
 * "unknown", which must be treated as conflicting with everything. A NULL
 * summary pointer always means unknown; a sealed summary is immutable and
 * refcounted so users may keep it beyond command buffer reset/destroy.
 *
 * Caps: writes over IVK_HAZARD_WRITE_CAP make the summary unknown (widening
 * writes would cause false conflicts everywhere). Reads over IVK_HAZARD_READ_CAP
 * are coarsened by merging the smallest gaps, which is a sound superset.
 *
 * This file has no Mesa dependencies so it can be unit-tested standalone. */
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>

#define IVK_HAZARD_WRITE_CAP 64
#define IVK_HAZARD_READ_CAP 64
/* Read ranges separated by at most this many bytes are merged at seal. */
#define IVK_HAZARD_READ_GAP 256

struct ivk_range {
   uint64_t lo, hi; /* half-open */
};

struct ivk_hazard {
   atomic_uint refs;
   uint32_t n_w, n_r;
   struct ivk_range w[IVK_HAZARD_WRITE_CAP];
   struct ivk_range r[IVK_HAZARD_READ_CAP];
};

/* Mutable recording state; unsorted until sealed. */
struct ivk_hazard_builder {
   struct ivk_range *w, *r;
   uint32_t n_w, cap_w, n_r, cap_r;
   const char *unknown; /* non-NULL: why the summary is unknown */
};

void ivk_hazard_builder_reset(struct ivk_hazard_builder *b);
void ivk_hazard_builder_finish(struct ivk_hazard_builder *b);
/* Adds [address, address + size); size 0 or address 0 is ignored. An overflow
 * of address + size is treated as unknown. */
void ivk_hazard_builder_add(struct ivk_hazard_builder *b, bool write,
                            uint64_t address, uint64_t size);
/* Unions a sealed summary in; NULL (unknown) makes the builder unknown. */
void ivk_hazard_builder_merge(struct ivk_hazard_builder *b, const struct ivk_hazard *h);
static inline void
ivk_hazard_builder_set_unknown(struct ivk_hazard_builder *b, const char *why)
{
   if (!b->unknown)
      b->unknown = why;
}
/* Returns a new summary with one reference, or NULL (with b->unknown set) if
 * the builder is unknown, exceeds the write cap, or allocation fails. */
struct ivk_hazard *ivk_hazard_builder_seal(struct ivk_hazard_builder *b);

struct ivk_hazard *ivk_hazard_ref(struct ivk_hazard *h);
void ivk_hazard_unref(struct ivk_hazard *h);

/* True if a and b may race: Wa∩(Rb∪Wb) or Ra∩Wb is non-empty. Both must be
 * non-NULL (unknown is handled by the caller). */
bool ivk_hazard_conflicts(const struct ivk_hazard *a, const struct ivk_hazard *b);

/* Admission test for reordering/concurrency: true only if both summaries are
 * known (non-NULL) and neither writes memory the other reads or writes. */
static inline bool
ivk_hazard_disjoint(const struct ivk_hazard *a, const struct ivk_hazard *b)
{
   return a && b && !ivk_hazard_conflicts(a, b);
}

/* New summary (one reference) covering a and b, or NULL if either is unknown,
 * the union exceeds the write cap, or allocation fails. */
struct ivk_hazard *ivk_hazard_union(const struct ivk_hazard *a, const struct ivk_hazard *b);

#endif
