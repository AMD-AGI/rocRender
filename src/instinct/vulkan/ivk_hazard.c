/* SPDX-License-Identifier: MIT */
#include "ivk_hazard.h"
#include <stdlib.h>
#include <string.h>

/* Recording appends unsorted ranges; compact in place once the list grows past
 * this, so long command buffers that rebind the same buffers stay bounded. */
#define IVK_HAZARD_COMPACT 1024

static int
ivk_range_compare(const void *a, const void *b)
{
   const struct ivk_range *x = a, *y = b;
   if (x->lo != y->lo)
      return x->lo < y->lo ? -1 : 1;
   return x->hi < y->hi ? -1 : x->hi > y->hi;
}

static int
ivk_u64_compare(const void *a, const void *b)
{
   uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
   return x < y ? -1 : x > y;
}

/* Sorts and merges ranges whose gap is at most `gap` bytes (0 merges touching
 * and overlapping ranges only). Returns the new count. */
static uint32_t
ivk_ranges_coalesce(struct ivk_range *r, uint32_t n, uint64_t gap)
{
   if (n < 2)
      return n;
   qsort(r, n, sizeof(*r), ivk_range_compare);
   uint32_t out = 0;
   for (uint32_t i = 1; i < n; i++) {
      if (r[i].lo <= r[out].hi || r[i].lo - r[out].hi <= gap) {
         if (r[i].hi > r[out].hi)
            r[out].hi = r[i].hi;
      } else {
         r[++out] = r[i];
      }
   }
   return out + 1;
}

/* r is sorted and disjoint. Merges the smallest gaps until n <= cap; the
 * result covers a superset of the input. Returns the new count. */
static uint32_t
ivk_ranges_coarsen(struct ivk_range *r, uint32_t n, uint32_t cap)
{
   if (n <= cap)
      return n;
   uint64_t *gaps = malloc((n - 1) * sizeof(*gaps));
   uint64_t threshold;
   if (gaps) {
      for (uint32_t i = 0; i + 1 < n; i++)
         gaps[i] = r[i + 1].lo - r[i].hi;
      qsort(gaps, n - 1, sizeof(*gaps), ivk_u64_compare);
      /* Removing the n - cap smallest gaps leaves at most cap ranges. Ties may
       * merge a few more, which is still sound. */
      threshold = gaps[n - cap - 1];
      free(gaps);
   } else {
      threshold = UINT64_MAX; /* out of memory: one hull range */
   }
   uint32_t out = 0;
   for (uint32_t i = 1; i < n; i++) {
      if (r[i].lo - r[out].hi <= threshold)
         r[out].hi = r[i].hi;
      else
         r[++out] = r[i];
   }
   return out + 1;
}

void
ivk_hazard_builder_finish(struct ivk_hazard_builder *b)
{
   free(b->w);
   free(b->r);
   memset(b, 0, sizeof(*b));
}

void
ivk_hazard_builder_reset(struct ivk_hazard_builder *b)
{
   b->n_w = b->n_r = 0;
   b->unknown = NULL;
}

static bool
ivk_ranges_push(struct ivk_range **ranges, uint32_t *n, uint32_t *cap,
                uint64_t lo, uint64_t hi, uint64_t gap)
{
   /* Cheap duplicate filter for the common rebind-per-draw pattern. */
   if (*n && (*ranges)[*n - 1].lo == lo && (*ranges)[*n - 1].hi == hi)
      return true;
   if (*n == *cap) {
      if (*n >= IVK_HAZARD_COMPACT) {
         *n = ivk_ranges_coalesce(*ranges, *n, gap);
         /* Compaction must free at least a quarter or the array grows. */
         if (*n < *cap - *cap / 4)
            goto append;
      }
      uint32_t grow = *cap ? *cap * 2 : 32;
      struct ivk_range *bigger = realloc(*ranges, grow * sizeof(**ranges));
      if (!bigger)
         return false;
      *ranges = bigger;
      *cap = grow;
   }
append:
   (*ranges)[(*n)++] = (struct ivk_range){lo, hi};
   return true;
}

void
ivk_hazard_builder_add(struct ivk_hazard_builder *b, bool write,
                       uint64_t address, uint64_t size)
{
   if (b->unknown || !address || !size)
      return;
   uint64_t hi = address + size;
   if (hi < address) {
      b->unknown = "address overflow";
      return;
   }
   bool ok = write ? ivk_ranges_push(&b->w, &b->n_w, &b->cap_w, address, hi, 0) :
                     ivk_ranges_push(&b->r, &b->n_r, &b->cap_r, address, hi, IVK_HAZARD_READ_GAP);
   if (!ok)
      b->unknown = "out of memory";
}

void
ivk_hazard_builder_merge(struct ivk_hazard_builder *b, const struct ivk_hazard *h)
{
   if (!h) {
      ivk_hazard_builder_set_unknown(b, "unknown command buffer");
      return;
   }
   for (uint32_t i = 0; i < h->n_w; i++)
      ivk_hazard_builder_add(b, true, h->w[i].lo, h->w[i].hi - h->w[i].lo);
   for (uint32_t i = 0; i < h->n_r; i++)
      ivk_hazard_builder_add(b, false, h->r[i].lo, h->r[i].hi - h->r[i].lo);
}

struct ivk_hazard *
ivk_hazard_builder_seal(struct ivk_hazard_builder *b)
{
   if (b->unknown)
      return NULL;
   b->n_w = ivk_ranges_coalesce(b->w, b->n_w, 0);
   if (b->n_w > IVK_HAZARD_WRITE_CAP) {
      b->unknown = "write cap";
      return NULL;
   }
   b->n_r = ivk_ranges_coalesce(b->r, b->n_r, IVK_HAZARD_READ_GAP);
   b->n_r = ivk_ranges_coarsen(b->r, b->n_r, IVK_HAZARD_READ_CAP);
   struct ivk_hazard *h = calloc(1, sizeof(*h));
   if (!h) {
      b->unknown = "out of memory";
      return NULL;
   }
   atomic_init(&h->refs, 1);
   h->n_w = b->n_w;
   h->n_r = b->n_r;
   if (b->n_w)
      memcpy(h->w, b->w, b->n_w * sizeof(*h->w));
   if (b->n_r)
      memcpy(h->r, b->r, b->n_r * sizeof(*h->r));
   return h;
}

struct ivk_hazard *
ivk_hazard_ref(struct ivk_hazard *h)
{
   if (h)
      atomic_fetch_add_explicit(&h->refs, 1, memory_order_relaxed);
   return h;
}

void
ivk_hazard_unref(struct ivk_hazard *h)
{
   if (h && atomic_fetch_sub_explicit(&h->refs, 1, memory_order_acq_rel) == 1)
      free(h);
}

/* Both lists sorted and disjoint. */
static bool
ivk_ranges_overlap(const struct ivk_range *a, uint32_t na,
                   const struct ivk_range *b, uint32_t nb)
{
   uint32_t i = 0, j = 0;
   while (i < na && j < nb) {
      if (a[i].hi <= b[j].lo)
         i++;
      else if (b[j].hi <= a[i].lo)
         j++;
      else
         return true;
   }
   return false;
}

bool
ivk_hazard_conflicts(const struct ivk_hazard *a, const struct ivk_hazard *b)
{
   return ivk_ranges_overlap(a->w, a->n_w, b->w, b->n_w) ||
          ivk_ranges_overlap(a->w, a->n_w, b->r, b->n_r) ||
          ivk_ranges_overlap(a->r, a->n_r, b->w, b->n_w);
}

struct ivk_hazard *
ivk_hazard_union(const struct ivk_hazard *a, const struct ivk_hazard *b)
{
   if (!a || !b)
      return NULL;
   struct ivk_hazard_builder builder = {0};
   ivk_hazard_builder_merge(&builder, a);
   ivk_hazard_builder_merge(&builder, b);
   struct ivk_hazard *h = ivk_hazard_builder_seal(&builder);
   ivk_hazard_builder_finish(&builder);
   return h;
}
