/* SPDX-License-Identifier: MIT */
#include "../ir_target.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); return 1; } } while (0)

int main(void)
{
   struct ir_target target = {.processor = "gfx1250", .wave_size = 32};
   CHECK(ir_target_admitted(&target, 0x1002, 120500));
   CHECK(!ir_target_admitted(&target, 0x10de, 120500));
   CHECK(!ir_target_admitted(&target, 0x1002, 90500));
   target.wave_size = 64;
   CHECK(!ir_target_admitted(&target, 0x1002, 120500));

   strcpy(target.processor, "gfx950");
   CHECK(ir_target_admitted(&target, 0x1002, 90500));
   target.wave_size = 32;
   CHECK(!ir_target_admitted(&target, 0x1002, 90500));
   strcpy(target.processor, "gfx1251");
   CHECK(!ir_target_admitted(&target, 0x1002, 120501));

   /* Untuned gfx1250 keeps correctness support without borrowing CDNA
    * register budgets. Synthetic topology must not enable occupancy caps. */
   strcpy(target.processor, "gfx1250");
   target.wave_size = 32;
   target.simds_per_cu = 4;
   target.max_vgprs_per_simd = 1024;
   for (unsigned kind = 0; kind < IR_KERNEL_KIND_COUNT; kind++) {
      const struct ir_target_tuning *tuning = ir_target_tuning(&target, kind);
      CHECK(tuning->vgprs_per_wave == 0);
      CHECK(tuning->spill_retry_threshold == 64);
      /* The explicit lean experiment is an override, not a default. */
      if (kind != IR_KERNEL_RT_LEAN || !getenv("INSTINCT_EXP_RT_LEAN_VGPRS"))
         CHECK(ir_target_waves_per_eu(&target, kind) == 0);
   }
   CHECK(ir_target_tuning(&target, IR_KERNEL_KIND_COUNT)->vgprs_per_wave == 0);
   CHECK(!ir_target_admitted(NULL, 0x1002, 120500));
   const struct { const char *name; unsigned kfd; } controls[] = {
      {"gfx90a", 90010}, {"gfx942", 90402}, {"gfx950", 90500},
   };
   for (unsigned i = 0; i < sizeof(controls)/sizeof(controls[0]); i++) {
      strcpy(target.processor, controls[i].name);
      target.wave_size = 64;
      CHECK(ir_target_admitted(&target, 0x1002, controls[i].kfd));
      target.wave_size = 32;
      CHECK(!ir_target_admitted(&target, 0x1002, controls[i].kfd));
   }
   return 0;
}
