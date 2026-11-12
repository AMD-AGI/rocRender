/* SPDX-License-Identifier: MIT */
#include "../ir_target.h"
#include <stdio.h>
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
   return 0;
}
