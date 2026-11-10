/* SPDX-License-Identifier: MIT */
#ifndef IR_TARGET_H
#define IR_TARGET_H

#include <stdbool.h>
#include <stdint.h>

#define IR_TARGET_WAVE_SIZE 64
#ifdef __cplusplus
static_assert(IR_TARGET_WAVE_SIZE == 64, "software raster ABI requires wave64");
#else
_Static_assert(IR_TARGET_WAVE_SIZE == 64, "software raster ABI requires wave64");
#endif

enum ir_target_feature {
   IR_TARGET_DOT4 = 1u << 0,
};
enum ir_target_quirk {
   IR_TARGET_QUIRK_NOINLINE_VERTEX = 1u << 0,
   IR_TARGET_QUIRK_UBO_GUARDED_LOAD = 1u << 1,
};
enum ir_kernel_kind {
   IR_KERNEL_RASTER, IR_KERNEL_RASTER_ACTIVE, IR_KERNEL_DEPTH,
   IR_KERNEL_VERTEX, IR_KERNEL_RT, IR_KERNEL_COMPUTE,
   /* Register-capped RT megakernel (INSTINCT_DEBUG=nortcap disables). */
   IR_KERNEL_RT_LEAN, IR_KERNEL_KIND_COUNT,
};
struct ir_target {
   char id[64], processor[32];
   unsigned minor;
   unsigned wave_size, simds_per_cu, cus;
   /* Unified VGPR/AGPR pool, in wave-sized registers per SIMD. AGPR usage
    * consumes this same pool; it must not be counted as extra occupancy. */
   unsigned max_vgprs_per_simd, lds_per_cu;
   uint32_t features, quirks;
};
struct ir_target_tuning {
   unsigned vgprs_per_wave, spill_retry_threshold;
};

/* No ROCm link/build dependency. Reads the versioned HIP device-properties ABI
 * from the dlopened runtime. Fails closed on unsupported ABI or non-wave64. */
bool ir_target_query(struct ir_target *target, void *runtime, int ordinal);
/* NULL when the PCI device id has no known marketing name. */
const char *ir_target_marketing_name(unsigned pci_device_id);
bool ir_target_admitted(const struct ir_target *target, unsigned vendor,
                        unsigned kfd_gfx_version);
const struct ir_target_tuning *ir_target_tuning(const struct ir_target *target,
                                               enum ir_kernel_kind kind);
/* Zero means no occupancy attribute. Nonzero is a minimum waves-per-SIMD
 * derived from the shared VGPR/AGPR pool and the per-kind register budget. */
unsigned ir_target_waves_per_eu(const struct ir_target *target,
                                enum ir_kernel_kind kind);
/* NULL-device/offline emission: no unverified optional instructions, all
 * correctness workarounds enabled. Not an admitted hardware target. */
const struct ir_target *ir_target_conservative(void);

#endif
