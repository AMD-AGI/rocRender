/* SPDX-License-Identifier: MIT */
#include "ir_target.h"
#include <ctype.h>
#include <dlfcn.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <string.h>

/* Linux HIP R0600 ABI prefix through gcnArchName. Never use the unversioned
 * getter: it has a different layout. Extra storage accommodates the trailing
 * fields of the frozen versioned ABI without exposing HIP headers to Mesa. */
struct ir_hip_props_r0600 {
   char name[256];
   char uuid[16];
   char luid[8];
   unsigned int luidDeviceNodeMask;
   size_t totalGlobalMem;
   size_t sharedMemPerBlock;
   int regsPerBlock;
   int warpSize;
   size_t memPitch;
   int maxThreadsPerBlock;
   int maxThreadsDim[3];
   int maxGridSize[3];
   int clockRate;
   size_t totalConstMem;
   int major;
   int minor;
   size_t textureAlignment;
   size_t texturePitchAlignment;
   int deviceOverlap;
   int multiProcessorCount;
   int kernelExecTimeoutEnabled;
   int integrated;
   int canMapHostMemory;
   int computeMode;
   int maxTexture1D;
   int maxTexture1DMipmap;
   int maxTexture1DLinear;
   int maxTexture2D[2];
   int maxTexture2DMipmap[2];
   int maxTexture2DLinear[3];
   int maxTexture2DGather[2];
   int maxTexture3D[3];
   int maxTexture3DAlt[3];
   int maxTextureCubemap;
   int maxTexture1DLayered[2];
   int maxTexture2DLayered[3];
   int maxTextureCubemapLayered[2];
   int maxSurface1D;
   int maxSurface2D[2];
   int maxSurface3D[3];
   int maxSurface1DLayered[2];
   int maxSurface2DLayered[3];
   int maxSurfaceCubemap;
   int maxSurfaceCubemapLayered[2];
   size_t surfaceAlignment;
   int concurrentKernels;
   int ECCEnabled;
   int pciBusID;
   int pciDeviceID;
   int pciDomainID;
   int tccDriver;
   int asyncEngineCount;
   int unifiedAddressing;
   int memoryClockRate;
   int memoryBusWidth;
   int l2CacheSize;
   int persistingL2CacheMaxSize;
   int maxThreadsPerMultiProcessor;
   int streamPrioritiesSupported;
   int globalL1CacheSupported;
   int localL1CacheSupported;
   size_t sharedMemPerMultiprocessor;
   int regsPerMultiprocessor;
   int managedMemory;
   int isMultiGpuBoard;
   int multiGpuBoardGroupID;
   int hostNativeAtomicSupported;
   int singleToDoublePrecisionPerfRatio;
   int pageableMemoryAccess;
   int concurrentManagedAccess;
   int computePreemptionSupported;
   int canUseHostPointerForRegisteredMem;
   int cooperativeLaunch;
   int cooperativeMultiDeviceLaunch;
   size_t sharedMemPerBlockOptin;
   int pageableMemoryAccessUsesHostPageTables;
   int directManagedMemAccessFromHost;
   int maxBlocksPerMultiProcessor;
   int accessPolicyMaxWindowSize;
   size_t reservedSharedMemPerBlock;
   int hostRegisterSupported;
   int sparseHipArraySupported;
   int hostRegisterReadOnlySupported;
   int timelineSemaphoreInteropSupported;
   int memoryPoolsSupported;
   int gpuDirectRDMASupported;
   unsigned int gpuDirectRDMAFlushWritesOptions;
   int gpuDirectRDMAWritesOrdering;
   unsigned int
   memoryPoolSupportedHandleTypes;
   int deferredMappingHipArraySupported;
   int ipcEventSupported;
   int clusterLaunch;
   int unifiedFunctionPointers;
   int reserved[63];
   int hipReserved[32];
   /* HIP Only struct members */
   char gcnArchName[256];
};

#define ALL_QUIRKS (IR_TARGET_QUIRK_UBO_GUARDED_LOAD)
struct target_row {
   const char *processor;
   unsigned kfd, wave_size, simds, vgprs;
   uint32_t features;
   struct ir_target_tuning tuning[IR_KERNEL_KIND_COUNT];
};
/* Pool sizes include the unified accumulator allocation: do not add another
 * AGPR pool to these limits. Unmeasured targets retain uncapped codegen. */
static const struct target_row targets[] = {
   /* Occupancy tuning is disabled until measured on gfx1250. */
   {"gfx1250", 120500, 32, 0, 256, 0,
    {{0,64},{0,64},{0,64},{0,64},{0,64},{0,64},{0,64}}},
   {"gfx90a", 90010, 64, 4, 512, IR_TARGET_DOT4,
    {{0,64},{0,64},{0,64},{0,64},{0,64},{0,64},{0,64}}},
   {"gfx942", 90402, 64, 4, 512, IR_TARGET_DOT4,
    /* RT_LEAN: 168 = three waves per SIMD, measured on MI325X (results/RT-LEAN2.md). */
    {{0,64},{0,64},{0,64},{0,64},{0,64},{0,64},{168,64}}},
   {"gfx950", 90500, 64, 4, 512, IR_TARGET_DOT4,
    /* Only IR_KERNEL_RASTER (ir_raster_kernel) and RT carry occupancy attributes. */
    {{256,64},{0,64},{0,64},{0,64},{256,64},{0,64},{0,64}}},
};
static const struct target_row *row_for(const struct ir_target *t)
{
   if (t)
      for (unsigned i = 0; i < sizeof(targets)/sizeof(targets[0]); i++)
         if (!strcmp(t->processor, targets[i].processor)) return &targets[i];
   return NULL;
}
static const struct { unsigned pci_device_id; const char *name; } marketing_names[] = {
   {0x75a3, "AMD Instinct MI355X"},
};
const char *ir_target_marketing_name(unsigned pci_device_id)
{
   for (unsigned i = 0; i < sizeof(marketing_names)/sizeof(marketing_names[0]); i++)
      if (marketing_names[i].pci_device_id == pci_device_id) return marketing_names[i].name;
   return NULL;
}
const struct ir_target *ir_target_conservative(void)
{
   static const struct ir_target fallback = {
      .wave_size = IR_TARGET_DEFAULT_WAVE_SIZE, .simds_per_cu = 4,
      .max_vgprs_per_simd = 256, .lds_per_cu = 65536,
      .quirks = ALL_QUIRKS,
   };
   return &fallback;
}
bool ir_target_query(struct ir_target *t, void *runtime, int ordinal)
{
   int (*get_props)(void *, int) = dlsym(runtime, "hipGetDevicePropertiesR0600");
   /* The versioned struct is <2 KiB; generous aligned trailing storage allows
    * the getter to write its complete struct, not just our prefix. */
   union { struct ir_hip_props_r0600 props; max_align_t align; char storage[4096]; } p = {0};
   if (!get_props || get_props(&p, ordinal)) return false;
   struct ir_hip_props_r0600 *h = &p.props;
   size_t len = strnlen(h->gcnArchName, sizeof(h->gcnArchName));
   if (!len || len >= sizeof(t->id) || (h->warpSize != 32 && h->warpSize != 64) ||
       h->multiProcessorCount <= 0 || !h->sharedMemPerMultiprocessor) return false;
   *t = *ir_target_conservative();
   t->wave_size = h->warpSize;
   memcpy(t->id, h->gcnArchName, len + 1);
   size_t n = strcspn(t->id, ":");
   if (n < 6 || n >= sizeof(t->processor) || strncmp(t->id, "gfx", 3)) return false;
   memcpy(t->processor, t->id, n); t->processor[n] = 0;
   for (size_t i = 3; i < n; i++)
      if (!isxdigit((unsigned char)t->processor[i])) return false;
   /* CDNA processor spelling has a decimal generation and hex stepping. */
   if (strcmp(t->processor, "gfx1250") &&
       (n != 6 || t->processor[3] != '9')) return false;
   t->minor = !strcmp(t->processor, "gfx1250") ? 5 : t->processor[4] - '0';
   if (t->minor > 9) return false;
   t->cus = h->multiProcessorCount;
   t->lds_per_cu = h->sharedMemPerMultiprocessor;
   const struct target_row *row = row_for(t);
   if (row) {
      t->simds_per_cu = row->simds;
      t->max_vgprs_per_simd = row->vgprs;
      t->features = row->features;
   } else {
      static atomic_bool warned;
      if (!atomic_exchange(&warned, true))
         fprintf(stderr, "instinct: unvalidated CDNA processor %s; conservative capabilities, admission disabled\n", t->processor);
   }
   return true;
}
bool ir_target_admitted(const struct ir_target *t, unsigned vendor, unsigned kfd)
{
   const struct target_row *row = row_for(t);
   return row && vendor == 0x1002 && row->kfd == kfd && t->wave_size == row->wave_size;
}
const struct ir_target_tuning *ir_target_tuning(const struct ir_target *t, enum ir_kernel_kind kind)
{
   static const struct ir_target_tuning fallback = {0, 64};
   const struct target_row *row = row_for(t);
   return row && (unsigned)kind < IR_KERNEL_KIND_COUNT ? &row->tuning[kind] : &fallback;
}
unsigned ir_target_waves_per_eu(const struct ir_target *t, enum ir_kernel_kind kind)
{
   unsigned budget = ir_target_tuning(t, kind)->vgprs_per_wave;
   if (kind == IR_KERNEL_RT_LEAN && getenv("INSTINCT_EXP_RT_LEAN_VGPRS")) /* EXPERIMENT */
      budget = atoi(getenv("INSTINCT_EXP_RT_LEAN_VGPRS"));
   if (!t || !budget || !t->simds_per_cu) return 0;
   unsigned waves_per_cu = t->max_vgprs_per_simd * t->simds_per_cu / budget;
   return waves_per_cu / t->simds_per_cu;
}
