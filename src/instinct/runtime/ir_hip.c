/*
 * Copyright © 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 */

/*
 * HIP runtime wrapper for the instinct driver.
 *
 * The HIP runtime and hipRTC are bound at run time with dlopen/dlsym so the
 * driver has no link-time dependency on ROCm.
 */

#include "ir_hip.h"
#include "ir_target.h"
#include "ir_compiler_options.h"
#include "ir_debug.h"
#include "util/log.h"
#undef MESA_LOG_TAG
#define MESA_LOG_TAG "instinct"
#include "ir_clear_source.h"
#include "ir_transfer_source.h"
#include "ir_texture.h"
#include "ir_blit.h"
#include "ir_blit_header.h"
#include "ir_blit_source.h"
#include "ir_state_header.h"
#include "ir_raster_header.h"
#include "ir_format_source.h"
#include "ir_texture_header.h"
#include "ir_texture_source.h"
#include "ir_bptc_source.h"
#include "ir_bc_source.h"
#include "util/disk_cache.h"
#include "util/u_debug.h"
#include "util/macros.h"
#include "util/os_file.h"
#include "util/os_misc.h"
#include "util/os_time.h"
#include "util/simple_mtx.h"
#include "util/u_queue.h"

#include <dirent.h>
#include <dlfcn.h>
#include <elf.h>
#include <endian.h>
#include <spawn.h>
#include <signal.h>
#include <poll.h>
#include <sched.h>
#include <time.h>
#include <sys/wait.h>
#include <sys/socket.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#if defined(__linux__) && defined(__has_include)
#if __has_include(<linux/kfd_ioctl.h>)
#include <linux/kfd_ioctl.h>
#include <sys/ioctl.h>
#define IR_HAVE_KFD_CLOCK 1
#endif
#endif
#include <glob.h>
#include <limits.h>
#include <inttypes.h>
#include <link.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

/* HIP constants used by this file. */
#define IR_HIP_MEMCPY_H2D          1
#define IR_HIP_MEMCPY_D2H          2
#define IR_HIP_MEMCPY_D2D          3
#define IR_HIP_STREAM_NON_BLOCKING 1
#define IR_HIP_EVENT_DISABLE_TIMING 2
#define IR_HIP_ERROR_NOT_READY     600
#define IR_HIP_FUNC_LOCAL_SIZE_BYTES 3
#define IR_HIP_MAX_THREADS_PER_CU 57
#define IR_HIP_CU_COUNT 63
#define IR_HIP_SHARED_SIZE_PER_CU 10002 /* hipDeviceAttributeMaxSharedMemoryPerMultiprocessor */

#define IR_HIP_CLEAR_BLOCK_SIZE 256
#define IR_HIP_CLEAR_MAX_BLOCKS 65535
#define IR_HIP_MAX_ELEMENT_BYTES 16

#define IR_HIP_WALL_CLOCK_RATE 10017 /* kHz */
#define IR_HIP_HOST_MAPPED 2
#define IR_HIP_HOST_COHERENT 0x40000000u

/* Linux HIP VMM ABI. This is not the CUDA opaque-fd calling convention. */
struct ir_hip_location { int type, id; };
struct ir_hip_access { struct ir_hip_location location; int flags; };
struct ir_hip_properties {
   int type, handles;
   struct ir_hip_location location;
   void *win32;
   struct { unsigned char compression, rdma; unsigned short usage; } flags;
};

/* Only ordinary mirror/device allocations participate. Mapped coherent
 * allocations are deliberately untracked and always use HIP's real free. */
#define IR_HIP_CACHE_BUCKETS 15
#define IR_HIP_CACHE_LIMIT (64u * 1024u * 1024u)
struct ir_cached_allocation {
   struct ir_cached_allocation *next;
   void *address;
   unsigned bucket;
   bool host;
};

struct ir_retired_allocation {
   struct ir_retired_allocation *next;
   void *address;
   bool host;
};

struct ir_hip {
   atomic_uint refs;
   simple_mtx_t retired_mutex;
   struct ir_retired_allocation *retired;
   simple_mtx_t allocation_cache_mutex;
   struct ir_cached_allocation *cache_live;
   struct ir_cached_allocation *allocation_cache[2][IR_HIP_CACHE_BUCKETS];
   size_t allocation_cache_bytes;
   struct ir_hip_memory *retired_memory;
   struct ir_hip *registry_next;
   bool registered, quarantined, private_owner;
   simple_mtx_t submit_mutex;
   void *recorders[2];
   atomic_bool reset;
   atomic_int reset_status;
   atomic_uint_fast64_t timestamp_last;
   atomic_uint_fast64_t raster_bytes;
   uint64_t max_kernel_scratch, scratch_lanes;
   void *wavelog; /* INSTINCT_DEBUG=rtwavelog record buffer (device) */
   unsigned compute_units;
   struct ir_target target;
   char architecture_option[96];
   char wave_size_option[32];
   unsigned block_threads, block_shared_bytes;
   struct disk_cache *cache;
   char device_lib_option[PATH_MAX];
   char compiler_path[PATH_MAX];
   char rtc_path[PATH_MAX];
   char comgr_path[PATH_MAX];
   void *runtime, *stream, *module;
   int device;
   int runtime_version;
   void *primary_context;
   bool preserve_current;
   int (*primary_release)(int);
   void *clear_batch, *clear_cameras, *status_batch, *stencil_blit, *timestamp;
   void *transfer_module, *copy_batch, *copy_buffer, *copy_rows, *copy_elements, *copy_elements_rows, *fill_buffer, *wait_value, *query_timestamp, *query_copy, *query_add_dispatch;
   void *blit_module[2], *blit_kernel[2], *resolve_kernel[2];
   int timestamp_fd;
   uint32_t timestamp_gpu;
   uint64_t timestamp_frequency;
   int (*host_device_pointer)(void **, void *, unsigned);

   int (*set_device)(int);
   int (*device_uuid)(void *, int);
   int (*pci_bus_id)(char *, int, int);
   /* KFD gpu_id of this device (0 = not resolved yet, UINT32_MAX = unknown) and the cached tenant count. */
   atomic_uint kfd_gpu_id, tenants;
   atomic_uint_fast64_t tenants_ns;
   int (*vm_create)(void **, size_t, const struct ir_hip_properties *, unsigned long long);
   int (*vm_import)(void **, void *, int);
   int (*vm_export)(void *, void *, int, unsigned long long);
   int (*vm_properties)(struct ir_hip_properties *, void *);
   int (*vm_granularity)(size_t *, const struct ir_hip_properties *, int);
   int (*vm_reserve)(void **, size_t, size_t, void *, unsigned long long);
   int (*vm_address_free)(void *, size_t);
   int (*vm_map)(void *, size_t, size_t, void *, unsigned long long);
   int (*vm_unmap)(void *, size_t);
   int (*vm_access)(void *, size_t, const struct ir_hip_access *, size_t);
   int (*vm_release)(void *);
   int (*range_handle)(void *, void *, size_t, int, unsigned long long);
   int (*stream_wait_event)(void *, void *, unsigned);
   int (*stream_device)(void *, int *);
   void *runtime_id;
   size_t vm_grain;
   unsigned char uuid[16];
   int (*mem_alloc)(void **, size_t);
   int (*mem_free)(void *);
#ifndef NDEBUG
   atomic_uint_fast64_t debug_alloc_bytes;
   int (*mem_size)(void *, size_t *);
#endif
   int (*host_alloc)(void **, size_t, unsigned);
   int (*host_free)(void *);
   int (*copy)(void *, const void *, size_t, int, void *);
   int (*copy2d)(void *, size_t, const void *, size_t, size_t, size_t, int,
                 void *);
   int (*module_load)(void **, const void *);
   int (*module_function)(void **, void *, const char *);
   int (*module_function_count)(unsigned *, void *);
   int (*function_attribute)(int *, int, void *);
   int (*module_occupancy)(int *, void *, int, size_t);
   int (*module_unload)(void *);
   int (*launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned,
                 unsigned, unsigned, void *, void **, void **);

   int (*sync)(void *);
   int (*stream_query)(void *);
   int (*stream_destroy)(void *);
   int (*event_create)(void **, unsigned);
   int (*event_record)(void *, void *);
   int (*event_query)(void *);
   int (*event_sync)(void *);
   int (*event_destroy)(void *);
   int (*event_elapsed)(float *, void *, void *);
};

struct ir_hip_memory {
   struct ir_hip *hip;
   struct ir_hip_memory *retired_next;
   void *handle, *address;
   size_t size;
   bool mapped;
   bool plain; /* hipMalloc storage exported as a dma-buf; no VMM handle or mapping */
};

struct ir_hip_event {
   atomic_uint refs;
   struct ir_hip *hip;
   void *event;
};

struct ir_hip_module {
   atomic_uint refs;
   struct ir_hip *hip;
   void *module;
};

struct ir_hip_kernel {
   struct ir_hip_module *module;
   void *function;
};

struct ir_hip_runtime_path {
   char path[PATH_MAX];
   unsigned count;
};

static bool
ir_hip_ok(struct ir_hip *hip, int result, const char *call)
{
   /* Runtime device faults are sticky. HIPRTC errors use a separate enum and
    * must never be mistaken for a device reset. Do not turn argument/resource
    * errors (or NOT_READY) into loss notifications.
    * Values verified against hip_runtime_api.h: deinitialized4, ECC214,
    * illegaladdress700, timeout702, destroyed709, assert710, launchfailure719.
    */
   if (hip && strncmp(call, "hiprtc", 6) &&
       (result == 4 || result == 214 || result == 700 || result == 702 ||
        result == 709 || result == 710 || result == 719)) {
      int expected = 0;
      atomic_compare_exchange_strong_explicit(&hip->reset_status, &expected, result,
                                             memory_order_relaxed, memory_order_relaxed);
      atomic_store_explicit(&hip->reset, true, memory_order_release);
   }
   if (result)
      mesa_loge("%s failed (HIP status %d)\n", call, result);
   return result == 0;
}

bool
ir_hip_device_reset(struct ir_hip *hip)
{
   return hip && atomic_load_explicit(&hip->reset, memory_order_acquire);
}

int
ir_hip_device_reset_status(struct ir_hip *hip)
{
   return hip ? atomic_load_explicit(&hip->reset_status, memory_order_relaxed) : 0;
}

static bool
ir_hip_select_device(struct ir_hip *hip)
{
   return hip && !ir_hip_device_reset(hip) && ir_hip_ok(hip, hip->set_device(hip->device), "hipSetDevice");
}

bool
ir_hip_poll_reset(struct ir_hip *hip)
{
   if (!hip || ir_hip_device_reset(hip))
      return hip && ir_hip_device_reset(hip);
   if (!ir_hip_select_device(hip))
      return ir_hip_device_reset(hip);
   int status = hip->stream_query(hip->stream);
   if (status != IR_HIP_ERROR_NOT_READY)
      ir_hip_ok(hip, status, "hipStreamQuery(reset)");
   return ir_hip_device_reset(hip);
}

/* Counts loaded libamdhip64.so[.*] objects and remembers the last path. */
static int
ir_hip_find_runtime(struct dl_phdr_info *info, size_t size, void *data)
{
   static const char prefix[] = "libamdhip64.so";
   struct ir_hip_runtime_path *found = data;
   const char *name = strrchr(info->dlpi_name, '/');

   (void)size;
   name = name ? name + 1 : info->dlpi_name;
   if (strncmp(name, prefix, sizeof(prefix) - 1) == 0 &&
       (name[sizeof(prefix) - 1] == '\0' || name[sizeof(prefix) - 1] == '.')) {
      found->count++;
      snprintf(found->path, sizeof(found->path), "%s", info->dlpi_name);
   }
   return 0;
}

/* Registry membership owns no reference. Lookup and last-reference removal
 * share this lock, so a screen can never acquire a retiring runtime owner.
 * Initialization is serialized separately because compilation retains refs.
 */
static simple_mtx_t ir_hip_registry_mutex = SIMPLE_MTX_INITIALIZER;
static simple_mtx_t ir_hip_init_mutex = SIMPLE_MTX_INITIALIZER;
static struct ir_hip *ir_hip_registry;

simple_mtx_t *
ir_hip_submission_mutex(struct ir_hip *hip)
{
   return &hip->submit_mutex;
}

void **
ir_hip_recorder_list(struct ir_hip *hip, enum ir_hip_recorder_kind kind)
{
   return &hip->recorders[kind];
}

static unsigned
ir_hip_cache_class(size_t bytes, size_t *capacity)
{
   *capacity = 4096;
   for (unsigned bucket = 0; bucket < IR_HIP_CACHE_BUCKETS; bucket++) {
      if (bytes <= *capacity)
         return bucket;
      *capacity *= 2;
   }
   *capacity = bytes;
   return IR_HIP_CACHE_BUCKETS;
}

static void *
ir_hip_cache_take(struct ir_hip *hip, unsigned bucket, bool host)
{
   if (bucket == IR_HIP_CACHE_BUCKETS)
      return NULL;
   simple_mtx_lock(&hip->allocation_cache_mutex);
   struct ir_cached_allocation *entry = hip->allocation_cache[host][bucket];
   if (entry) {
      hip->allocation_cache[host][bucket] = entry->next;
      hip->allocation_cache_bytes -= (size_t)4096 << bucket;
      entry->next = hip->cache_live;
      hip->cache_live = entry;
   }
   simple_mtx_unlock(&hip->allocation_cache_mutex);
   return entry ? entry->address : NULL;
}

static void
ir_hip_cache_track(struct ir_hip *hip, void *ptr, unsigned bucket, bool host)
{
   if (bucket == IR_HIP_CACHE_BUCKETS)
      return;
   struct ir_cached_allocation *entry = malloc(sizeof(*entry));
   if (!entry)
      return; /* Allocation stays valid, but will use the real HIP free. */
   *entry = (struct ir_cached_allocation){.address = ptr, .bucket = bucket, .host = host};
   simple_mtx_lock(&hip->allocation_cache_mutex);
   entry->next = hip->cache_live;
   hip->cache_live = entry;
   simple_mtx_unlock(&hip->allocation_cache_mutex);
}

/* Caller has established completion. Failed synchronization never reaches
 * this function: its allocation stays live/retired and cannot be reused. */
static bool
ir_hip_cache_put(struct ir_hip *hip, void *ptr, bool host)
{
   simple_mtx_lock(&hip->allocation_cache_mutex);
   struct ir_cached_allocation **link = &hip->cache_live;
   while (*link && ((*link)->address != ptr || (*link)->host != host))
      link = &(*link)->next;
   struct ir_cached_allocation *entry = *link;
   bool cached = false;
   if (entry) {
      *link = entry->next;
      size_t bytes = (size_t)4096 << entry->bucket;
      if (!ir_hip_device_reset(hip) && bytes <= IR_HIP_CACHE_LIMIT - hip->allocation_cache_bytes) {
         entry->next = hip->allocation_cache[host][entry->bucket];
         hip->allocation_cache[host][entry->bucket] = entry;
         hip->allocation_cache_bytes += bytes;
         cached = true;
      } else {
         free(entry);
      }
   }
   simple_mtx_unlock(&hip->allocation_cache_mutex);
   return cached;
}

/* Cache lock is a leaf: no registry/RTC/submission lock is acquired inside.
 * Cached device backing remains a real hipMalloc allocation, so hipMemGetInfo
 * already includes it in heap usage and excludes it from the scratch budget.
 * Evict only completed entries, never cache_live or retired allocations.
 */
static bool
ir_hip_cache_evict(struct ir_hip *hip)
{
   bool success = true;
   simple_mtx_lock(&hip->allocation_cache_mutex);
   for (unsigned host = 0; host < 2 && success; host++) {
      for (unsigned bucket = 0; bucket < IR_HIP_CACHE_BUCKETS && success; bucket++) {
         struct ir_cached_allocation **head = &hip->allocation_cache[host][bucket];
         while (*head) {
            struct ir_cached_allocation *entry = *head;
            int status = host ? hip->host_free(entry->address) : hip->mem_free(entry->address);
            if (!ir_hip_ok(hip, status, "HIP allocation cache eviction")) {
               success = false;
               break; /* Preserve failed storage for retry/quarantine. */
            }
            *head = entry->next;
            hip->allocation_cache_bytes -= (size_t)4096 << bucket;
            free(entry);
         }
      }
   }
   simple_mtx_unlock(&hip->allocation_cache_mutex);
   return success;
}

/* Last owner only, after retired allocations have drained. */
static bool
ir_hip_cache_finish(struct ir_hip *hip)
{
   if (!ir_hip_cache_evict(hip))
      return false;
   while (hip->cache_live) {
      struct ir_cached_allocation *entry = hip->cache_live;
      hip->cache_live = entry->next;
      free(entry);
   }
   return true;
}

static bool
ir_hip_read_uint_file(const char *path, unsigned *value)
{
   FILE *f = fopen(path, "r");
   if (!f)
      return false;
   bool ok = fscanf(f, "%u", value) == 1;
   fclose(f);
   return ok;
}

/* KFD topology gpu_id of the HIP device, matched by PCI domain and location (bus/device/function). */
static unsigned
ir_hip_kfd_gpu_id(struct ir_hip *hip)
{
   char bus_id[64];
   unsigned domain, bus, dev, fn;
   if (!hip->pci_bus_id || hip->pci_bus_id(bus_id, sizeof(bus_id), hip->device) ||
       sscanf(bus_id, "%x:%x:%x.%x", &domain, &bus, &dev, &fn) != 4)
      return UINT32_MAX;
   unsigned location = bus << 8 | dev << 3 | fn;
   DIR *nodes = opendir("/sys/class/kfd/kfd/topology/nodes");
   if (!nodes)
      return UINT32_MAX;
   unsigned gpu_id = UINT32_MAX;
   struct dirent *node;
   while (gpu_id == UINT32_MAX && (node = readdir(nodes))) {
      if (node->d_name[0] < '0' || node->d_name[0] > '9')
         continue;
      char path[160], key[64];
      unsigned long long value;
      snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%s/properties", node->d_name);
      FILE *f = fopen(path, "r");
      if (!f)
         continue;
      bool loc = false, dom = false;
      while (fscanf(f, "%63s %llu", key, &value) == 2) {
         if (!strcmp(key, "location_id")) loc = value == location;
         else if (!strcmp(key, "domain")) dom = value == domain;
      }
      fclose(f);
      snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%s/gpu_id", node->d_name);
      unsigned id;
      if (loc && dom && ir_hip_read_uint_file(path, &id) && id)
         gpu_id = id;
   }
   closedir(nodes);
   return gpu_id;
}

/* Number of processes (this one included) with KFD queues on this device, from /sys/class/kfd/kfd/proc; 0 if
 * unknown. Re-read at most every 250 ms. A runtime property of the device: whether other compute work shares it. */
unsigned
ir_hip_device_tenants(struct ir_hip *hip)
{
   uint64_t now = os_time_get_nano();
   uint64_t last = atomic_load_explicit(&hip->tenants_ns, memory_order_relaxed);
   if (last && now - last < 250000000ull)
      return atomic_load_explicit(&hip->tenants, memory_order_relaxed);
   unsigned gpu_id = atomic_load_explicit(&hip->kfd_gpu_id, memory_order_relaxed);
   if (!gpu_id) {
      gpu_id = ir_hip_kfd_gpu_id(hip);
      atomic_store_explicit(&hip->kfd_gpu_id, gpu_id, memory_order_relaxed);
   }
   unsigned count = 0;
   DIR *procs = gpu_id != UINT32_MAX ? opendir("/sys/class/kfd/kfd/proc") : NULL;
   struct dirent *proc;
   while (procs && (proc = readdir(procs))) {
      if (proc->d_name[0] < '0' || proc->d_name[0] > '9')
         continue;
      char path[192];
      snprintf(path, sizeof(path), "/sys/class/kfd/kfd/proc/%s/queues", proc->d_name);
      DIR *queues = opendir(path);
      struct dirent *queue;
      while (queues && (queue = readdir(queues))) {
         unsigned id;
         if (queue->d_name[0] < '0' || queue->d_name[0] > '9')
            continue;
         snprintf(path, sizeof(path), "/sys/class/kfd/kfd/proc/%s/queues/%s/gpuid", proc->d_name, queue->d_name);
         if (ir_hip_read_uint_file(path, &id) && id == gpu_id) {
            count++;
            break;
         }
      }
      if (queues)
         closedir(queues);
   }
   if (procs)
      closedir(procs);
   atomic_store_explicit(&hip->tenants, count, memory_order_relaxed);
   atomic_store_explicit(&hip->tenants_ns, now, memory_order_relaxed);
   return count;
}

/* INSTINCT_DEBUG=rtwavelog: device buffer of per-wave records written by the RT megakernel's direct
 * entry: qword 0 = record count, records of 4 qwords from qword 8. Dumped at release to
 * $INSTINCT_RT_WAVELOG_FILE (default stderr) as "IRW <block x> <block y> <realtime start> <realtime end>
 * <shader clocks> <HW_ID hex> <XCC_ID>" in record order. */
#define IR_HIP_WAVELOG_RECORDS (1u << 21)
uint64_t
ir_hip_wavelog_address(struct ir_hip *hip)
{
   if (!hip->wavelog) {
      size_t bytes = (8 + 4 * (size_t)IR_HIP_WAVELOG_RECORDS) * sizeof(uint64_t);
      void *buffer = ir_hip_alloc(hip, bytes);
      uint64_t zero[8] = {0};
      if (!buffer || !ir_hip_copy_h2d(hip, buffer, zero, sizeof(zero)) || !ir_hip_synchronize(hip))
         return 0;
      hip->wavelog = buffer;
   }
   return (uintptr_t)hip->wavelog;
}

static void
ir_hip_wavelog_dump(struct ir_hip *hip)
{
   uint64_t count = 0;
   if (!ir_hip_synchronize(hip) || !ir_hip_copy_d2h(hip, &count, hip->wavelog, sizeof(count)))
      return;
   count = MIN2(count, IR_HIP_WAVELOG_RECORDS);
   uint64_t *records = malloc(MAX2(count, 1) * 4 * sizeof(uint64_t));
   if (!records || (count && !ir_hip_copy_d2h(hip, records, (uint64_t *)hip->wavelog + 8, count * 4 * sizeof(uint64_t)))) {
      free(records);
      return;
   }
   const char *path = getenv("INSTINCT_RT_WAVELOG_FILE");
   FILE *f = path ? fopen(path, "w") : stderr;
   if (f) {
      for (uint64_t i = 0; i < count; i++) {
         const uint64_t *r = records + 4 * i;
         fprintf(f, "IRW %u %u %" PRIu64 " %" PRIu64 " %" PRIu64 " %x %u\n", (unsigned)(r[0] & 0xffff),
                 (unsigned)((r[0] >> 16) & 0xffff), r[1], r[2], r[3] & ((UINT64_C(1) << 48) - 1),
                 (unsigned)(r[0] >> 32), (unsigned)(r[3] >> 48));
      }
      if (f != stderr)
         fclose(f);
   }
   free(records);
}

/* Drop one reference; last-reference teardown remains under the registry lock
 * until all runtime operations have succeeded. A newly discovered fatal fault
 * therefore cannot remove the identity and allow a poisoned owner to revive. */
void
ir_hip_release(struct ir_hip *hip)
{
   simple_mtx_lock(&ir_hip_registry_mutex);
   bool last = atomic_fetch_sub(&hip->refs, 1) == 1;
   if (!last) {
      simple_mtx_unlock(&ir_hip_registry_mutex);
      return;
   }
   if (hip->registered && (hip->quarantined || ir_hip_device_reset(hip)))
      goto quarantine;
   if (hip->set_device && !hip->preserve_current &&
       !ir_hip_ok(hip, hip->set_device(hip->device), "hipSetDevice(release)"))
      goto quarantine;

   if (hip->wavelog) {
      ir_hip_wavelog_dump(hip);
   }
   /* Failed nonfatal releases are retried only after the queue has drained.
    * Keep each allocation record until the corresponding release succeeds. */
   if (hip->retired && hip->sync &&
       !ir_hip_ok(hip, hip->sync(hip->stream), "hipStreamSynchronize(retired)"))
      goto quarantine;
   while (hip->retired) {
      struct ir_retired_allocation *allocation = hip->retired;
      int status = allocation->host ? hip->host_free(allocation->address) :
                                     hip->mem_free(allocation->address);
      if (!ir_hip_ok(hip, status, allocation->host ? "hipHostFree(retired)" : "hipFree(retired)"))
         goto quarantine;
      hip->retired = allocation->next;
      free(allocation);
   }
   if (!ir_hip_cache_finish(hip))
      goto quarantine;
   if (hip->transfer_module && hip->module_unload) {
      if (!ir_hip_ok(hip, hip->module_unload(hip->transfer_module), "hipModuleUnload(transfer)"))
         goto quarantine;
      hip->transfer_module = NULL;
   }
   for (unsigned bc = 0; bc < 2; bc++) {
      if (!hip->blit_module[bc] || !hip->module_unload)
         continue;
      if (!ir_hip_ok(hip, hip->module_unload(hip->blit_module[bc]), "hipModuleUnload(blit)"))
         goto quarantine;
      hip->blit_module[bc] = NULL;
   }
   if (hip->module && hip->module_unload) {
      if (!ir_hip_ok(hip, hip->module_unload(hip->module), "hipModuleUnload"))
         goto quarantine;
      hip->module = NULL;
   }
   if (hip->stream && hip->stream_destroy) {
      if (!ir_hip_ok(hip, hip->stream_destroy(hip->stream), "hipStreamDestroy"))
         goto quarantine;
      hip->stream = NULL;
   }
   if (hip->primary_context && hip->primary_release) {
      if (!ir_hip_ok(hip, hip->primary_release(hip->device), "hipDevicePrimaryCtxRelease"))
         goto quarantine;
      hip->primary_context = NULL;
   }
   if (hip->registered) {
      struct ir_hip **link = &ir_hip_registry;
      while (*link != hip)
         link = &(*link)->registry_next;
      *link = hip->registry_next;
   }
   simple_mtx_unlock(&ir_hip_registry_mutex);
   disk_cache_destroy(hip->cache);
   if (hip->timestamp_fd >= 0)
      close(hip->timestamp_fd);
   if (hip->runtime)
      dlclose(hip->runtime);
   simple_mtx_destroy(&hip->submit_mutex);
   simple_mtx_destroy(&hip->retired_mutex);
   simple_mtx_destroy(&hip->allocation_cache_mutex);
   free(hip);
   return;
quarantine:
   /* Never reset a shared primary context owned by external HIP clients. A
    * registered failed owner is retained until process teardown; new screen
    * creation refuses it. Host/device allocations are not prematurely reused.
    * An initialization candidate is not registered and has no outstanding work. */
   if (hip->registered) {
      hip->quarantined = true;
      atomic_store_explicit(&hip->refs, 1, memory_order_release);
      simple_mtx_unlock(&ir_hip_registry_mutex);
      return;
   }
   simple_mtx_unlock(&ir_hip_registry_mutex);
   disk_cache_destroy(hip->cache);
   if (hip->timestamp_fd >= 0)
      close(hip->timestamp_fd);
   if (hip->runtime) dlclose(hip->runtime);
   simple_mtx_destroy(&hip->submit_mutex);
   simple_mtx_destroy(&hip->retired_mutex);
   simple_mtx_destroy(&hip->allocation_cache_mutex);
   free(hip);
}

void
ir_hip_reference(struct ir_hip *hip)
{
   atomic_fetch_add(&hip->refs, 1);
}

/* Resolve one symbol into the function pointer at dst. */
static bool
ir_hip_load_sym(void *lib, const char *name, void *dst)
{
   void *sym = dlsym(lib, name);

   if (!sym) {
      mesa_loge("missing %s\n", name);
      return false;
   }
   memcpy(dst, &sym, sizeof(sym));
   return true;
}

#define IR_HIP_LOAD(lib, dst, name)                                          \
   do {                                                                      \
      if (!ir_hip_load_sym(lib, name, &(dst)))                               \
         goto fail;                                                          \
   } while (0)

/* Use the already loaded HIP runtime if there is exactly one. */
static void *
ir_hip_open_runtime(void)
{
   struct ir_hip_runtime_path loaded = {0};
   void *runtime;

   dl_iterate_phdr(ir_hip_find_runtime, &loaded);
   if (loaded.count > 1) {
      mesa_loge("refusing multiple loaded HIP runtimes\n");
      return NULL;
   }

   runtime = dlopen(loaded.count ? loaded.path : "libamdhip64.so",
                    RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
   if (!runtime && !loaded.count)
      runtime = dlopen("libamdhip64.so", RTLD_NOW | RTLD_LOCAL);
   return runtime;
}

/* Keep compiler DSOs out of the renderer. Identify their files for the child
 * and cache fingerprint without loading compiler globals into this process. */
static bool
ir_hip_compiler_paths(struct ir_hip *hip)
{
   Dl_info location;
   const char *slash;
   char path[PATH_MAX], pattern[PATH_MAX], driver_id[BLAKE3_HEX_LEN];
   glob_t dirs = {0}, files = {0};
   blake3_hasher hash;
   cache_key id;
   if (!dladdr((void *)hip->mem_alloc, &location) ||
       !(slash = strrchr(location.dli_fname, '/')) ||
       snprintf(hip->rtc_path, sizeof(hip->rtc_path), "%.*s/libhiprtc.so",
                (int)(slash - location.dli_fname), location.dli_fname) >= (int)sizeof(hip->rtc_path))
      return false;
   if (!realpath(hip->rtc_path, path)) return false;
   _mesa_blake3_init(&hash);
   snprintf(hip->comgr_path, sizeof(hip->comgr_path), "%.*s/libamd_comgr.so.3",
            (int)(slash - location.dli_fname), location.dli_fname);
   /* Privileged processes ignore the override and use the installed helper. */
   const char *helper = os_get_option_secure("INSTINCT_COMPILER_PATH");
   if (snprintf(hip->compiler_path, sizeof(hip->compiler_path), "%s",
                helper && helper[0] ? helper : IR_COMPILER_PATH) >= (int)sizeof(hip->compiler_path))
      return false;
   size_t helper_bytes; char *helper_data = os_read_file(hip->compiler_path, &helper_bytes);
   if (!helper_data) return true;
   _mesa_blake3_update(&hash, "isolated-compiler-protocol-2", 28);
   _mesa_blake3_update(&hash, helper_data, helper_bytes); free(helper_data);
   const char *names[] = {"libhiprtc.so", "libamd_comgr.so.3", "libamdhip64.so"};
   for (unsigned i = 0; i < 3; i++) {
      snprintf(pattern, sizeof(pattern), "%.*s/%s", (int)(slash - location.dli_fname), location.dli_fname, names[i]);
      size_t bytes; char *data = os_read_file(pattern, &bytes);
      if (!data) return true; /* No unsafe cache reuse if fingerprints unavailable. */
      _mesa_blake3_update(&hash, data, bytes); free(data);
   }
   if (getenv("HIPRTC_COMPILE_OPTIONS_APPEND") || getenv("HIPRTC_LINK_OPTIONS_APPEND") ||
       getenv("HIP_DEVICE_LIB_PATH") || getenv("ROCM_PATH")) return true;
   if (snprintf(pattern, sizeof(pattern), "%.*s/../llvm/lib/clang/*/lib/amdgcn/bitcode/",
                (int)(slash - location.dli_fname), location.dli_fname) >= (int)sizeof(pattern) ||
       glob(pattern, 0, NULL, &dirs) || dirs.gl_pathc != 1 || !realpath(dirs.gl_pathv[0], path)) goto out;
   snprintf(pattern, sizeof(pattern), "%s/*.bc", path);
   if (glob(pattern, 0, NULL, &files) || !files.gl_pathc) goto out;
   for (size_t i = 0; i < files.gl_pathc; i++) {
      size_t bytes; char *data = os_read_file(files.gl_pathv[i], &bytes);
      if (!data) goto out;
      _mesa_blake3_update(&hash, data, bytes); free(data);
   }
   snprintf(hip->device_lib_option, sizeof(hip->device_lib_option), "--hip-device-lib-path=%s", path);
   if (!disk_cache_get_function_identifier(ir_hip_create, &hash)) goto out;
   _mesa_blake3_final(&hash, id); _mesa_blake3_format(driver_id, id);
   char cache_name[96];
   snprintf(cache_name, sizeof(cache_name), "instinct-%s", hip->target.id);
   hip->cache = disk_cache_create(cache_name, driver_id, 0);
out:
   globfree(&dirs); globfree(&files);
   return true;
}

/* KFD's public clock ioctl reads the GPU steady counter, not a correlated host
 * clock estimate. It neither queues GPU work nor waits for the render stream.
 */
static bool
ir_hip_timestamp_ticks(struct ir_hip *hip, uint64_t *ticks)
{
#ifdef IR_HAVE_KFD_CLOCK
   struct kfd_ioctl_get_clock_counters_args counters = {
      .gpu_id = hip->timestamp_gpu,
   };
   if (hip->timestamp_fd < 0 ||
       ioctl(hip->timestamp_fd, AMDKFD_IOC_GET_CLOCK_COUNTERS, &counters) ||
       !counters.gpu_clock_counter)
      return false;
   *ticks = counters.gpu_clock_counter;
   return true;
#else
   return false;
#endif
}
static bool
ir_hip_timestamp_now(struct ir_hip *hip, uint64_t *nanoseconds)
{
   uint64_t ticks;
   if (!ir_hip_timestamp_supported(hip) ||
       !ir_hip_timestamp_ticks(hip, &ticks))
      return false;
   *nanoseconds = (__uint128_t)ticks * 1000000000 / hip->timestamp_frequency;
   return true;
}

uint64_t
ir_hip_safe_timestamp(struct ir_hip *hip)
{
   uint64_t timestamp;
   if (ir_hip_device_reset(hip) || !ir_hip_timestamp_now(hip, &timestamp) || ir_hip_device_reset(hip))
      return atomic_load_explicit(&hip->timestamp_last, memory_order_acquire);
   uint_fast64_t last = atomic_load_explicit(&hip->timestamp_last, memory_order_relaxed);
   while (last < timestamp && !atomic_compare_exchange_weak_explicit(&hip->timestamp_last, &last, timestamp,
                                                                   memory_order_release, memory_order_relaxed))
      ;
   return last > timestamp ? last : timestamp;
}

bool
ir_hip_timestamp_supported(struct ir_hip *hip)
{
   return hip && hip->timestamp_frequency;
}

bool
ir_hip_timestamp_result(struct ir_hip *hip, uint64_t ticks,
                         uint64_t *nanoseconds)
{
   if (!ir_hip_timestamp_supported(hip))
      return false;
   *nanoseconds = (__uint128_t)ticks * 1000000000 / hip->timestamp_frequency;
   return true;
}

bool
ir_hip_timestamp_record(struct ir_hip *hip, uint64_t *sample)
{
   void *device_sample;
   if (!ir_hip_timestamp_supported(hip) || !ir_hip_select_device(hip) ||
       !ir_hip_ok(hip, hip->host_device_pointer(&device_sample, sample, 0), "hipHostGetDevicePointer"))
      return false;
   void *args[] = {&device_sample};
   return ir_hip_ok(hip, hip->launch(hip->timestamp, 1, 1, 1, 1, 1, 1, 0,
                               hip->stream, args, NULL),
                    "hipModuleLaunchKernel(timestamp)");
}

uint64_t *
ir_hip_timestamp_alloc(struct ir_hip *hip)
{
   void *sample = NULL;
   if (!ir_hip_timestamp_supported(hip) || !ir_hip_select_device(hip) ||
       !ir_hip_ok(hip, hip->host_alloc(&sample, sizeof(uint64_t), IR_HIP_HOST_MAPPED), "hipHostMalloc(timestamp)"))
      return NULL;
   return sample;
}

static bool
ir_parse_pci(const char *pci, unsigned *domain, unsigned *bdf)
{
   unsigned fields[4], digits[4] = {4, 2, 2, 1};
   const char separators[4] = {':', ':', '.', '\0'};
   for (unsigned i = 0; i < 4; i++) {
      fields[i] = 0;
      for (unsigned j = 0; j < digits[i]; j++) {
         unsigned char c = *pci++;
         if (!isxdigit(c))
            return false;
         fields[i] = fields[i] * 16 + (isdigit(c) ? c - '0' : tolower(c) - 'a' + 10);
      }
      if (*pci++ != separators[i])
         return false;
   }
   if (fields[2] > 31 || fields[3] > 7)
      return false;
   *domain = fields[0];
   *bdf = (fields[1] << 8) | (fields[2] << 3) | fields[3];
   return true;
}

static bool
ir_parse_kfd_properties(FILE *file, uint64_t values[5])
{
   const char *required[] = {"domain", "location_id", "vendor_id", "gfx_target_version", "simd_count"};
   char line[256], key[64], number[128];
   unsigned seen = 0;
   while (fgets(line, sizeof(line), file)) {
      int consumed = 0;
      if (!strchr(line, '\n') && !feof(file))
         return false;
      if (sscanf(line, "%63s %127s %n", key, number, &consumed) != 2 || line[consumed])
         return false;
      char *end;
      errno = 0;
      if (number[0] == '-' || number[0] == '+')
         return false;
      unsigned long long value = strtoull(number, &end, 10);
      if (errno || !number[0] || *end)
         return false;
      for (unsigned i = 0; i < ARRAY_SIZE(required); i++) {
         if (!strcmp(key, required[i])) {
            if (seen & (1u << i))
               return false;
            seen |= 1u << i;
            values[i] = value;
         }
      }
   }
   return !ferror(file) && (seen & 15) == 15;
}

static bool
ir_parse_kfd_gpu_id(FILE *file, unsigned *gpu)
{
   char line[64], *end;
   if (!fgets(line, sizeof(line), file) || line[0] == '-' || line[0] == '+')
      return false;
   errno = 0;
   unsigned long long value = strtoull(line, &end, 10);
   while (*end && isspace((unsigned char)*end)) end++;
   if (errno || end == line || *end || !value || value > UINT_MAX ||
       fgetc(file) != EOF || ferror(file))
      return false;
   *gpu = value;
   return true;
}

struct ir_kfd_device {
   unsigned gpu_id;
   uint64_t vendor_id, gfx_target_version;
   uint32_t simd_count;
};

/* Match the selected HIP device by full physical PCI identity. HIP ordinals
 * may be renumbered and marketing strings may change between runtime versions.
 */
static bool
ir_hip_kfd_device(struct ir_hip *hip, struct ir_kfd_device *result)
{
   int (*pci_id)(char *, int, int) = dlsym(hip->runtime, "hipDeviceGetPCIBusId");
   char pci[32], path[PATH_MAX];
   unsigned domain, bdf, matches = 0;
   glob_t nodes = {0};
   if (!pci_id ||
       !ir_hip_ok(hip, pci_id(pci, sizeof(pci), hip->device), "hipDeviceGetPCIBusId") ||
       !ir_parse_pci(pci, &domain, &bdf))
      return false;
   if (!glob("/sys/class/kfd/kfd/topology/nodes/*/properties", 0, NULL, &nodes)) {
      for (size_t i = 0; i < nodes.gl_pathc; i++) {
         uint64_t values[5] = {0};
         struct ir_kfd_device found = {0};
         FILE *file = fopen(nodes.gl_pathv[i], "r");
         if (!file)
            continue;
         bool valid = ir_parse_kfd_properties(file, values);
         fclose(file);
         if (!valid || values[0] != domain || values[1] != bdf)
            continue;
         found.vendor_id = values[2];
         found.gfx_target_version = values[3];
         found.simd_count = values[4] <= UINT32_MAX ? values[4] : 0;
         const char *slash = strrchr(nodes.gl_pathv[i], '/');
         if (snprintf(path, sizeof(path), "%.*s/gpu_id",
                      (int)(slash - nodes.gl_pathv[i]), nodes.gl_pathv[i]) >= (int)sizeof(path))
            continue;
         file = fopen(path, "r");
         if (file) {
            if (ir_parse_kfd_gpu_id(file, &found.gpu_id)) {
               *result = found;
               matches++;
            }
            fclose(file);
         }
      }
   }
   globfree(&nodes);
   return matches == 1;
}

static void
ir_hip_init_timestamp(struct ir_hip *hip)
{
#ifdef IR_HAVE_KFD_CLOCK
   int (*attribute)(int *, int, int) = dlsym(hip->runtime, "hipDeviceGetAttribute");
   int rate;
   uint64_t before, after, *sample = NULL;
   struct ir_kfd_device device;
   if (!attribute || !hip->host_device_pointer || !ir_hip_kfd_device(hip, &device) ||
       !ir_hip_ok(hip, attribute(&rate, IR_HIP_WALL_CLOCK_RATE, hip->device), "hipDeviceGetAttribute") || rate <= 0 ||
       !ir_hip_ok(hip, hip->module_function(&hip->timestamp, hip->module, "ir_timestamp"), "hipModuleGetFunction(timestamp)"))
      return;
   hip->timestamp_gpu = device.gpu_id;

   /* A separate fd shares the existing process's KFD state. No HSA init,
    * private ROCr structures, device queues or KFD memory allocations.
    */
   hip->timestamp_fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
   if (hip->timestamp_fd < 0)
      return;
   hip->timestamp_frequency = (uint64_t)rate * 1000;
   sample = ir_hip_timestamp_alloc(hip);
   if (!sample || !ir_hip_timestamp_ticks(hip, &before) ||
       !ir_hip_timestamp_record(hip, sample) || !ir_hip_synchronize(hip) ||
       !ir_hip_timestamp_ticks(hip, &after) || *sample < before || *sample > after)
      hip->timestamp_frequency = 0;
   ir_hip_free_pinned(hip, sample);
   if (!hip->timestamp_frequency) {
      close(hip->timestamp_fd);
      hip->timestamp_fd = -1;
   }
#endif
}

bool
ir_hip_enumerate_devices(uint32_t *count)
{
   *count = 0;
   void *runtime = ir_hip_open_runtime();
   if (!runtime)
      return true;
   int (*get_count)(int *) = dlsym(runtime, "hipGetDeviceCount");
   int devices = 0;
   int status = get_count ? get_count(&devices) : -1;
   dlclose(runtime);
   /* hipErrorNoDevice is normal on a machine without a supported GPU. */
   if (status == 100)
      return true;
   if (status || devices < 0)
      return false;
   *count = devices;
   return true;
}

bool
ir_hip_get_device_info(int ordinal, struct ir_hip_device_info *info)
{
   void *runtime = ir_hip_open_runtime();
   if (!runtime)
      return false;
   int (*get_name)(char *, int, int) = dlsym(runtime, "hipDeviceGetName");
   int (*get_uuid)(void *, int) = dlsym(runtime, "hipDeviceGetUuid");
   int (*get_memory)(size_t *, int) = dlsym(runtime, "hipDeviceTotalMem");
   int (*get_attribute)(int *, int, int) = dlsym(runtime, "hipDeviceGetAttribute");
   struct ir_hip probe = {.runtime = runtime, .device = ordinal};
   struct ir_kfd_device kfd = {0};
   size_t memory = 0;
   *info = (struct ir_hip_device_info){.ordinal = ordinal};
   bool success = get_name && get_uuid && get_memory && get_attribute &&
                  ir_hip_kfd_device(&probe, &kfd) &&
                  ir_target_query(&probe.target, runtime, ordinal) &&
                  ir_target_admitted(&probe.target, kfd.vendor_id, kfd.gfx_target_version) &&
                  !get_name(info->name, sizeof(info->name), ordinal) &&
                  !get_uuid(info->uuid, ordinal) && !get_memory(&memory, ordinal);
   const int attributes[] = {26, 27, 28, 29, 30, 31, 56, 74, 87, IR_HIP_WALL_CLOCK_RATE};
   uint32_t *outputs[] = {
      &info->block_size[0], &info->block_size[1], &info->block_size[2],
      &info->grid_size[0], &info->grid_size[1], &info->grid_size[2],
      &info->max_threads, &info->shared_size, &info->subgroup_size, &info->timestamp_khz,
   };
   for (unsigned i = 0; success && i < ARRAY_SIZE(attributes); i++) {
      int value = 0;
      success = !get_attribute(&value, attributes[i], ordinal) && value > 0;
      *outputs[i] = value;
   }
   info->memory_size = memory;
   info->simd_count = kfd.simd_count;
   /* These optional queries must not prevent device discovery on older HIP.
    * Without all of them RT retains its existing scratch-only stacks. */
   const int optional_attributes[] = {
      IR_HIP_SHARED_SIZE_PER_CU, IR_HIP_MAX_THREADS_PER_CU, IR_HIP_CU_COUNT,
   };
   uint32_t *optional_outputs[] = {
      &info->shared_size_per_cu, &info->max_threads_per_cu, &info->compute_units,
   };
   for (unsigned i = 0; success && i < ARRAY_SIZE(optional_attributes); i++) {
      int value = 0;
      if (!get_attribute(&value, optional_attributes[i], ordinal) && value > 0)
         *optional_outputs[i] = value;
   }
   int (*get_pci)(char *, int, int) = dlsym(runtime, "hipDeviceGetPCIBusId");
   char pci[32], path[128];
   unsigned device_id = 0;
   if (success && get_pci && !get_pci(pci, sizeof(pci), ordinal)) {
      unsigned domain, bdf;
      if (!ir_parse_pci(pci, &domain, &bdf)) {
         dlclose(runtime);
         return false;
      }
      info->pci_domain = domain;
      info->pci_bus = bdf >> 8;
      info->pci_device = (bdf >> 3) & 31;
      info->pci_function = bdf & 7;
      snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/device", pci);
      FILE *file = fopen(path, "r");
      if (file) {
         success = fscanf(file, "%x", &device_id) == 1 && device_id <= UINT16_MAX;
         fclose(file);
      } else {
         success = false;
      }
   } else {
      success = false;
   }
   info->pci_device_id = device_id;
   dlclose(runtime);
   return success && info->subgroup_size == probe.target.wave_size;
}

bool
ir_hip_get_memory_info(int ordinal, uint64_t *free_bytes, uint64_t *total_bytes)
{
   void *runtime = ir_hip_open_runtime();
   if (!runtime)
      return false;
   int (*get_context)(void **) = dlsym(runtime, "hipCtxGetCurrent");
   int (*set_context)(void *) = dlsym(runtime, "hipCtxSetCurrent");
   int (*set_device)(int) = dlsym(runtime, "hipSetDevice");
   int (*get_memory)(size_t *, size_t *) = dlsym(runtime, "hipMemGetInfo");
   void *previous = NULL;
   size_t available = 0, total = 0;
   bool saved = get_context && set_context && set_device && get_memory && !get_context(&previous);
   bool success = saved && !set_device(ordinal) && !get_memory(&available, &total);
   if (saved)
      success = !set_context(previous) && success;
   dlclose(runtime);
   if (success) {
      *free_bytes = available;
      *total_bytes = total;
   }
   return success;
}

/* ROCr lazily grows scratch backing per HSA queue, sized for hardware resident
 * waves even when a kernel's register occupancy is lower. Keep the owner's
 * maximum until retirement; existing frontend allocations are never revoked.
 */
uint64_t
ir_hip_memory_reserve(int ordinal)
{
   uint64_t scratch = 0, streams = 0;
   void *runtime = ir_hip_open_runtime();
   void *runtime_id = runtime ? dlsym(runtime, "hipGetDevice") : NULL;
   simple_mtx_lock(&ir_hip_registry_mutex);
   for (struct ir_hip *owner = ir_hip_registry; owner; owner = owner->registry_next) {
      if (owner->runtime_id != runtime_id || owner->device != ordinal)
         continue;
      scratch = MAX2(scratch, owner->max_kernel_scratch);
      streams += owner->stream != NULL;
   }
   simple_mtx_unlock(&ir_hip_registry_mutex);
   if (runtime)
      dlclose(runtime);
   return IR_HIP_MEMORY_RESERVE_FLOOR + scratch * streams;
}

unsigned
ir_hip_compute_units(struct ir_hip *hip)
{
   return hip->compute_units;
}

bool
ir_hip_owner_memory_info(struct ir_hip *hip, uint64_t *free_bytes,
                         uint64_t *reserve_bytes)
{
   uint64_t total;
   if (!ir_hip_get_memory_info(hip->device, free_bytes, &total))
      return false;
   *reserve_bytes = ir_hip_memory_reserve(hip->device);
   return true;
}

void
ir_hip_raster_account(struct ir_hip *hip, size_t bytes, bool allocate)
{
   if (allocate)
      atomic_fetch_add(&hip->raster_bytes, bytes);
   else
      atomic_fetch_sub(&hip->raster_bytes, bytes);
}

static struct ir_hip *
ir_hip_create_internal(int ordinal, float priority)
{
   int (*get_device)(int *);
   int (*get_name)(char *, int, int);
   int (*get_attribute)(int *, int, int);
   int (*primary_retain)(void **, int);
   int (*context_current)(void **);
   int (*stream_create)(void **, unsigned);
   int (*stream_create_priority)(void **, unsigned, int);
   int (*priority_range)(int *, int *);
   struct ir_hip_module *module;
   char device_name[256];
   char *error = NULL;
   simple_mtx_lock(&ir_hip_init_mutex);
   struct ir_hip *hip = calloc(1, sizeof(*hip));

   if (!hip) {
      simple_mtx_unlock(&ir_hip_init_mutex);
      return NULL;
   }
   simple_mtx_init(&hip->submit_mutex, mtx_plain);
   simple_mtx_init(&hip->retired_mutex, mtx_plain);
   simple_mtx_init(&hip->allocation_cache_mutex, mtx_plain);
   atomic_init(&hip->refs, 1);
   atomic_init(&hip->reset, false);
   atomic_init(&hip->reset_status, 0);
   atomic_init(&hip->timestamp_last, 0);
   atomic_init(&hip->raster_bytes, 0);
#ifndef NDEBUG
   atomic_init(&hip->debug_alloc_bytes, 0);
#endif
   hip->timestamp_fd = -1;

   hip->runtime = ir_hip_open_runtime();
   if (!hip->runtime)
      goto fail;

   IR_HIP_LOAD(hip->runtime, hip->set_device, "hipSetDevice");
   IR_HIP_LOAD(hip->runtime, hip->mem_alloc, "hipMalloc");
   IR_HIP_LOAD(hip->runtime, hip->mem_free, "hipFree");
#ifndef NDEBUG
   IR_HIP_LOAD(hip->runtime, hip->mem_size, "hipMemPtrGetInfo");
#endif
   IR_HIP_LOAD(hip->runtime, hip->host_alloc, "hipHostMalloc");
   IR_HIP_LOAD(hip->runtime, hip->host_free, "hipHostFree");
   hip->host_device_pointer = dlsym(hip->runtime, "hipHostGetDevicePointer");
   IR_HIP_LOAD(hip->runtime, hip->copy, "hipMemcpyAsync");
   IR_HIP_LOAD(hip->runtime, hip->copy2d, "hipMemcpy2DAsync");
   IR_HIP_LOAD(hip->runtime, hip->sync, "hipStreamSynchronize");
   IR_HIP_LOAD(hip->runtime, hip->stream_query, "hipStreamQuery");
   IR_HIP_LOAD(hip->runtime, hip->stream_destroy, "hipStreamDestroy");
   IR_HIP_LOAD(hip->runtime, hip->module_unload, "hipModuleUnload");
   IR_HIP_LOAD(hip->runtime, hip->launch, "hipModuleLaunchKernel");
   IR_HIP_LOAD(hip->runtime, hip->event_create, "hipEventCreateWithFlags");
   IR_HIP_LOAD(hip->runtime, hip->event_record, "hipEventRecord");
   IR_HIP_LOAD(hip->runtime, hip->event_query, "hipEventQuery");
   IR_HIP_LOAD(hip->runtime, hip->event_sync, "hipEventSynchronize");
   IR_HIP_LOAD(hip->runtime, hip->event_destroy, "hipEventDestroy");
   IR_HIP_LOAD(hip->runtime, hip->event_elapsed, "hipEventElapsedTime");
   IR_HIP_LOAD(hip->runtime, hip->stream_wait_event, "hipStreamWaitEvent");
   hip->stream_device = dlsym(hip->runtime, "hipStreamGetDevice");
   hip->runtime_id = dlsym(hip->runtime, "hipGetDevice");
   hip->device_uuid = dlsym(hip->runtime, "hipDeviceGetUuid");
   hip->pci_bus_id = dlsym(hip->runtime, "hipDeviceGetPCIBusId");
   int (*runtime_version)(int *) = dlsym(hip->runtime, "hipRuntimeGetVersion");
   if (!runtime_version ||
       !ir_hip_ok(hip, runtime_version(&hip->runtime_version), "hipRuntimeGetVersion") ||
       hip->runtime_version <= 0)
      hip->runtime_version = 0;
   hip->vm_create = dlsym(hip->runtime, "hipMemCreate");
   hip->vm_import = hip->runtime_version > 0 ?
      dlsym(hip->runtime, "hipMemImportFromShareableHandle") : NULL;
   hip->vm_export = dlsym(hip->runtime, "hipMemExportToShareableHandle");
   hip->vm_properties = dlsym(hip->runtime, "hipMemGetAllocationPropertiesFromHandle");
   hip->vm_granularity = dlsym(hip->runtime, "hipMemGetAllocationGranularity");
   hip->vm_reserve = dlsym(hip->runtime, "hipMemAddressReserve");
   hip->vm_address_free = dlsym(hip->runtime, "hipMemAddressFree");
   hip->vm_map = dlsym(hip->runtime, "hipMemMap");
   hip->vm_unmap = dlsym(hip->runtime, "hipMemUnmap");
   hip->vm_access = dlsym(hip->runtime, "hipMemSetAccess");
   hip->vm_release = dlsym(hip->runtime, "hipMemRelease");
   hip->range_handle = dlsym(hip->runtime, "hipMemGetHandleForAddressRange");
   IR_HIP_LOAD(hip->runtime, get_device, "hipGetDevice");
   IR_HIP_LOAD(hip->runtime, primary_retain, "hipDevicePrimaryCtxRetain");
   IR_HIP_LOAD(hip->runtime, hip->primary_release, "hipDevicePrimaryCtxRelease");
   IR_HIP_LOAD(hip->runtime, context_current, "hipCtxGetCurrent");
   IR_HIP_LOAD(hip->runtime, get_name, "hipDeviceGetName");
   IR_HIP_LOAD(hip->runtime, stream_create, "hipStreamCreateWithFlags");
   IR_HIP_LOAD(hip->runtime, stream_create_priority, "hipStreamCreateWithPriority");
   IR_HIP_LOAD(hip->runtime, priority_range, "hipDeviceGetStreamPriorityRange");
   IR_HIP_LOAD(hip->runtime, hip->module_load, "hipModuleLoadData");
   IR_HIP_LOAD(hip->runtime, hip->module_function, "hipModuleGetFunction");
   IR_HIP_LOAD(hip->runtime, hip->module_function_count, "hipModuleGetFunctionCount");
   IR_HIP_LOAD(hip->runtime, hip->function_attribute, "hipFuncGetAttribute");
   IR_HIP_LOAD(hip->runtime, get_attribute, "hipDeviceGetAttribute");
   *(void **)(&hip->module_occupancy) =
      dlsym(hip->runtime, "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor");

   hip->private_owner = ordinal >= 0;
   if ((ordinal >= 0 && !ir_hip_ok(hip, hip->set_device(ordinal), "hipSetDevice(create)")) ||
       !ir_hip_ok(hip, get_device(&hip->device), "hipGetDevice") ||
       !ir_hip_ok(hip, get_name(device_name, sizeof(device_name), hip->device),
                  "hipDeviceGetName"))
      goto fail;
   int threads = 0, cus = 0;
   if (!ir_hip_ok(hip, get_attribute(&threads, IR_HIP_MAX_THREADS_PER_CU, hip->device),
                  "hipDeviceGetAttribute(max threads per CU)") ||
       !ir_hip_ok(hip, get_attribute(&cus, IR_HIP_CU_COUNT, hip->device),
                  "hipDeviceGetAttribute(CU count)") || threads < 64 || cus <= 0)
      goto fail;
   hip->compute_units = cus;
   int block_threads = 0, block_shared = 0;
   /* HIP attributes 56/74 are max threads per block / shared bytes per block,
    * also used by ir_hip_get_device_info. Missing limits disable bin fusion. */
   if (!get_attribute(&block_threads, 56, hip->device) && block_threads > 0)
      hip->block_threads = block_threads;
   if (!get_attribute(&block_shared, 74, hip->device) && block_shared > 0)
      hip->block_shared_bytes = block_shared;
   hip->scratch_lanes = (uint64_t)64 * (threads / 64) * cus;
   void *current = NULL;
   if (!ir_hip_ok(hip, context_current(&current), "hipCtxGetCurrent") ||
       !ir_hip_ok(hip, primary_retain(&hip->primary_context, hip->device), "hipDevicePrimaryCtxRetain"))
      goto fail;
   if (!hip->primary_context || (current && current != hip->primary_context)) {
      hip->preserve_current = true;
      mesa_loge("a non-primary HIP context cannot share the submission owner\n");
      goto fail;
   }
   simple_mtx_lock(&ir_hip_registry_mutex);
   for (struct ir_hip *owner = ir_hip_registry; owner; owner = owner->registry_next) {
      if (!hip->private_owner && !owner->private_owner &&
          owner->runtime_id == hip->runtime_id && owner->device == hip->device &&
          owner->primary_context == hip->primary_context) {
         if (owner->quarantined || ir_hip_device_reset(owner)) {
            simple_mtx_unlock(&ir_hip_registry_mutex);
            ir_hip_release(hip);
            simple_mtx_unlock(&ir_hip_init_mutex);
            return NULL;
         }
         ir_hip_reference(owner);
         simple_mtx_unlock(&ir_hip_registry_mutex);
         ir_hip_release(hip);
         simple_mtx_unlock(&ir_hip_init_mutex);
         return owner;
      }
   }
   simple_mtx_unlock(&ir_hip_registry_mutex);
   struct ir_kfd_device selected;
   if (!ir_hip_kfd_device(hip, &selected) ||
       !ir_target_query(&hip->target, hip->runtime, hip->device) ||
       !ir_target_admitted(&hip->target, selected.vendor_id, selected.gfx_target_version)) {
      mesa_loge("bridge requires a verified supported AMD GPU, got %s\n",
              device_name);
      goto fail;
   }

   snprintf(hip->architecture_option, sizeof(hip->architecture_option),
            "--gpu-architecture=%s", hip->target.id);
   snprintf(hip->wave_size_option, sizeof(hip->wave_size_option),
            "-DIR_WAVE_SIZE=%u", hip->target.wave_size);
   if (!ir_hip_compiler_paths(hip))
      goto fail;

   /*
    * The clear module is owned by hip itself, so take it out of the
    * ir_hip_module wrapper and drop the reference the wrapper held.
    */
   module = ir_hip_compile(hip, ir_hip_clear_source, &error);
   if (!module) {
      mesa_loge("clear compilation failed: %s\n",
              error ? error : "unknown error");
      free(error);
      goto fail;
   }
   hip->module = module->module;
   free(module);
   atomic_fetch_sub(&hip->refs, 1);

   if (!ir_hip_ok(hip, hip->module_function(&hip->clear_batch, hip->module,
                                       "ir_clear_batch"),
                  "hipModuleGetFunction(clear batch)") ||
       !ir_hip_ok(hip, hip->module_function(&hip->clear_cameras, hip->module, "ir_clear_cameras"), "clear cameras") ||
       !ir_hip_ok(hip, hip->module_function(&hip->status_batch, hip->module, "ir_status_batch"), "status batch") ||
       !ir_hip_ok(hip, hip->module_function(&hip->stencil_blit, hip->module,
                                       "ir_blit_stencil"),
                  "hipModuleGetFunction(stencil blit)"))
      goto fail;
   if (ordinal >= 0) {
      int least, greatest;
      if (!ir_hip_ok(hip, priority_range(&least, &greatest), "hipDeviceGetStreamPriorityRange") ||
          !ir_hip_ok(hip, stream_create_priority(&hip->stream, IR_HIP_STREAM_NON_BLOCKING,
                     priority >= 0.5f ? greatest : least), "hipStreamCreateWithPriority"))
         goto fail;
   } else if (!ir_hip_ok(hip, stream_create(&hip->stream, IR_HIP_STREAM_NON_BLOCKING),
                         "hipStreamCreateWithFlags")) {
      goto fail;
   }
   struct ir_hip_properties properties = {
      .type = 1, .handles = 1, .location = {1, hip->device},
   };
   if (hip->device_uuid && hip->vm_import && hip->vm_export &&
       hip->vm_properties && hip->vm_granularity && hip->vm_reserve &&
       hip->vm_address_free && hip->vm_map && hip->vm_unmap &&
       hip->vm_access && hip->vm_release &&
       ir_hip_ok(hip, hip->device_uuid(hip->uuid, hip->device), "hipDeviceGetUuid"))
      ir_hip_ok(hip, hip->vm_granularity(&hip->vm_grain, &properties, 0), "hipMemGetAllocationGranularity");
   ir_hip_init_timestamp(hip);
   simple_mtx_lock(&ir_hip_registry_mutex);
   hip->registry_next = ir_hip_registry;
   hip->registered = true;
   ir_hip_registry = hip;
   simple_mtx_unlock(&ir_hip_registry_mutex);
   simple_mtx_unlock(&ir_hip_init_mutex);
   return hip;

fail:
   {
      const char *dl_error = dlerror();

      mesa_loge("HIP initialization failed%s%s\n",
              dl_error ? ": " : "", dl_error ? dl_error : "");
   }
   ir_hip_release(hip);
   simple_mtx_unlock(&ir_hip_init_mutex);
   return NULL;
}

struct ir_hip *
ir_hip_create(void)
{
   return ir_hip_create_internal(-1, 0.0f);
}

struct ir_hip *
ir_hip_create_device_priority(int ordinal, float priority)
{
   if (ordinal < 0)
      return NULL;
   void *runtime = ir_hip_open_runtime();
   if (!runtime)
      return NULL;
   int (*get_current)(void **) = dlsym(runtime, "hipCtxGetCurrent");
   int (*set_current)(void *) = dlsym(runtime, "hipCtxSetCurrent");
   void *current = NULL;
   struct ir_hip *hip = NULL;
   if (get_current && set_current && !get_current(&current)) {
      hip = ir_hip_create_internal(ordinal, priority);
      if (set_current(current)) {
         ir_hip_destroy(hip);
         hip = NULL;
      }
   }
   dlclose(runtime);
   return hip;
}

static simple_mtx_t ir_rtc_mutex = SIMPLE_MTX_INITIALIZER;
/* Compile helpers are serialized without holding the render submission lock. */


struct ir_compile_response { uint64_t status, code_size, log_size; };
extern char **environ;
#ifndef IR_COMPILER_PATH
#error "Meson must define the installed compiler helper path"
#endif
static bool
ir_compile_io(int fd, void *data, size_t size, bool writing, int64_t deadline, const atomic_bool *cancel)
{
   char *p = data;
   while (size) {
      if (cancel && atomic_load(cancel)) return false;
      int64_t left = deadline - os_time_get_nano() / 1000000;
      if (left <= 0) return false;
      struct pollfd pollfd = {.fd = fd, .events = writing ? POLLOUT : POLLIN};
      int ready = poll(&pollfd, 1, cancel ? MIN2(left, 10) : (int)left);
      if (ready < 0 && errno == EINTR) continue;
      if (!ready && cancel) continue;
      if (ready <= 0) return false;
      ssize_t n = writing ? send(fd, p, size, MSG_NOSIGNAL | MSG_DONTWAIT) : recv(fd, p, size, MSG_DONTWAIT);
      if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
      if (n <= 0) return false;
      p += n; size -= n;
   }
   return true;
}
static bool
ir_compile_child(struct ir_hip *hip, const char *source, char **code, size_t *bytes, char **log, bool low_priority, const atomic_bool *cancel)
{
   int input[2] = {-1,-1}, output[2] = {-1,-1};
   posix_spawn_file_actions_t actions;
   pid_t pid = -1; int status = 0; bool ok = false;
   int64_t deadline = os_time_get_nano() / 1000000 + 120000;
   uint64_t size = strlen(source);
   if (!size || size > 64u * 1024u * 1024u ||
       socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, input) ||
       socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, output)) goto out;
   if (posix_spawn_file_actions_init(&actions)) goto out;
   /* Fixed child descriptors are duplicated through high-numbered temporary
    * descriptors so collisions with existing parent sockets cannot matter. */
   int read_fd = fcntl(input[1], F_DUPFD_CLOEXEC, 10);
   int write_fd = fcntl(output[1], F_DUPFD_CLOEXEC, 10);
   if (read_fd < 0 || write_fd < 0) {
      if (read_fd >= 0) close(read_fd);
      if (write_fd >= 0) close(write_fd);
      posix_spawn_file_actions_destroy(&actions); goto out;
   }
   if (posix_spawn_file_actions_adddup2(&actions, read_fd, 3) ||
       posix_spawn_file_actions_adddup2(&actions, write_fd, 4) ||
       posix_spawn_file_actions_addclosefrom_np(&actions, 5)) {
      posix_spawn_file_actions_destroy(&actions); close(read_fd); close(write_fd);
      goto out;
   }
   char parent[32];
   snprintf(parent, sizeof(parent), "%ld", (long)getpid());
   char *argv[] = {hip->compiler_path, hip->rtc_path, hip->device_lib_option, hip->comgr_path, parent, low_priority ? "idle" : "normal", hip->architecture_option, hip->wave_size_option, NULL};
   /* A compiler child must not inherit application interposers or render DSOs. */
   unsigned env_count = 0;
   while (environ[env_count]) env_count++;
   char **env = calloc(env_count + 1, sizeof(*env));
   int spawned = ENOMEM;
   if (env) {
      unsigned n = 0;
      for (unsigned i = 0; i < env_count; i++)
         if (strncmp(environ[i], "LD_PRELOAD=", 11) && strncmp(environ[i], "LD_AUDIT=", 9))
            env[n++] = environ[i];
      spawned = posix_spawn(&pid, argv[0], &actions, NULL, argv, env);
      free(env);
   }
   posix_spawn_file_actions_destroy(&actions); close(read_fd); close(write_fd);
   if (spawned) { pid = -1; goto out; }
   close(input[1]); input[1] = -1; close(output[1]); output[1] = -1;

   if (!ir_compile_io(input[0], &size, sizeof(size), true, deadline, cancel) ||
       !ir_compile_io(input[0], (void *)source, size, true, deadline, cancel)) goto wait;
   shutdown(input[0], SHUT_WR);
   struct ir_compile_response response;
   if (!ir_compile_io(output[0], &response, sizeof(response), false, deadline, cancel) ||
       response.code_size > 256u * 1024u * 1024u || response.log_size > 16u * 1024u * 1024u) goto wait;
   if (response.code_size) { *code = malloc(response.code_size); if (!*code || !ir_compile_io(output[0], *code, response.code_size, false, deadline, cancel)) goto wait; }
   if (response.log_size) { *log = calloc(response.log_size + 1, 1); if (!*log || !ir_compile_io(output[0], *log, response.log_size, false, deadline, cancel)) goto wait; }
   *bytes = response.code_size; ok = !response.status && *bytes;
wait:
   close(input[0]); input[0] = -1; close(output[0]); output[0] = -1;
   for (;;) {
      pid_t done = waitpid(pid, &status, WNOHANG);
      if (done == pid) break;
      if (done < 0 && errno != EINTR) { ok = false; break; }
      if (!ok || (cancel && atomic_load(cancel)) || os_time_get_nano() / 1000000 >= deadline) {
         ok = false;
         kill(pid, SIGKILL);
         while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
         break;
      }
      /* Bounded wait; deadline also covers a helper that hangs after reply. */
      poll(NULL, 0, 5);
   }
   if (!WIFEXITED(status) || WEXITSTATUS(status)) ok = false;
out:
   for (unsigned i = 0; i < 2; i++) { if (input[i] >= 0) close(input[i]); if (output[i] >= 0) close(output[i]); }
   return ok;
}

/* Only driver-emitted boolean IR_* flags affect kernel presence. Other
 * preprocessor conditions select helpers/attributes, not entry points. Leave
 * those arms visible and let the strict module count catch unsupported cases.
 */
static int
ir_hip_source_flag(const char *source, const char *name, size_t len)
{
   if (len < 3 || strncmp(name, "IR_", 3))
      return -1;
   const char *line = source;
   while ((line = strstr(line, "#define"))) {
      const char *p = line + strlen("#define");
      line = p;
      if (*p != ' ' && *p != '\t')
         continue;
      while (*p == ' ' || *p == '\t') p++;
      if (strncmp(p, name, len) || (p[len] != ' ' && p[len] != '\t'))
         continue;
      p += len;
      while (*p == ' ' || *p == '\t') p++;
      if ((*p == '0' || *p == '1') &&
          (!p[1] || isspace((unsigned char)p[1])))
         return *p - '0';
   }
   return -1;
}

/* All modules come from driver-generated source: each exported kernel has a
 * __global__ declaration returning void. Inspect once at load (including cache
 * hits), before pipeline creation returns, not on the per-launch hot path.
 * Count-check the walk so a new declaration spelling cannot under-reserve.
 */
static bool
ir_hip_module_scratch(struct ir_hip *hip, void *module, const char *source)
{
   unsigned expected = 0, found = 0;
   uint64_t scratch = 0;
   if (!ir_hip_ok(hip, hip->module_function_count(&expected, module),
                  "hipModuleGetFunctionCount(scratch)"))
      goto fail;
   bool debug = ir_debug(IR_DEBUG_COMPILE);
   struct {
      bool parent;
      int flag;
   } arms[64];
   unsigned depth = 0;
   bool enabled = true;
   const char *line = source, *decl = source;
   while ((decl = strstr(decl, "__global__"))) {
      /* Consume directives in source order, including nesting inside disabled
       * arms. A known flag selects its #if/#else arm; unknown conditions keep
       * both arms visible (none currently contain conditional kernels).
       */
      while (line && line <= decl) {
         const char *p = line;
         line = strchr(line, '\n');
         if (line) line++;
         while (*p == ' ' || *p == '\t') p++;
         if (*p++ != '#')
            continue;
         while (*p == ' ' || *p == '\t') p++;
         const char *directive = p;
         while (isalpha((unsigned char)*p)) p++;
         size_t n = p - directive;
         while (*p == ' ' || *p == '\t') p++;
         if ((n == 2 && !strncmp(directive, "if", n)) ||
             (n == 5 && !strncmp(directive, "ifdef", n)) ||
             (n == 6 && !strncmp(directive, "ifndef", n))) {
            if (depth == ARRAY_SIZE(arms))
               goto fail;
            const char *name = p;
            while (isalnum((unsigned char)*p) || *p == '_') p++;
            size_t len = p - name;
            while (*p == ' ' || *p == '\t') p++;
            int flag = n == 2 && (!*p || *p == '\n') ?
                       ir_hip_source_flag(source, name, len) : -1;
            arms[depth].parent = enabled;
            arms[depth++].flag = flag;
            enabled &= flag != 0;
         } else if (n == 4 && !strncmp(directive, "else", n)) {
            if (!depth)
               goto fail;
            enabled = arms[depth - 1].parent && arms[depth - 1].flag != 1;
         } else if (n == 4 && !strncmp(directive, "elif", n)) {
            /* No kernel guards use #elif. Do not silently miscount if a
             * boolean guard grows an expression this walk cannot evaluate.
             */
            if (!depth || arms[depth - 1].flag >= 0)
               goto fail;
         } else if (n == 5 && !strncmp(directive, "endif", n)) {
            if (!depth)
               goto fail;
            enabled = arms[--depth].parent;
         }
      }
      if (!enabled) {
         decl += strlen("__global__");
         continue;
      }
      const char *name = strstr(decl + strlen("__global__"), "void");
      if (!name)
         goto fail;
      name += strlen("void");
      while (isspace((unsigned char)*name)) name++;
      size_t len = 0;
      while (isalnum((unsigned char)name[len]) || name[len] == '_') len++;
      char entry[256];
      if (!len || len >= sizeof(entry))
         goto fail;
      memcpy(entry, name, len);
      entry[len] = 0;
      decl = name + len;
      while (isspace((unsigned char)*decl)) decl++;
      if (*decl != '(')
         goto fail;
      void *function = NULL;
      int local = 0;
      if (!ir_hip_ok(hip, hip->module_function(&function, module, entry),
                     "hipModuleGetFunction(scratch)") ||
          !ir_hip_ok(hip, hip->function_attribute(&local, IR_HIP_FUNC_LOCAL_SIZE_BYTES, function),
                     "hipFuncGetAttribute(local size)") || local < 0)
         goto fail;
      scratch = MAX2(scratch, (uint64_t)local * hip->scratch_lanes);
      found++;
      if (debug)
         mesa_logi("scratch: %s local=%d scratch=%" PRIu64 "\n",
                 entry, local, (uint64_t)local * hip->scratch_lanes);
   }
   if (found != expected)
      goto fail;
   simple_mtx_lock(&ir_hip_registry_mutex);
   hip->max_kernel_scratch = MAX2(hip->max_kernel_scratch, scratch);
   simple_mtx_unlock(&ir_hip_registry_mutex);
   return true;
fail:
   mesa_loge("scratch metadata admission failed (kernels %u/%u)\n",
           found, expected);
   assert(!"scratch metadata admission failed");
   return false;
}

/* Mesa's ac_msgpack API is writer-only. This reader keeps borrowed spans and
 * validates even ignored values; bounded recursion also rejects hostile nesting.
 */
struct ir_msgpack {
   const uint8_t *p;
   size_t left;
};

struct ir_msgpack_value {
   enum { IR_MP_OTHER, IR_MP_STRING, IR_MP_UINT, IR_MP_MAP, IR_MP_ARRAY } type;
   const uint8_t *data;
   uint64_t size;
   struct ir_msgpack children;
};

static bool
ir_msgpack_take(struct ir_msgpack *m, size_t n, const uint8_t **p)
{
   if (n > m->left)
      return false;
   *p = m->p;
   m->p += n;
   m->left -= n;
   return true;
}

static bool
ir_msgpack_number(struct ir_msgpack *m, unsigned n, uint64_t *value)
{
   const uint8_t *p;
   if (!ir_msgpack_take(m, n, &p))
      return false;
   *value = 0;
   for (unsigned i = 0; i < n; i++)
      *value = (*value << 8) | p[i];
   return true;
}

static bool
ir_msgpack_read(struct ir_msgpack *m, struct ir_msgpack_value *v, unsigned depth)
{
   const uint8_t *p;
   uint64_t n = 0;
   unsigned length_bytes = 0, extra = 0;
   bool signed_int = false;
   memset(v, 0, sizeof(*v));
   if (depth > 64 || !ir_msgpack_take(m, 1, &p))
      return false;
   uint8_t tag = *p;
   if (tag <= 0x7f) {
      v->type = IR_MP_UINT;
      v->size = tag;
      return true;
   }
   if (tag >= 0xe0)
      return true; /* Negative fixint cannot be a spill count. */
   if ((tag & 0xf0) == 0x80) {
      v->type = IR_MP_MAP;
      n = tag & 15;
   } else if ((tag & 0xf0) == 0x90) {
      v->type = IR_MP_ARRAY;
      n = tag & 15;
   } else if ((tag & 0xe0) == 0xa0) {
      v->type = IR_MP_STRING;
      n = tag & 31;
   } else {
      switch (tag) {
      case 0xc0: case 0xc2: case 0xc3: return true;
      case 0xc4: case 0xc5: case 0xc6: length_bytes = 1u << (tag - 0xc4); break;
      case 0xc7: case 0xc8: case 0xc9:
         length_bytes = 1u << (tag - 0xc7); extra = 1; break;
      case 0xca: n = 4; break;
      case 0xcb: n = 8; break;
      case 0xcc: case 0xcd: case 0xce: case 0xcf:
      case 0xd0: case 0xd1: case 0xd2: case 0xd3:
         signed_int = tag >= 0xd0;
         if (!ir_msgpack_number(m, 1u << ((tag - 0xcc) & 3), &n))
            return false;
         if (!signed_int || !(n >> ((8u << ((tag - 0xcc) & 3)) - 1))) {
            v->type = IR_MP_UINT;
            v->size = n;
         }
         return true;
      case 0xd4: case 0xd5: case 0xd6: case 0xd7: case 0xd8:
         n = 1u << (tag - 0xd4); extra = 1; break;
      case 0xd9: case 0xda: case 0xdb:
         v->type = IR_MP_STRING; length_bytes = 1u << (tag - 0xd9); break;
      case 0xdc: case 0xdd:
         v->type = IR_MP_ARRAY; length_bytes = 2u << (tag - 0xdc); break;
      case 0xde: case 0xdf:
         v->type = IR_MP_MAP; length_bytes = 2u << (tag - 0xde); break;
      default: return false; /* Reserved 0xc1. */
      }
   }
   if (length_bytes && !ir_msgpack_number(m, length_bytes, &n))
      return false;
   v->size = n;
   if (v->type == IR_MP_MAP || v->type == IR_MP_ARRAY) {
      uint64_t count = n * (v->type == IR_MP_MAP ? 2 : 1);
      if (count > m->left)
         return false;
      v->children = *m;
      for (uint64_t i = 0; i < count; i++) {
         struct ir_msgpack_value ignored;
         if (!ir_msgpack_read(m, &ignored, depth + 1))
            return false;
      }
      v->children.left -= m->left;
      return true;
   }
   if (n > SIZE_MAX - extra || !ir_msgpack_take(m, (size_t)n + extra, &p))
      return false;
   v->data = p;
   return true;
}

static bool
ir_msgpack_key(const struct ir_msgpack_value *v, const char *key)
{
   return v->type == IR_MP_STRING && v->size == strlen(key) &&
          !memcmp(v->data, key, v->size);
}

static int
ir_hip_metadata_vgpr_spills(const uint8_t *data, size_t bytes, const char *kernel)
{
   struct ir_msgpack m = {data, bytes};
   struct ir_msgpack_value root, key, value;
   if (!ir_msgpack_read(&m, &root, 0) || m.left || root.type != IR_MP_MAP)
      return -1;
   int result = -1;
   m = root.children;
   for (uint64_t i = 0; i < root.size; i++) {
      if (!ir_msgpack_read(&m, &key, 0) || !ir_msgpack_read(&m, &value, 0))
         return -1;
      if (!ir_msgpack_key(&key, "amdhsa.kernels"))
         continue;
      if (value.type != IR_MP_ARRAY)
         return -1;
      struct ir_msgpack kernels = value.children;
      for (uint64_t j = 0; j < value.size; j++) {
         struct ir_msgpack_value entry;
         if (!ir_msgpack_read(&kernels, &entry, 0) || entry.type != IR_MP_MAP)
            return -1;
         struct ir_msgpack fields = entry.children;
         bool matches = false;
         int spills = -1;
         for (uint64_t k = 0; k < entry.size; k++) {
            struct ir_msgpack_value field, val;
            if (!ir_msgpack_read(&fields, &field, 0) ||
                !ir_msgpack_read(&fields, &val, 0))
               return -1;
            if (ir_msgpack_key(&field, ".name"))
               matches = ir_msgpack_key(&val, kernel);
            else if (ir_msgpack_key(&field, ".vgpr_spill_count"))
               spills = val.type == IR_MP_UINT && val.size <= INT_MAX ? (int)val.size : -1;
         }
         if (matches)
            result = spills;
      }
   }
   return result;
}

/* Read ELF structures with memcpy: code objects need not be host-aligned.
 * CDNA code objects are ELF64 little-endian; metadata lives in SHT_NOTE.
 */
static int
ir_hip_code_vgpr_spills(const void *code, size_t bytes, const char *kernel)
{
   Elf64_Ehdr eh;
   if (!code || !kernel || bytes < sizeof(eh))
      return -1;
   memcpy(&eh, code, sizeof(eh));
   if (memcmp(eh.e_ident, ELFMAG, SELFMAG) || eh.e_ident[EI_CLASS] != ELFCLASS64 ||
       eh.e_ident[EI_DATA] != ELFDATA2LSB || eh.e_ident[EI_VERSION] != EV_CURRENT ||
       le16toh(eh.e_machine) != EM_AMDGPU || le16toh(eh.e_shentsize) != sizeof(Elf64_Shdr))
      return -1;
   uint64_t offset = le64toh(eh.e_shoff);
   unsigned count = le16toh(eh.e_shnum);
   if (!count || offset > bytes || count > (bytes - offset) / sizeof(Elf64_Shdr))
      return -1;
   int result = -1;
   for (unsigned i = 0; i < count; i++) {
      Elf64_Shdr sh;
      memcpy(&sh, (const uint8_t *)code + offset + i * sizeof(sh), sizeof(sh));
      if (le32toh(sh.sh_type) != SHT_NOTE)
         continue;
      uint64_t start = le64toh(sh.sh_offset), size = le64toh(sh.sh_size);
      if (start > bytes || size > bytes - start)
         return -1;
      struct ir_msgpack notes = {(const uint8_t *)code + start, size};
      while (notes.left) {
         const uint8_t *p, *name, *desc;
         Elf64_Nhdr nh;
         if (!ir_msgpack_take(&notes, sizeof(nh), &p))
            return -1;
         memcpy(&nh, p, sizeof(nh));
         uint64_t namesz = le32toh(nh.n_namesz), descsz = le32toh(nh.n_descsz);
         if (!ir_msgpack_take(&notes, (namesz + 3) & ~UINT64_C(3), &name) ||
             !ir_msgpack_take(&notes, (descsz + 3) & ~UINT64_C(3), &desc))
            return -1;
         if (le32toh(nh.n_type) == 32 && namesz == 7 && !memcmp(name, "AMDGPU", 7)) {
            int spills = ir_hip_metadata_vgpr_spills(desc, descsz, kernel);
            if (spills < 0)
               return -1;
            result = spills;
         }
      }
   }
   return result;
}

/* INSTINCT_MODULE_DUMP=<dir>: also write each loaded code object to
 * <dir>/<blake3 of the module source>.co, next to the .hip of the same name,
 * so profiler PC offsets resolve against the exact ISA. */
static void
ir_hip_dump_code(const char *source, const void *code, size_t bytes)
{
   const char *dir = getenv("INSTINCT_MODULE_DUMP");
   if (!dir || !dir[0] || !code || !bytes)
      return;
   unsigned char digest[BLAKE3_OUT_LEN];
   char hex[BLAKE3_HEX_LEN], path[PATH_MAX];
   _mesa_blake3_compute(source, strlen(source), digest);
   _mesa_blake3_format(hex, digest);
   FILE *f = snprintf(path, sizeof(path), "%s/%s.co", dir, hex) < (int)sizeof(path) ?
             fopen(path, "wx") : NULL;
   if (f) {
      fwrite(code, 1, bytes, f);
      fclose(f);
   }
}

/* Retry spills well beyond what costs occupancy: Genesis has zero, while the
 * big SAPIEN raster has 750 under the two-wave cap. */
static struct ir_hip_module *
ir_hip_compile_serialized(struct ir_hip *hip, const char *source, char **error, bool low_priority, const atomic_bool *cancel)
{
   const char *options[] = {IR_HIPRTC_OPTIONS(hip ? hip->architecture_option : NULL,
                                            hip ? hip->wave_size_option : NULL,
                                            hip ? hip->device_lib_option : NULL)};
   unsigned num_options = hip ? IR_HIPRTC_OPTION_COUNT(hip->device_lib_option) : 0;
   struct ir_hip_module *module = NULL;
   char *code = NULL, *log = NULL;
   cache_key key;
   size_t bytes = 0;

   if (error)
      *error = NULL;
   if (!source || (cancel && atomic_load(cancel)) || !ir_hip_select_device(hip))
      return NULL;

   const char *module_source = source;
   char *target_source = NULL;
   if (asprintf(&target_source, "#define IR_TARGET_RASTER_WAVES %u\n%s",
                ir_target_waves_per_eu(&hip->target, IR_KERNEL_RASTER),
                source) < 0) return NULL;
   source = target_source;
   module = calloc(1, sizeof(*module));
   if (!module)
      goto fail;

   if (hip->cache) {
      blake3_hasher hash;
      _mesa_blake3_init(&hash);
      _mesa_blake3_update(&hash, source, strlen(source) + 1);
      for (unsigned i = 0; i < num_options; i++)
         _mesa_blake3_update(&hash, options[i], strlen(options[i]) + 1);
      _mesa_blake3_final(&hash, key);
      disk_cache_compute_key(hip->cache, key, sizeof(key), key);
      code = disk_cache_get(hip->cache, key, &bytes);
      if (code) {
         if (bytes && ir_hip_ok(hip, hip->module_load(&module->module, code), "hipModuleLoadData(cache)"))
            goto loaded;
         free(code);
         code = NULL;
      }
      /* Remove corrupt entries too: get returns NULL for a checksum failure. */
      disk_cache_remove(hip->cache, key);
   }

   /* Children are isolated processes; only runtime loading is serialized. */
   simple_mtx_unlock(&ir_rtc_mutex);
   bool compiled = ir_compile_child(hip, source, &code, &bytes, &log, low_priority, cancel);
   simple_mtx_lock(&ir_rtc_mutex);
   if (!compiled || (cancel && atomic_load(cancel)))
      goto fail;
   if (strstr(source, "ir_raster_kernel(") &&
       !strstr(source, "#define IR_RASTER_UNCAPPED") &&
       ir_hip_code_vgpr_spills(code, bytes, "ir_raster_kernel") >
          (int)ir_target_tuning(&hip->target, IR_KERNEL_RASTER)->spill_retry_threshold) {
      static const char prefix[] = "#define IR_RASTER_UNCAPPED 1\n";
      size_t len = strlen(source);
      char *uncapped = len <= SIZE_MAX - sizeof(prefix) ? malloc(sizeof(prefix) + len) : NULL;
      char *retry_code = NULL, *retry_log = NULL;
      size_t retry_bytes = 0;
      bool retried = false;
      if (uncapped) {
         memcpy(uncapped, prefix, sizeof(prefix) - 1);
         memcpy(uncapped + sizeof(prefix) - 1, source, len + 1);
         simple_mtx_unlock(&ir_rtc_mutex);
         retried = ir_compile_child(hip, uncapped, &retry_code, &retry_bytes,
                                    &retry_log, low_priority, cancel);
         simple_mtx_lock(&ir_rtc_mutex);
         free(uncapped);
      }
      if (retried) {
         free(code);
         code = retry_code;
         bytes = retry_bytes;
      } else {
         free(retry_code);
         if (!cancel || !atomic_load(cancel))
            mesa_logw("uncapped raster retry failed; keeping capped object: %s\n",
                    retry_log ? retry_log : "out of memory");
      }
      free(retry_log);
   }
   if ((cancel && atomic_load(cancel)) ||
       !ir_hip_ok(hip, hip->module_load(&module->module, code), "hipModuleLoadData"))
      goto fail;
   /* Selection is deterministic in the source and compiler. Cache the chosen
    * object under the original key so warm loads need neither compile nor retry.
    */
   if (hip->cache) disk_cache_put(hip->cache, key, code, bytes, NULL);
loaded:
   ir_hip_dump_code(module_source, code, bytes);
   /* The uncapping prefix adds no kernels: the original __global__ list still
    * matches the loaded object, including a warm-cache uncapped object. */
   if (!ir_hip_module_scratch(hip, module->module, source)) {
      ir_hip_ok(hip, hip->module_unload(module->module), "hipModuleUnload(scratch admission)");
      goto fail;
   }
   free(target_source);
   free(code);
   free(log);
   module->hip = hip;
   atomic_init(&module->refs, 1);
   atomic_fetch_add(&hip->refs, 1);
   return module;

fail:
   free(target_source);
   free(code);
   free(module);
   if (!log)
      log = strdup("HIP module compilation or loading failed");
   if (!cancel || !atomic_load(cancel))
      mesa_loge("%s\n", log ? log : "out of memory compiling module");
   if (error)
      *error = log;
   else
      free(log);
   return NULL;
}

/* Keep helper launches and cache loading serialized, independently of the
 * render submission lock; asynchronous shader queues remain enabled. */
struct ir_hip_module *
ir_hip_compile_priority(struct ir_hip *hip, const char *source, char **error, bool low_priority, const atomic_bool *cancel)
{
   simple_mtx_lock(&ir_rtc_mutex);
   struct ir_hip_module *module = ir_hip_compile_serialized(hip, source, error, low_priority, cancel);
   simple_mtx_unlock(&ir_rtc_mutex);
   return module;
}

struct ir_hip_module *
ir_hip_compile(struct ir_hip *hip, const char *source, char **error)
{
   return ir_hip_compile_priority(hip, source, error, false, NULL);
}

void
ir_hip_module_reference(struct ir_hip_module *module)
{
   atomic_fetch_add(&module->refs, 1);
}

/* Only use after every command using the module has completed. */
void
ir_hip_module_destroy_complete(struct ir_hip_module *module)
{
   if (!module || atomic_fetch_sub(&module->refs, 1) != 1)
      return;
   if (ir_hip_select_device(module->hip))
      ir_hip_ok(module->hip, module->hip->module_unload(module->module), "hipModuleUnload");
   ir_hip_release(module->hip);
   free(module);
}

bool
ir_hip_kernel_admitted(struct ir_hip_module *module, const char *name,
                       unsigned block_threads, unsigned shared_bytes)
{
   if (!module || !name || !block_threads || block_threads > INT_MAX ||
       !ir_hip_select_device(module->hip) || !module->hip->module_occupancy)
      return false;

   struct ir_hip *hip = module->hip;
   void *function = NULL;
   int blocks = 0;
   /* The metadata maximum alone does not account for the register resources
    * of the generic evaluator's callees. Zero occupancy means this block
    * cannot execute, not that a smaller logical workgroup may be substituted.
    */
   return ir_hip_ok(hip, hip->module_function(&function, module->module, name),
                    "hipModuleGetFunction(admission)") &&
          ir_hip_ok(hip, hip->module_occupancy(&blocks, function, block_threads,
                                              shared_bytes),
                    "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor") &&
          blocks > 0;
}

struct ir_hip_kernel *
ir_hip_kernel_create(struct ir_hip_module *module, const char *name)
{
   if (!module || !ir_hip_select_device(module->hip))
      return NULL;
   struct ir_hip_kernel *kernel = calloc(1, sizeof(*kernel));
   if (!kernel)
      return NULL;
   if (!ir_hip_ok(module->hip, module->hip->module_function(&kernel->function, module->module, name),
                  "hipModuleGetFunction(kernel)")) {
      free(kernel);
      return NULL;
   }
   kernel->module = module;
   ir_hip_module_reference(module);
   return kernel;
}

void
ir_hip_kernel_destroy(struct ir_hip_kernel *kernel)
{
   if (!kernel)
      return;
   ir_hip_module_destroy_complete(kernel->module);
   free(kernel);
}

bool
ir_hip_kernel_launch_on(struct ir_hip *hip, struct ir_hip_kernel *kernel,
                        const uint32_t grid[3], const uint32_t block[3],
                        uint32_t shared_bytes, void **args)
{
   if (!kernel || hip->primary_context != kernel->module->hip->primary_context ||
       !ir_hip_select_device(hip))
      return false;
   return ir_hip_ok(hip, hip->launch(kernel->function, grid[0], grid[1], grid[2],
                                    block[0], block[1], block[2], shared_bytes,
                                    hip->stream, args, NULL), "hipModuleLaunchKernel");
}

void
ir_hip_block_limits(struct ir_hip *hip, unsigned *threads, unsigned *shared_bytes)
{
   *threads = hip->block_threads;
   *shared_bytes = hip->block_shared_bytes;
}

struct ir_hip *
ir_hip_module_owner(struct ir_hip_module *module)
{
   return module->hip;
}

bool
ir_hip_launch(struct ir_hip_module *module, const char *name,
              unsigned grid_x, unsigned grid_y, unsigned grid_z,
              unsigned block_x, unsigned block_y, unsigned block_z,
              unsigned shared_bytes, void **args)
{
   struct ir_hip *hip;
   void *function = NULL;

   if (!module || !name || !ir_hip_select_device(module->hip))
      return false;

   hip = module->hip;
   return ir_hip_ok(hip, hip->module_function(&function, module->module, name),
                    "hipModuleGetFunction") &&
          ir_hip_ok(hip, hip->launch(function, grid_x, grid_y, grid_z, block_x,
                                block_y, block_z, shared_bytes, hip->stream,
                                args, NULL),
                    "hipModuleLaunchKernel");
}

bool
ir_hip_synchronize(struct ir_hip *hip)
{
   return ir_hip_select_device(hip) &&
          ir_hip_ok(hip, hip->sync(hip->stream), "hipStreamSynchronize");
}

static void ir_hip_drain_retired_memory(struct ir_hip *hip);

void
ir_hip_destroy(struct ir_hip *hip)
{
   if (!hip)
      return;
   if (ir_hip_synchronize(hip))
      ir_hip_drain_retired_memory(hip);
   ir_hip_release(hip);
}

void *
ir_hip_alloc(struct ir_hip *hip, size_t bytes)
{
   void *ptr = NULL;
#ifndef NDEBUG
   /* Assertion builds only: cap live device bytes to test allocation failure. */
   const char *limit = getenv("INSTINCT_DEBUG_ALLOC_LIMIT");
   if (limit && atomic_load(&hip->debug_alloc_bytes) + bytes > strtoull(limit, NULL, 0))
      return NULL;
#endif
   if (!bytes || !ir_hip_select_device(hip))
      return NULL;
   size_t capacity;
   unsigned bucket = ir_hip_cache_class(bytes, &capacity);
#ifndef NDEBUG
   /* Keep assertion-build failure injection exact; cached backing must not
    * change the meaning of INSTINCT_DEBUG_ALLOC_LIMIT. */
   if (limit) {
      bucket = IR_HIP_CACHE_BUCKETS;
      capacity = bytes;
   }
#endif
   ptr = ir_hip_cache_take(hip, bucket, false);
   if (!ptr) {
      if (!ir_hip_ok(hip, hip->mem_alloc(&ptr, capacity), "hipMalloc")) {
         if (ir_hip_device_reset(hip) || !ir_hip_cache_evict(hip) ||
             !ir_hip_ok(hip, hip->mem_alloc(&ptr, capacity), "hipMalloc(retry)"))
            return NULL;
      }
      ir_hip_cache_track(hip, ptr, bucket, false);
   }
#ifndef NDEBUG
   size_t allocated = bytes;
   hip->mem_size(ptr, &allocated);
   atomic_fetch_add(&hip->debug_alloc_bytes, allocated);
#endif
   return ptr;
}

static void
ir_hip_retire_allocation(struct ir_hip *hip, void *ptr, bool host)
{
   if (!ptr)
      return;
   struct ir_retired_allocation *allocation = malloc(sizeof(*allocation));
   if (!allocation) {
      /* The failed queue must not observe reclaimed/reused storage even when
       * bookkeeping allocation itself fails. Process teardown still owns ptr. */
      mesa_logw("retaining faulted allocation without metadata\n");
      return;
   }
   allocation->address = ptr;
   allocation->host = host;
   simple_mtx_lock(&hip->retired_mutex);
   allocation->next = hip->retired;
   hip->retired = allocation;
   simple_mtx_unlock(&hip->retired_mutex);
}

void
ir_hip_free(struct ir_hip *hip, void *ptr)
{
   if (!ptr)
      return;
   if (!ir_hip_synchronize(hip)) {
      ir_hip_retire_allocation(hip, ptr, false);
      return;
   }
#ifndef NDEBUG
   size_t allocated = 0;
   hip->mem_size(ptr, &allocated);
#endif
   if (ir_hip_cache_put(hip, ptr, false)) {
#ifndef NDEBUG
      atomic_fetch_sub(&hip->debug_alloc_bytes, allocated);
#endif
      return;
   }
   if (!ir_hip_ok(hip, hip->mem_free(ptr), "hipFree"))
      ir_hip_retire_allocation(hip, ptr, false);
#ifndef NDEBUG
   else
      atomic_fetch_sub(&hip->debug_alloc_bytes, allocated);
#endif
}

static bool
ir_hip_copy(struct ir_hip *hip, void *dst, const void *src, size_t bytes,
            int kind)
{
   return ir_hip_select_device(hip) &&
          ir_hip_ok(hip, hip->copy(dst, src, bytes, kind, hip->stream),
                    "hipMemcpyAsync") &&
          ir_hip_synchronize(hip);
}

/* The caller retains pinned host storage until stream completion. */
bool
ir_hip_copy_h2d_async(struct ir_hip *hip, void *dst, const void *src, size_t bytes)
{
   return ir_hip_select_device(hip) &&
          ir_hip_ok(hip, hip->copy(dst, src, bytes, IR_HIP_MEMCPY_H2D, hip->stream),
                    "hipMemcpyAsync");
}

bool
ir_hip_copy_d2h_async(struct ir_hip *hip, void *dst, const void *src, size_t bytes)
{
   return ir_hip_select_device(hip) &&
          ir_hip_ok(hip, hip->copy(dst, src, bytes, IR_HIP_MEMCPY_D2H, hip->stream),
                    "hipMemcpyAsync");
}

bool
ir_hip_copy_h2d(struct ir_hip *hip, void *dst, const void *src, size_t bytes)
{
   return ir_hip_copy(hip, dst, src, bytes, IR_HIP_MEMCPY_H2D);
}

bool
ir_hip_copy_d2h(struct ir_hip *hip, void *dst, const void *src, size_t bytes)
{
   return ir_hip_copy(hip, dst, src, bytes, IR_HIP_MEMCPY_D2H);
}

bool
ir_hip_prepare_transfers(struct ir_hip *hip)
{
   if (hip->transfer_module)
      return true;
   char *error = NULL;
   struct ir_hip_module *module = ir_hip_compile(hip, ir_hip_transfer_source, &error);
   if (!module) {
      mesa_loge("transfer compilation failed: %s\n", error ? error : "out of memory");
      free(error);
      return false;
   }
   void *copy = NULL, *fill = NULL, *wait = NULL;
   if (!ir_hip_ok(hip, hip->module_function(&hip->copy_batch, module->module, "ir_copy_buffer_batch"), "hipModuleGetFunction(copy_batch)") ||
       !ir_hip_ok(hip, hip->module_function(&copy, module->module, "ir_copy_buffer"), "hipModuleGetFunction(copy)") ||
       !ir_hip_ok(hip, hip->module_function(&hip->copy_rows, module->module, "ir_copy_rows"), "hipModuleGetFunction(copy_rows)") ||
       !ir_hip_ok(hip, hip->module_function(&hip->copy_elements_rows, module->module, "ir_copy_elements_rows"), "hipModuleGetFunction(copy_elements_rows)") ||
       !ir_hip_ok(hip, hip->module_function(&hip->copy_elements, module->module, "ir_copy_elements"), "hipModuleGetFunction(copy_elements)") ||
       !ir_hip_ok(hip, hip->module_function(&fill, module->module, "ir_fill_buffer"), "hipModuleGetFunction(fill)") ||
       !ir_hip_ok(hip, hip->module_function(&wait, module->module, "ir_wait_value"), "hipModuleGetFunction(wait)") ||
       !ir_hip_ok(hip, hip->module_function(&hip->query_timestamp, module->module, "ir_query_timestamp"), "hipModuleGetFunction(query_timestamp)") ||
       !ir_hip_ok(hip, hip->module_function(&hip->query_copy, module->module, "ir_query_copy"), "hipModuleGetFunction(query_copy)") ||
       !ir_hip_ok(hip, hip->module_function(&hip->query_add_dispatch, module->module, "ir_query_add_dispatch"), "hipModuleGetFunction(query_add_dispatch)")) {
      ir_hip_module_destroy_complete(module);
      return false;
   }
   hip->transfer_module = module->module;
   hip->copy_buffer = copy;
   hip->fill_buffer = fill;
   hip->wait_value = wait;
   free(module);
   atomic_fetch_sub(&hip->refs, 1);
   return true;
}

bool
ir_hip_timestamp_write(struct ir_hip *hip, uint64_t address)
{
   if (!ir_hip_select_device(hip))
      return false;
   if (!ir_hip_prepare_transfers(hip))
      return false;
   void *args[] = {&address};
   return ir_hip_ok(hip, hip->launch(hip->query_timestamp, 1, 1, 1, 1, 1, 1, 0,
                                    hip->stream, args, NULL), "hipModuleLaunchKernel(query_timestamp)");
}

bool
ir_hip_query_copy(struct ir_hip *hip, uint64_t src, uint64_t dst, uint32_t count,
                   uint32_t stride, uint32_t flags, uint32_t source_stride,
                   uint32_t value_offset, uint32_t second_offset, uint32_t availability_offset,
                   uint32_t value_count)
{
   if (!count)
      return true;
   if (!ir_hip_select_device(hip))
      return false;
   if (!ir_hip_prepare_transfers(hip))
      return false;
   source_stride = source_stride ? source_stride : 16;
   availability_offset = availability_offset ? availability_offset : 8;
   void *args[] = {&src, &dst, &count, &stride, &flags, &source_stride,
                  &value_offset, &second_offset, &availability_offset, &value_count};
   return ir_hip_ok(hip, hip->launch(hip->query_copy, MIN2(DIV_ROUND_UP(count, 256), 65535), 1, 1,
                                    256, 1, 1, 0, hip->stream, args, NULL), "hipModuleLaunchKernel(query_copy)");
}

bool
ir_hip_query_add_dispatch(struct ir_hip *hip, uint64_t counter, uint64_t indirect,
                          uint32_t invocations, const uint32_t grid[3])
{
   if (!ir_hip_select_device(hip) || !ir_hip_prepare_transfers(hip))
      return false;
   uint32_t x = grid[0], y = grid[1], z = grid[2];
   void *args[] = {&counter, &indirect, &invocations, &x, &y, &z};
   return ir_hip_ok(hip, hip->launch(hip->query_add_dispatch, 1, 1, 1,
                      1, 1, 1, 0, hip->stream, args, NULL), "query dispatch count");
}

static struct ir_texture
ir_blit_texture(const struct ir_image_view *view, bool srgb, bool is_3d)
{
   return (struct ir_texture){
      .levels[0] = {.address = view->address, .width = view->width, .height = view->height,
                    .depth = view->layers, .stride = view->row_stride, .layer_stride = view->layer_stride},
      .layers = view->layers, .dimension = is_3d ? 3 : 2,
      .sample_count = view->samples, .format = view->format,
      .bytes = view->element_bytes, .srgb = srgb, .swizzle = {0, 1, 2, 3},
   };
}

static bool
ir_hip_prepare_blit(struct ir_hip *hip, bool bc)
{
   if (!ir_hip_select_device(hip))
      return false;
   if (!hip->blit_module[bc]) {
      const char *parts[] = {ir_state_header, ir_raster_header, ir_texture_header,
                             ir_format_source, bc ? "#define IR_ENABLE_BC 1\n" : "",
                             bc ? ir_bptc_source : "", bc ? ir_bc_source : "", ir_texture_source,
                             ir_blit_header, ir_blit_source};
      size_t size = 1;
      for (unsigned i = 0; i < ARRAY_SIZE(parts); i++)
         size += strlen(parts[i]);
      char *source = calloc(size, 1);
      if (!source) {
         mesa_loge("prepare_blit: source allocation failed\n");
         return false;
      }
      for (unsigned i = 0; i < ARRAY_SIZE(parts); i++)
         strcat(source, parts[i]);
      char *error = NULL;
      struct ir_hip_module *module = ir_hip_compile(hip, source, &error);
      free(source);
      if (!module) {
         mesa_loge("blit compilation failed: %s\n", error ? error : "out of memory");
         free(error);
         return false;
      }
      if (!ir_hip_ok(hip, hip->module_function(&hip->blit_kernel[bc], module->module, "ir_blit_image"), "hipModuleGetFunction(blit)") ||
          !ir_hip_ok(hip, hip->module_function(&hip->resolve_kernel[bc], module->module, "ir_resolve_image"), "hipModuleGetFunction(resolve)")) {
         ir_hip_module_destroy_complete(module);
         return false;
      }
      hip->blit_module[bc] = module->module;
      free(module);
      atomic_fetch_sub(&hip->refs, 1);
   }
   return true;
}

bool
ir_hip_blit_image(struct ir_hip *hip, const struct ir_cmd_blit *blit)
{
   bool bc = blit->src.format & IR_FORMAT_BC;
   if (!ir_hip_prepare_blit(hip, bc))
      return false;
   struct ir_blit_params params = {
      .src = ir_blit_texture(&blit->src, blit->src_srgb, blit->src_3d),
      .dst = ir_blit_texture(&blit->dst, false, blit->dst_3d),
      .src_layer = blit->src_layer, .dst_layer = blit->dst_layer,
      .layer_count = blit->layer_count, .linear = blit->linear, .dst_srgb = blit->dst_srgb,
   };
   for (unsigned c = 0; c < 4; c++)
      params.src.swizzle[c] = blit->src_swizzle[c];
   memcpy(params.dst_swizzle, blit->dst_swizzle, sizeof(params.dst_swizzle));
   memcpy(params.src_offset, blit->src_offset, sizeof(params.src_offset));
   memcpy(params.dst_offset, blit->dst_offset, sizeof(params.dst_offset));
   uint64_t pixels = blit->layer_count;
   for (unsigned c = 0; c < 3; c++)
      pixels *= abs(blit->dst_offset[1][c] - blit->dst_offset[0][c]);
   if (!pixels)
      return true;
   void *args[] = {&params};
   unsigned blocks = MIN2(DIV_ROUND_UP(pixels, 256), 65535);
   return ir_hip_ok(hip, hip->launch(hip->blit_kernel[bc], blocks, 1, 1, 256, 1, 1, 0,
                                    hip->stream, args, NULL), "hipModuleLaunchKernel(blit)");
}

bool
ir_hip_resolve_image(struct ir_hip *hip, const struct ir_cmd_resolve *resolve)
{
   if (!ir_hip_prepare_blit(hip, false))
      return false;
   const struct ir_image_copy *r = &resolve->region;
   struct ir_resolve_params params = {
      .src = ir_blit_texture(&r->src, resolve->srgb, false),
      .dst = ir_blit_texture(&r->dst, false, false),
      .mode = resolve->mode, .aspects = resolve->aspects, .srgb = resolve->srgb,
   };
   memcpy(params.src_offset, r->src_offset, sizeof(params.src_offset));
   memcpy(params.dst_offset, r->dst_offset, sizeof(params.dst_offset));
   memcpy(params.extent, r->extent, sizeof(params.extent));
   uint64_t pixels = (uint64_t)r->extent[0] * r->extent[1] * r->extent[2];
   if (!pixels)
      return true;
   void *args[] = {&params};
   unsigned blocks = MIN2(DIV_ROUND_UP(pixels, 256), 65535);
   return ir_hip_ok(hip, hip->launch(hip->resolve_kernel[0], blocks, 1, 1, 256, 1, 1, 0,
                                    hip->stream, args, NULL), "hipModuleLaunchKernel(resolve)");
}

static bool
ir_hip_copy_d2d_async(struct ir_hip *hip, void *dst, const void *src, size_t bytes);

bool
ir_hip_copy_buffer(struct ir_hip *hip, uint64_t dst, uint64_t src, uint64_t bytes)
{
   if (!bytes)
      return true;
   /* Host submission latency dominates below this size. */
   const uint64_t hip_copy_min_bytes = 1u << 24;
   if (bytes >= hip_copy_min_bytes && !((dst | src | bytes) & 15))
      return ir_hip_copy_d2d_async(hip, (void *)(uintptr_t)dst, (const void *)(uintptr_t)src, bytes);
   if (!ir_hip_select_device(hip))
      return false;
   if (!ir_hip_prepare_transfers(hip))
      return false;
   unsigned blocks = MIN2((bytes - 1) / (256 * 16) + 1, 4096);
   void *args[] = {&dst, &src, &bytes};
   return ir_hip_ok(hip, hip->launch(hip->copy_buffer, blocks, 1, 1, 256, 1, 1, 0,
                                    hip->stream, args, NULL), "hipModuleLaunchKernel(copy)");
}

bool
ir_hip_copy_batch(struct ir_hip *hip, void *records, unsigned count, uint64_t bytes)
{
   if (!count || !bytes)
      return true;
   if (!ir_hip_select_device(hip) || !ir_hip_prepare_transfers(hip))
      return false;
   unsigned blocks = MIN2((bytes - 1) / (256 * 16) + 1, 4096);
   void *args[] = {&records};
   return ir_hip_ok(hip, hip->launch(hip->copy_batch, blocks, 1, count, 256, 1, 1, 0,
                                    hip->stream, args, NULL), "copy buffer batch");
}

bool
ir_hip_copy_elements(struct ir_hip *hip, const struct ir_copy *copy)
{
   if (!copy->size)
      return true;
   if (!ir_hip_select_device(hip))
      return false;
   if (!ir_hip_prepare_transfers(hip))
      return false;
   uint64_t src = copy->src, dst = copy->dst, count = copy->size;
   unsigned bytes = copy->element_bytes, src_stride = copy->src_stride;
   unsigned dst_stride = copy->dst_stride, mask = copy->byte_mask;
   unsigned blocks = MIN2((count - 1) / 256 + 1, 4096);
   void *args[] = {&dst, &src, &count, &bytes, &src_stride, &dst_stride, &mask};
   return ir_hip_ok(hip, hip->launch(hip->copy_elements, blocks, 1, 1, 256, 1, 1, 0,
                                    hip->stream, args, NULL), "hipModuleLaunchKernel(copy_elements)");
}

bool
ir_hip_copy_rows(struct ir_hip *hip, const struct ir_copy *copy)
{
   if (!copy->size)
      return true;
   uint64_t row_count = (uint64_t)copy->rows * copy->layers;
   if (row_count == 1)
      return copy->element_bytes ? ir_hip_copy_elements(hip, copy) :
         ir_hip_copy_buffer(hip, copy->dst, copy->src, copy->size);
   if (!copy->element_bytes &&
       copy->src_row_stride == copy->size && copy->dst_row_stride == copy->size &&
       copy->src_layer_stride == (uint64_t)copy->rows * copy->size &&
       copy->dst_layer_stride == (uint64_t)copy->rows * copy->size)
      return ir_hip_copy_buffer(hip, copy->dst, copy->src, row_count * copy->size);
   if (!row_count) {
      mesa_loge("copy_rows: zero row count (rows=%u, layers=%u)\n",
              copy->rows, copy->layers);
      return false;
   }
   if (!ir_hip_select_device(hip))
      return false;
   if (!ir_hip_prepare_transfers(hip))
      return false;
   uint64_t src = copy->src, dst = copy->dst, count = copy->size;
   uint64_t src_row = copy->src_row_stride, dst_row = copy->dst_row_stride;
   uint64_t src_layer = copy->src_layer_stride, dst_layer = copy->dst_layer_stride;
   unsigned rows = copy->rows;
   unsigned bytes = copy->element_bytes, src_stride = copy->src_stride;
   unsigned dst_stride = copy->dst_stride, mask = copy->byte_mask;
   /* Select x coverage for the narrowest possible row alignment. Each y block
    * owns a row, including short rows; both dimensions use grid-stride loops.
    */
   unsigned unit = 1;
   if (!bytes) {
      uint64_t alignment = src | dst | count | src_row | dst_row | src_layer | dst_layer;
      unit = !(alignment & 15) ? 16 : !(alignment & 3) ? 4 : 1;
   }
   unsigned blocks = MIN2((count / unit - 1) / 256 + 1, 4096);
   unsigned row_blocks = MIN2(row_count, 65535);
   void *args[] = {&dst, &src, &count, &rows, &row_count,
                  &src_row, &dst_row, &src_layer, &dst_layer,
                  &bytes, &src_stride, &dst_stride, &mask};
   return ir_hip_ok(hip, hip->launch(bytes ? hip->copy_elements_rows : hip->copy_rows,
                                    blocks, row_blocks, 1, 256, 1, 1, 0,
                                    hip->stream, args, NULL), "hipModuleLaunchKernel(copy_rows)");
}

bool
ir_hip_fill_buffer(struct ir_hip *hip, uint64_t dst, uint32_t value, uint64_t bytes)
{
   if (!bytes)
      return true;
   if ((dst | bytes) & 3) {
      mesa_loge("fill_buffer: unaligned dst/size (dst=0x%" PRIx64 ", bytes=%" PRIu64 ")\n",
              dst, bytes);
      return false;
   }
   if (!ir_hip_select_device(hip))
      return false;
   if (!ir_hip_prepare_transfers(hip))
      return false;
   uint64_t words = bytes / 4;
   unsigned blocks = MIN2((words - 1) / (256 * 4) + 1, 4096);
   void *args[] = {&dst, &value, &words};
   return ir_hip_ok(hip, hip->launch(hip->fill_buffer, blocks, 1, 1, 256, 1, 1, 0,
                                    hip->stream, args, NULL), "hipModuleLaunchKernel(fill)");
}

bool
ir_hip_wait_value(struct ir_hip *hip, uint64_t address, uint64_t value, uint32_t bits)
{
   if (bits != 32 && bits != 64) {
      mesa_loge("wait_value: invalid bits (bits=%u)\n", bits);
      return false;
   }
   if (address % (bits / 8)) {
      mesa_loge("wait_value: unaligned address (address=0x%" PRIx64 ", bits=%u)\n",
              address, bits);
      return false;
   }
   if (!ir_hip_select_device(hip))
      return false;
   if (!ir_hip_prepare_transfers(hip))
      return false;
   void *args[] = {&address, &value, &bits};
   return ir_hip_ok(hip, hip->launch(hip->wait_value, 1, 1, 1, 1, 1, 1, 0,
                                    hip->stream, args, NULL), "hipModuleLaunchKernel(wait)");
}

static bool
ir_hip_copy_d2d_async(struct ir_hip *hip, void *dst, const void *src,
                      size_t bytes)
{
   if (!ir_hip_select_device(hip))
      return false;
   return ir_hip_ok(hip, hip->copy(dst, src, bytes, IR_HIP_MEMCPY_D2D, hip->stream),
                    "hipMemcpyAsync(D2D)");
}

void *
ir_hip_alloc_pinned(struct ir_hip *hip, size_t bytes)
{
   void *ptr = NULL;

   if (!bytes || !ir_hip_select_device(hip))
      return NULL;
   size_t capacity;
   unsigned bucket = ir_hip_cache_class(bytes, &capacity);
   ptr = ir_hip_cache_take(hip, bucket, true);
   if (!ptr) {
      if (!ir_hip_ok(hip, hip->host_alloc(&ptr, capacity, 0), "hipHostMalloc")) {
         if (ir_hip_device_reset(hip) || !ir_hip_cache_evict(hip) ||
             !ir_hip_ok(hip, hip->host_alloc(&ptr, capacity, 0), "hipHostMalloc(retry)"))
            return NULL;
      }
      ir_hip_cache_track(hip, ptr, bucket, true);
   }
   return ptr;
}

/* Fine-grained shared storage, not a pinned mirror requiring copies. Explicit
 * coherence overrides HIP_HOST_COHERENT=0. Use the device alias returned by HIP;
 * unified addressing does not require the two virtual addresses to be equal.
 */
void *
ir_hip_alloc_coherent(struct ir_hip *hip, size_t bytes, void **device)
{
   void *host = NULL;
   *device = NULL;
   if (!bytes || !hip->host_device_pointer || !ir_hip_select_device(hip))
      return NULL;
   if (!ir_hip_ok(hip, hip->host_alloc(&host, bytes,
                                     IR_HIP_HOST_MAPPED | IR_HIP_HOST_COHERENT),
                  "hipHostMalloc(coherent)")) {
      if (ir_hip_device_reset(hip) || !ir_hip_cache_evict(hip) ||
          !ir_hip_ok(hip, hip->host_alloc(&host, bytes,
                                         IR_HIP_HOST_MAPPED | IR_HIP_HOST_COHERENT),
                     "hipHostMalloc(coherent retry)"))
         return NULL;
   }
   if (!ir_hip_ok(hip, hip->host_device_pointer(device, host, 0),
                  "hipHostGetDevicePointer(coherent)")) {
      ir_hip_free_pinned_complete(hip, host);
      *device = NULL;
      return NULL;
   }
   return host;
}

void
ir_hip_free_pinned_complete(struct ir_hip *hip, void *ptr)
{
   if (!ptr)
      return;
   if (!ir_hip_select_device(hip)) {
      ir_hip_retire_allocation(hip, ptr, true);
      return;
   }
   if (ir_hip_cache_put(hip, ptr, true))
      return;
   if (!ir_hip_ok(hip, hip->host_free(ptr), "hipHostFree"))
      ir_hip_retire_allocation(hip, ptr, true);
}

void
ir_hip_free_pinned(struct ir_hip *hip, void *ptr)
{
   if (!ptr)
      return;
   if (ir_hip_synchronize(hip))
      ir_hip_free_pinned_complete(hip, ptr);
   else
      ir_hip_retire_allocation(hip, ptr, true);
}

static bool
ir_hip_copy2d(struct ir_hip *hip, void *dst, size_t dst_pitch,
              const void *src, size_t src_pitch, size_t width_bytes,
              size_t height, int kind)
{
   if (!width_bytes || !height)
      return true;

   if (!dst || !src || width_bytes > dst_pitch || width_bytes > src_pitch)
      return false;

   /* Reject (height - 1) * pitch + width_bytes overflowing size_t. */
   if (height > 1) {
      size_t limit = (SIZE_MAX - width_bytes) / (height - 1);

      if (dst_pitch > limit || src_pitch > limit)
         return false;
   }

   return ir_hip_select_device(hip) &&
          ir_hip_ok(hip, hip->copy2d(dst, dst_pitch, src, src_pitch, width_bytes,
                                height, kind, hip->stream),
                    "hipMemcpy2DAsync");
}

bool
ir_hip_copy2d_h2d_async(struct ir_hip *hip, void *dst, size_t dst_pitch,
                  const void *src, size_t src_pitch, size_t width_bytes,
                  size_t height)
{
   return ir_hip_copy2d(hip, dst, dst_pitch, src, src_pitch, width_bytes,
                        height, IR_HIP_MEMCPY_H2D);
}

bool
ir_hip_copy2d_d2h_async(struct ir_hip *hip, void *dst, size_t dst_pitch,
                  const void *src, size_t src_pitch, size_t width_bytes,
                  size_t height)
{
   return ir_hip_copy2d(hip, dst, dst_pitch, src, src_pitch, width_bytes,
                        height, IR_HIP_MEMCPY_D2H);
}

bool
ir_hip_copy2d_d2d_async(struct ir_hip *hip, void *dst, size_t dst_pitch,
                  const void *src, size_t src_pitch, size_t width_bytes,
                  size_t height)
{
   if (!width_bytes || !height)
      return true;
   /* Retain the existing 1D transfer for complete contiguous slices. */
   if (dst_pitch == width_bytes && src_pitch == width_bytes) {
      if (height > SIZE_MAX / width_bytes)
         return false;
      return ir_hip_copy_d2d_async(hip, dst, src, width_bytes * height);
   }
   return ir_hip_copy2d(hip, dst, dst_pitch, src, src_pitch, width_bytes,
                        height, IR_HIP_MEMCPY_D2D);
}

static bool
ir_hip_clear_layout(struct ir_hip_clear_record *res, uint64_t *end)
{
   uint64_t row_bytes = (uint64_t)res->width * res->element_bytes * res->sample_count;
   uint64_t last_row, last_layer;

   if (row_bytes > res->row_stride ||
       res->row_stride > UINT64_MAX / res->height ||
       res->row_stride * res->height > res->layer_stride)
      return false;
   last_row = (res->height - 1) * res->row_stride + row_bytes;
   if (res->depth > 1 &&
       res->layer_stride > (UINT64_MAX - last_row) / (res->depth - 1))
      return false;
   last_layer = (res->depth - 1) * res->layer_stride + last_row;
   if (last_layer > UINTPTR_MAX - res->dst ||
       (uint64_t)res->width * res->height > UINT64_MAX / res->depth)
      return false;
   *end = res->dst + last_layer;
   res->pixels = (uint64_t)res->width * res->height * res->depth;
   if (res->pixels > UINT64_MAX / res->sample_count)
      return false;
   res->pixels *= res->sample_count;
   return true;
}

bool
ir_hip_pack_clears(const struct ir_hip_clear_cmd *commands, unsigned count,
                   struct ir_hip_clear_record *records,
                   struct ir_hip_clear_batch *batch)
{
   unsigned resources = 0, active = 0;
   uint64_t pixels = 0;
   if (!count || !commands || !records || SIZE_MAX / count < 2 * sizeof(*records))
      return false;
   memset(records, 0, (size_t)count * 2 * sizeof(*records));
   struct ir_hip_clear_record *cmds = records + count;
   for (unsigned i = 0; i < count; i++) {
      const struct ir_hip_clear_cmd *src = &commands[i];
      struct ir_hip_clear_record *res, *cmd;
      unsigned r;

      if (!src->width || !src->height || !src->depth)
         continue;
      if (!src->dst || !src->element_bytes || src->element_bytes > IR_HIP_MAX_ELEMENT_BYTES ||
          (src->sample_count != 1 && src->sample_count != 2 &&
           src->sample_count != 4 && src->sample_count != 8) ||
          src->width > UINT_MAX - src->x ||
          src->height > UINT_MAX - src->y ||
          src->depth > UINT_MAX - src->z)
         return false;
      for (r = 0; r < resources; r++) {
         if (records[r].dst == (uintptr_t)src->dst)
            break;
      }
      res = &records[r];
      if (r == resources) {
         res->dst = (uintptr_t)src->dst;
         res->row_stride = src->row_stride;
         res->layer_stride = src->layer_stride;
         res->element_bytes = src->element_bytes;
         res->sample_count = src->sample_count;
         resources++;
      } else if (res->row_stride != src->row_stride ||
                 res->layer_stride != src->layer_stride ||
                 res->element_bytes != src->element_bytes ||
                 res->sample_count != src->sample_count) {
         return false;
      }
      if (res->width < src->x + src->width)
         res->width = src->x + src->width;
      if (res->height < src->y + src->height)
         res->height = src->y + src->height;
      if (res->depth < src->z + src->depth)
         res->depth = src->z + src->depth;
      cmd = &cmds[active++];
      cmd->resource = r;
      cmd->x = src->x;
      cmd->y = src->y;
      cmd->z = src->z;
      cmd->width = src->width;
      cmd->height = src->height;
      cmd->depth = src->depth;
      memcpy(cmd->value, src->value, sizeof(cmd->value));
      memcpy(cmd->mask, src->mask, sizeof(cmd->mask));
   }

   for (unsigned i = 0; i < resources; i++) {
      uint64_t end;

      if (!ir_hip_clear_layout(&records[i], &end) ||
          records[i].pixels > UINT64_MAX - pixels)
         return false;
      /* Different base pointers may still alias the same allocation. */
      for (unsigned j = 0; j < i; j++) {
         uint64_t other_end;

         if (!ir_hip_clear_layout(&records[j], &other_end) ||
             (records[i].dst < other_end && records[j].dst < end))
            return false;
      }
      records[i].first = pixels;
      pixels += records[i].pixels;
   }
   memmove(records + resources, cmds, active * sizeof(*cmds));
   *batch = (struct ir_hip_clear_batch){resources, active, pixels, 0};

   /* Reuse the already format-converted command bytes, in API order. Only
    * packed, complete extents can be written linearly without touching gaps.
    * Rectangles and non-power-of-two elements retain the ordered pixel path.
    */
   uint64_t vectors = 0;
   bool packed = resources && resources <= 65535;
   for (unsigned r = 0; r < resources && packed; r++) {
      struct ir_hip_clear_record *res = &records[r];
      unsigned bytes = res->element_bytes;
      uint64_t row = (uint64_t)res->width * bytes * res->sample_count;
      packed = !(res->dst & 15) && !(bytes & (bytes - 1)) &&
               res->row_stride == row &&
               res->layer_stride == row * res->height &&
               !(res->pixels & (16 / bytes - 1));
      for (unsigned j = 0; j < active && packed; j++) {
         const struct ir_hip_clear_record *cmd = &records[resources + j];
         if (cmd->resource != r)
            continue;
         packed = !cmd->x && !cmd->y && !cmd->z &&
                  cmd->width == res->width && cmd->height == res->height &&
                  cmd->depth == res->depth;
         for (unsigned b = 0; b < bytes && packed; b++) {
            res->value[b] = (res->value[b] & ~cmd->mask[b]) |
                            (cmd->value[b] & cmd->mask[b]);
            res->mask[b] |= cmd->mask[b];
         }
      }
      if (!packed)
         break;
      for (unsigned b = bytes; b < 16; b++) {
         res->value[b] = res->value[b % bytes];
         res->mask[b] = res->mask[b % bytes];
      }
      uint64_t n = res->pixels / (16 / bytes);
      if (vectors < n)
         vectors = n;
   }
   if (packed) {
      for (unsigned r = 0; r < resources; r++)
         records[r].first = records[r].pixels / (16 / records[r].element_bytes);
      uint64_t groups = vectors / IR_HIP_CLEAR_BLOCK_SIZE +
                        (vectors % IR_HIP_CLEAR_BLOCK_SIZE != 0);
      batch->vector_blocks = MIN2(groups, IR_HIP_CLEAR_MAX_BLOCKS);
   }
   return true;
}

bool
ir_hip_clear_batch(struct ir_hip *hip, void *records,
                   const struct ir_hip_clear_batch *batch)
{
   if (!batch->pixels)
      return true;
   unsigned resources = batch->resources, commands = batch->commands;
   uint64_t pixels = batch->pixels;
   uint64_t groups = pixels / IR_HIP_CLEAR_BLOCK_SIZE +
                     (pixels % IR_HIP_CLEAR_BLOCK_SIZE != 0);
   unsigned blocks = groups > IR_HIP_CLEAR_MAX_BLOCKS ? IR_HIP_CLEAR_MAX_BLOCKS : groups;
   unsigned vectorized = batch->vector_blocks != 0;
   if (vectorized)
      blocks = batch->vector_blocks;
   void *args[] = {&records, &resources, &commands, &pixels, &vectorized};
   return ir_hip_select_device(hip) &&
          ir_hip_ok(hip, hip->launch(hip->clear_batch, blocks,
                                vectorized ? resources : 1, 1,
                                IR_HIP_CLEAR_BLOCK_SIZE, 1, 1, 0, hip->stream,
                                args, NULL), "hipModuleLaunchKernel(clear batch)");
}

bool
ir_hip_clear_cameras(struct ir_hip *hip, const struct ir_hip_clear_cameras *batch,
                     unsigned count, unsigned blocks, unsigned resources)
{
   void *args[] = {(void *)batch};
   return !blocks || (ir_hip_select_device(hip) &&
          ir_hip_ok(hip, hip->launch(hip->clear_cameras, blocks, resources, count,
                        IR_HIP_CLEAR_BLOCK_SIZE, 1, 1, 0, hip->stream, args, NULL), "clear cameras"));
}

bool
ir_hip_status_batch(struct ir_hip *hip, const struct ir_hip_status_batch *batch, unsigned count)
{
   void *args[] = {(void *)batch, &count};
   return ir_hip_select_device(hip) &&
          ir_hip_ok(hip, hip->launch(hip->status_batch, 1, 1, 1, 1, 1, 1, 0,
                                    hip->stream, args, NULL), "status batch");
}

bool
ir_hip_blit_stencil(struct ir_hip *hip, const struct ir_hip_stencil_blit *blit)
{
   _Static_assert(sizeof(*blit) == 128, "stencil blit ABI");
   uint64_t pixels = (uint64_t)blit->width * blit->height * blit->depth * blit->dst_samples;
   if (!pixels)
      return true;
   uint64_t groups = DIV_ROUND_UP(pixels, IR_HIP_CLEAR_BLOCK_SIZE);
   unsigned blocks = MIN2(groups, IR_HIP_CLEAR_MAX_BLOCKS);
   void *args[] = {(void *)blit};
   return ir_hip_select_device(hip) &&
          ir_hip_ok(hip, hip->launch(hip->stencil_blit, blocks, 1, 1,
                                IR_HIP_CLEAR_BLOCK_SIZE, 1, 1, 0, hip->stream,
                                args, NULL), "hipModuleLaunchKernel(stencil blit)");
}

static struct ir_hip_event *
ir_hip_event_record_flags(struct ir_hip *hip, unsigned flags)
{
   struct ir_hip_event *event;

   if (!ir_hip_select_device(hip))
      return NULL;

   event = calloc(1, sizeof(*event));
   if (!event)
      return NULL;

   if (!ir_hip_ok(hip, hip->event_create(&event->event,
                                    flags),
                  "hipEventCreateWithFlags")) {
      free(event);
      return NULL;
   }
   if (!ir_hip_ok(hip, hip->event_record(event->event, hip->stream),
                  "hipEventRecord")) {
      ir_hip_ok(hip, hip->event_destroy(event->event), "hipEventDestroy");
      free(event);
      return NULL;
   }

   atomic_init(&event->refs, 1);
   event->hip = hip;
   atomic_fetch_add(&hip->refs, 1);
   return event;
}

struct ir_hip_event *
ir_hip_event_record(struct ir_hip *hip)
{
   return ir_hip_event_record_flags(hip, IR_HIP_EVENT_DISABLE_TIMING);
}

struct ir_hip_event *
ir_hip_event_record_timed(struct ir_hip *hip)
{
   return ir_hip_event_record_flags(hip, 0);
}

bool
ir_hip_event_elapsed(struct ir_hip_event *start, struct ir_hip_event *end,
                      uint64_t *nanoseconds)
{
   float milliseconds;
   if (!start || !end || start->hip != end->hip ||
       !ir_hip_select_device(start->hip) ||
       !ir_hip_ok(start->hip, start->hip->event_elapsed(&milliseconds, start->event, end->event),
                  "hipEventElapsedTime"))
      return false;
   *nanoseconds = (uint64_t)((double)milliseconds * 1000000.0);
   return true;
}

bool
ir_hip_event_device_reset(struct ir_hip_event *event)
{
   return event && ir_hip_device_reset(event->hip);
}

bool
ir_hip_event_ready(struct ir_hip_event *event)
{
   int status;

   if (event && ir_hip_device_reset(event->hip))
      return false;
   if (!event || !ir_hip_select_device(event->hip))
      return false;

   status = event->hip->event_query(event->event);
   if (status == IR_HIP_ERROR_NOT_READY)
      return false;
   return ir_hip_ok(event->hip, status, "hipEventQuery");
}

bool
ir_hip_event_wait(struct ir_hip_event *event, uint64_t timeout_ns)
{
   uint64_t start;

   if (event && ir_hip_device_reset(event->hip))
      return false;
   if (!event || !ir_hip_select_device(event->hip))
      return false;

   if (timeout_ns == UINT64_MAX)
      return ir_hip_ok(event->hip, event->hip->event_sync(event->event),
                       "hipEventSynchronize");

   start = (uint64_t)os_time_get_nano();
   uint64_t backoff = 2000;
   for (;;) {
      int status = event->hip->event_query(event->event);
      uint64_t elapsed, delay;
      struct timespec wait;

      if (status != IR_HIP_ERROR_NOT_READY)
         return ir_hip_ok(event->hip, status, "hipEventQuery");

      elapsed = (uint64_t)os_time_get_nano() - start;
      if (elapsed >= timeout_ns)
         return false;

      /* Short waits (readbacks, small submissions) dominate interactive
       * frames, so a fixed sleep would add wake latency per fence. Poll
       * without sleeping at first, then back off exponentially. */
      if (elapsed < 200000) {
         sched_yield();
         continue;
      }
      delay = MIN2(MIN2(backoff, timeout_ns - elapsed), 100000);
      backoff = MIN2(backoff * 2, 100000);
      wait.tv_sec = 0;
      wait.tv_nsec = (long)delay;
      nanosleep(&wait, NULL);
   }
}

void
ir_hip_event_reference(struct ir_hip_event *event)
{
   if (event) atomic_fetch_add(&event->refs, 1);
}
bool
ir_hip_event_queue_wait(struct ir_hip *hip, struct ir_hip_event *event)
{
   /* Independent queues retain the same primary context, but own separate HIP
    * wrappers/streams. Event ordering is a context contract, not owner identity. */
   if (!event || !hip || hip->primary_context != event->hip->primary_context ||
       ir_hip_device_reset(event->hip) || !ir_hip_select_device(hip))
      return false;
   return ir_hip_ok(hip, hip->stream_wait_event(hip->stream, event->event, 0), "hipStreamWaitEvent");
}
void
ir_hip_event_destroy(struct ir_hip_event *event)
{
   if (!event || atomic_fetch_sub(&event->refs, 1) != 1)
      return;

   if (ir_hip_select_device(event->hip))
      ir_hip_ok(event->hip, event->hip->event_destroy(event->event), "hipEventDestroy");
   ir_hip_release(event->hip);
   free(event);
}

static bool ir_hip_memory_release_storage(struct ir_hip_memory *memory);
static void ir_hip_retire_memory(struct ir_hip_memory *memory);

#define IR_HIP_RANGE_HANDLE_DMA_BUF 1 /* hipMemRangeHandleTypeDmaBufFd */

static int
ir_hip_memory_export_dma_buf(struct ir_hip_memory *memory)
{
   int fd = -1;
   if (!ir_hip_ok(memory->hip, memory->hip->range_handle(&fd, memory->address, memory->size,
                                                         IR_HIP_RANGE_HANDLE_DMA_BUF, 0),
                  "hipMemGetHandleForAddressRange"))
      return -1;
   return fd;
}

/* Opt-in (INSTINCT_DEBUG=dmabufexport): exportable storage without HIP VMM.
 * ROCclr runs every hipMemMap on its null stream, whose lazy creation costs
 * the process one more hardware queue for its lifetime. The hardware
 * scheduler maps 24 user compute queues per gfx942 GPU and time-slices beyond
 * that, so with 3 queues per process more than 8 processes per GPU lose ~40 %
 * throughput; with 2 queues 12 fit (with HSA_ENABLE_SDMA=0, see
 * results/MP-SCALING.md). Not the default: with an even queue count per
 * process, dispatch-bound (raster) throughput drops up to ~23 % at 3-8
 * processes (rt ~1.5 %), consistent with the busy driver queues of all
 * processes landing on half of the compute pipes. A plain hipMalloc allocation exported as a dma-buf fd imports
 * through the same VMM fd contract (ir_hip_memory_import) and through
 * hipImportExternalMemory. Taken only when the exported fd covers exactly
 * this allocation; otherwise VMM is used. */
static bool
ir_hip_memory_create_plain(struct ir_hip_memory *memory)
{
   struct ir_hip *hip = memory->hip;
   if (!ir_debug(IR_DEBUG_DMABUF_EXPORT) || !hip->range_handle || !hip->mem_alloc || !hip->mem_free)
      return false;
   void *address = NULL;
   if (!ir_hip_ok(hip, hip->mem_alloc(&address, memory->size), "hipMalloc(exportable)"))
      return false;
   memory->address = address;
   struct stat st;
   int fd = ir_hip_memory_export_dma_buf(memory);
   bool exact = fd >= 0 && !fstat(fd, &st) && (uint64_t)st.st_size == memory->size;
   if (fd >= 0)
      close(fd);
   if (exact) {
      memory->plain = true;
      return true;
   }
   ir_hip_ok(hip, hip->mem_free(address), "hipFree(exportable)");
   memory->address = NULL;
   return false;
}

struct ir_hip_memory *
ir_hip_memory_create(struct ir_hip *hip, size_t size)
{
   if (!hip->vm_grain || !hip->vm_create || !size ||
       size > SIZE_MAX - (hip->vm_grain - 1) || !ir_hip_select_device(hip))
      return NULL;
   struct ir_hip_memory *memory = calloc(1, sizeof(*memory));
   if (!memory)
      return NULL;
   memory->hip = hip;
   memory->size = align64(size, hip->vm_grain);
   if (ir_hip_memory_create_plain(memory)) {
      ir_hip_reference(hip);
      return memory;
   }
   struct ir_hip_properties properties = {
      .type = 1, .handles = 1, .location = {1, hip->device},
   };
   struct ir_hip_access access = {{1, hip->device}, 3};
   if (ir_hip_ok(hip, hip->vm_create(&memory->handle, memory->size, &properties, 0), "hipMemCreate") &&
       ir_hip_ok(hip, hip->vm_reserve(&memory->address, memory->size, 0, NULL, 0), "hipMemAddressReserve") &&
       ir_hip_ok(hip, hip->vm_map(memory->address, memory->size, 0, memory->handle, 0), "hipMemMap")) {
      memory->mapped = true;
      if (ir_hip_ok(hip, hip->vm_access(memory->address, memory->size, &access, 1), "hipMemSetAccess")) {
         ir_hip_reference(hip);
         return memory;
      }
   }
   if (!ir_hip_memory_release_storage(memory)) {
      ir_hip_reference(hip);
      ir_hip_retire_memory(memory);
   } else {
      free(memory);
   }
   return NULL;
}

/* Import only the HIP VMM POSIX-fd contract; the caller retains the fd. */
struct ir_hip_memory *
ir_hip_memory_import(struct ir_hip *hip, int fd)
{
   struct stat st;
   struct ir_hip_properties properties;
   if (!hip->vm_grain || fstat(fd, &st) || st.st_size <= 0 ||
       (uint64_t)st.st_size > SIZE_MAX || st.st_size % hip->vm_grain ||
       !ir_hip_select_device(hip))
      return NULL;
   struct ir_hip_memory *memory = calloc(1, sizeof(*memory));
   if (!memory)
      return NULL;
   memory->hip = hip;
   memory->size = st.st_size;
   /* ROCm 7.1 changed POSIX-fd imports from address-of-int to integer-as-pointer.
    * HIP_VERSION encodes major*10000000 + minor*100000 + patch.
    * Select once from this runtime; never probe both pointer contracts.
    */
   int import_fd = fd;
   if (hip->runtime_version >= 70100000 && fd == 0) {
      /* The runtime rejects NULL before decoding an integer fd. */
      import_fd = fcntl(fd, F_DUPFD_CLOEXEC, 1);
      if (import_fd < 0)
         goto fail;
   }
   void *handle_arg = hip->runtime_version >= 70100000 ? (void *)(intptr_t)import_fd : &import_fd;
   int import_status = hip->vm_import(&memory->handle, handle_arg, 1);
   if (import_fd != fd)
      close(import_fd);
   if (!ir_hip_ok(hip, import_status, "hipMemImportFromShareableHandle"))
      goto fail;
   if (!ir_hip_ok(hip, hip->vm_properties(&properties, memory->handle), "hipMemGetAllocationPropertiesFromHandle") ||
       properties.type != 1 || properties.location.type != 1 ||
       properties.location.id != hip->device ||
       !(properties.handles & 1))
      goto release;
   if (!ir_hip_ok(hip, hip->vm_reserve(&memory->address, memory->size, 0, NULL, 0), "hipMemAddressReserve"))
      goto release;
   if (!ir_hip_ok(hip, hip->vm_map(memory->address, memory->size, 0, memory->handle, 0), "hipMemMap"))
      goto address_free;
   memory->mapped = true;
   struct ir_hip_access access = {{1, hip->device}, 3};
   if (!ir_hip_ok(hip, hip->vm_access(memory->address, memory->size, &access, 1), "hipMemSetAccess")) {
      goto address_free;
   }
   atomic_fetch_add_explicit(&hip->refs, 1, memory_order_relaxed);
   return memory;

address_free:
release:
fail:
   if (memory->handle || memory->address) {
      if (!ir_hip_memory_release_storage(memory)) {
         ir_hip_reference(hip);
         ir_hip_retire_memory(memory);
         return NULL;
      }
   }
   free(memory);
   return NULL;
}

static bool
ir_hip_memory_release_storage(struct ir_hip_memory *memory)
{
   struct ir_hip *hip = memory->hip;
   if (!ir_hip_select_device(hip))
      return false;
   if (memory->plain) {
      if (memory->address && !ir_hip_ok(hip, hip->mem_free(memory->address), "hipFree(exportable)"))
         return false;
      memory->address = NULL;
      return true;
   }
   if (memory->mapped) {
      if (!ir_hip_ok(hip, hip->vm_unmap(memory->address, memory->size), "hipMemUnmap"))
         return false;
      memory->mapped = false;
   }
   if (memory->address) {
      if (!ir_hip_ok(hip, hip->vm_address_free(memory->address, memory->size), "hipMemAddressFree"))
         return false;
      memory->address = NULL;
   }
   if (memory->handle) {
      if (!ir_hip_ok(hip, hip->vm_release(memory->handle), "hipMemRelease"))
         return false;
      memory->handle = NULL;
   }
   return true;
}

static void
ir_hip_retire_memory(struct ir_hip_memory *memory)
{
   struct ir_hip *hip = memory->hip;
   simple_mtx_lock(&hip->retired_mutex);
   memory->retired_next = hip->retired_memory;
   hip->retired_memory = memory;
   simple_mtx_unlock(&hip->retired_mutex);
}

void
ir_hip_memory_destroy(struct ir_hip_memory *memory)
{
   struct ir_hip *hip = memory->hip;
   /* Copies outside a frame can still refer to the mapping. Failure retains
    * both the VMM stages and their owner; no operation follows a fatal unmap. */
   if (!ir_hip_synchronize(hip) || !ir_hip_memory_release_storage(memory)) {
      ir_hip_retire_memory(memory);
      return;
   }
   ir_hip_release(hip);
   free(memory);
}

static void
ir_hip_drain_retired_memory(struct ir_hip *hip)
{
   simple_mtx_lock(&hip->retired_mutex);
   while (hip->retired_memory) {
      struct ir_hip_memory *memory = hip->retired_memory;
      if (!ir_hip_memory_release_storage(memory))
         break;
      hip->retired_memory = memory->retired_next;
      ir_hip_release(hip);
      free(memory);
   }
   simple_mtx_unlock(&hip->retired_mutex);
}

void *
ir_hip_memory_address(struct ir_hip_memory *memory, size_t *size)
{
   if (ir_hip_device_reset(memory->hip)) {
      *size = 0;
      return NULL;
   }
   *size = memory->size;
   return memory->address;
}

int
ir_hip_memory_export(struct ir_hip_memory *memory)
{
   int fd = -1;
   if (!ir_hip_select_device(memory->hip))
      return -1;
   if (memory->plain)
      return ir_hip_memory_export_dma_buf(memory);
   if (!ir_hip_ok(memory->hip, memory->hip->vm_export(&fd, memory->handle, 1, 0), "hipMemExportToShareableHandle"))
      return -1;
   return fd;
}

bool
ir_hip_memory_supported(struct ir_hip *hip)
{
   return hip->vm_grain != 0;
}

void
ir_hip_device_uuid(struct ir_hip *hip, void *uuid)
{
   memcpy(uuid, hip->uuid, sizeof(hip->uuid));
}

bool
ir_hip_stream_valid(struct ir_hip *hip, void *stream, const void *runtime_id)
{
   if ((uintptr_t)stream <= 2 || !hip->stream_device ||
       runtime_id != hip->runtime_id || !ir_hip_select_device(hip))
      return false;

   int device;
   int status = hip->stream_device(stream, &device);
   /* HIP also uses context-destroyed for an invalid external stream handle.
    * Reject that handle without declaring the driver's shared stream lost.
    */
   if (status == 709)
      return false;
   return ir_hip_ok(hip, status, "hipStreamGetDevice") && device == hip->device;
}

bool
ir_hip_external_stream(struct ir_hip *hip, void *stream, bool acquire)
{
   void *event;
   if (!ir_hip_select_device(hip) ||
       !ir_hip_ok(hip, hip->event_create(&event, IR_HIP_EVENT_DISABLE_TIMING),
                  "hipEventCreateWithFlags"))
      return false;
   bool ok = ir_hip_ok(hip, hip->event_record(event, acquire ? stream : hip->stream),
                       "hipEventRecord") &&
             ir_hip_ok(hip, hip->stream_wait_event(acquire ? hip->stream : stream,
                                              event, 0), "hipStreamWaitEvent");
   /* HIP retains pending event work after destroying the host event handle. */
   if (!ir_hip_device_reset(hip))
      ir_hip_ok(hip, hip->event_destroy(event), "hipEventDestroy");
   return ok;
}

const struct ir_target *ir_hip_target(const struct ir_hip *hip)
{
   return hip ? &hip->target : ir_target_conservative();
}
