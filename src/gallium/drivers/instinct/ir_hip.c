/*
 * HIP runtime wrapper for the instinct driver.
 *
 * The HIP runtime and hipRTC are bound at run time with dlopen/dlsym so the
 * driver has no link-time dependency on ROCm.
 */

#include "ir_hip.h"
#include "ir_clear_source.h"

#include <dlfcn.h>
#include <limits.h>
#include <link.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* HIP constants used by this file. */
#define IR_HIP_MEMCPY_H2D          1
#define IR_HIP_MEMCPY_D2H          2
#define IR_HIP_MEMCPY_D2D          3
#define IR_HIP_STREAM_NON_BLOCKING 1
#define IR_HIP_EVENT_DISABLE_TIMING 2
#define IR_HIP_ERROR_NOT_READY     600

#define IR_HIP_CLEAR_BLOCK_SIZE 256
#define IR_HIP_CLEAR_MAX_BLOCKS 65535
#define IR_HIP_MAX_ELEMENT_BYTES 16

struct ir_hip {
   atomic_uint refs;
   void *runtime, *rtc, *stream, *module, *clear;
   int device;

   int (*set_device)(int);
   int (*mem_alloc)(void **, size_t);
   int (*mem_free)(void *);
   int (*host_alloc)(void **, size_t, unsigned);
   int (*host_free)(void *);
   int (*copy)(void *, const void *, size_t, int, void *);
   int (*copy2d)(void *, size_t, const void *, size_t, size_t, size_t, int,
                 void *);
   int (*module_load)(void **, const void *);
   int (*module_function)(void **, void *, const char *);
   int (*module_unload)(void *);
   int (*launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned,
                 unsigned, unsigned, void *, void **, void **);

   int (*rtc_create)(void **, const char *, const char *, int, const char **,
                     const char **);
   int (*rtc_compile)(void *, int, const char **);
   int (*rtc_destroy)(void **);
   int (*rtc_code_size)(void *, size_t *);
   int (*rtc_get_code)(void *, char *);
   int (*rtc_log_size)(void *, size_t *);
   int (*rtc_get_log)(void *, char *);

   int (*sync)(void *);
   int (*stream_destroy)(void *);
   int (*event_create)(void **, unsigned);
   int (*event_record)(void *, void *);
   int (*event_query)(void *);
   int (*event_sync)(void *);
   int (*event_destroy)(void *);
};

struct ir_hip_event {
   struct ir_hip *hip;
   void *event;
};

struct ir_hip_module {
   struct ir_hip *hip;
   void *module;
};

struct ir_hip_runtime_path {
   char path[PATH_MAX];
   unsigned count;
};

static bool
ir_hip_ok(int result, const char *call)
{
   if (result)
      fprintf(stderr, "instinct: %s failed (HIP status %d)\n", call, result);
   return result == 0;
}

static bool
ir_hip_select_device(struct ir_hip *hip)
{
   return hip && ir_hip_ok(hip->set_device(hip->device), "hipSetDevice");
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

/* Drop one reference; the last one tears the runtime binding down. */
static void
ir_hip_release(struct ir_hip *hip)
{
   if (atomic_fetch_sub(&hip->refs, 1) != 1)
      return;

   if (hip->set_device)
      hip->set_device(hip->device);
   if (hip->module && hip->module_unload)
      ir_hip_ok(hip->module_unload(hip->module), "hipModuleUnload");
   if (hip->stream && hip->stream_destroy)
      ir_hip_ok(hip->stream_destroy(hip->stream), "hipStreamDestroy");
   if (hip->rtc)
      dlclose(hip->rtc);
   if (hip->runtime)
      dlclose(hip->runtime);
   free(hip);
}

/* Resolve one symbol into the function pointer at dst. */
static bool
ir_hip_load_sym(void *lib, const char *name, void *dst)
{
   void *sym = dlsym(lib, name);

   if (!sym) {
      fprintf(stderr, "instinct: missing %s\n", name);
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
      fprintf(stderr, "instinct: refusing multiple loaded HIP runtimes\n");
      return NULL;
   }

   runtime = dlopen(loaded.count ? loaded.path : "libamdhip64.so",
                    RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
   if (!runtime && !loaded.count)
      runtime = dlopen("libamdhip64.so", RTLD_NOW | RTLD_LOCAL);
   return runtime;
}

/* Load hipRTC from the directory of the HIP runtime. */
static void *
ir_hip_open_rtc(struct ir_hip *hip)
{
   struct ir_hip_runtime_path loaded = {0};
   char rtc_path[PATH_MAX];
   const char *slash;
   Dl_info location;
   void *rtc;

   if (!dladdr((void *)hip->mem_alloc, &location))
      return NULL;
   slash = strrchr(location.dli_fname, '/');
   if (!slash)
      return NULL;
   if (snprintf(rtc_path, sizeof(rtc_path), "%.*s/libhiprtc.so",
                (int)(slash - location.dli_fname), location.dli_fname) >=
       (int)sizeof(rtc_path))
      return NULL;

   rtc = dlopen(rtc_path, RTLD_NOW | RTLD_LOCAL);
   if (!rtc)
      return NULL;

   /* hipRTC must reuse the runtime we already bound to. */
   dl_iterate_phdr(ir_hip_find_runtime, &loaded);
   if (loaded.count != 1) {
      fprintf(stderr, "instinct: hipRTC introduced another HIP runtime\n");
      dlclose(rtc);
      return NULL;
   }
   return rtc;
}

struct ir_hip *
ir_hip_create(void)
{
   int (*get_device)(int *);
   int (*get_name)(char *, int, int);
   int (*stream_create)(void **, unsigned);
   struct ir_hip_module *module;
   char device_name[256];
   char *error = NULL;
   struct ir_hip *hip = calloc(1, sizeof(*hip));

   if (!hip)
      return NULL;
   atomic_init(&hip->refs, 1);

   hip->runtime = ir_hip_open_runtime();
   if (!hip->runtime)
      goto fail;

   IR_HIP_LOAD(hip->runtime, hip->set_device, "hipSetDevice");
   IR_HIP_LOAD(hip->runtime, hip->mem_alloc, "hipMalloc");
   IR_HIP_LOAD(hip->runtime, hip->mem_free, "hipFree");
   IR_HIP_LOAD(hip->runtime, hip->host_alloc, "hipHostMalloc");
   IR_HIP_LOAD(hip->runtime, hip->host_free, "hipHostFree");
   IR_HIP_LOAD(hip->runtime, hip->copy, "hipMemcpyAsync");
   IR_HIP_LOAD(hip->runtime, hip->copy2d, "hipMemcpy2DAsync");
   IR_HIP_LOAD(hip->runtime, hip->sync, "hipStreamSynchronize");
   IR_HIP_LOAD(hip->runtime, hip->stream_destroy, "hipStreamDestroy");
   IR_HIP_LOAD(hip->runtime, hip->module_unload, "hipModuleUnload");
   IR_HIP_LOAD(hip->runtime, hip->launch, "hipModuleLaunchKernel");
   IR_HIP_LOAD(hip->runtime, hip->event_create, "hipEventCreateWithFlags");
   IR_HIP_LOAD(hip->runtime, hip->event_record, "hipEventRecord");
   IR_HIP_LOAD(hip->runtime, hip->event_query, "hipEventQuery");
   IR_HIP_LOAD(hip->runtime, hip->event_sync, "hipEventSynchronize");
   IR_HIP_LOAD(hip->runtime, hip->event_destroy, "hipEventDestroy");
   IR_HIP_LOAD(hip->runtime, get_device, "hipGetDevice");
   IR_HIP_LOAD(hip->runtime, get_name, "hipDeviceGetName");
   IR_HIP_LOAD(hip->runtime, stream_create, "hipStreamCreateWithFlags");
   IR_HIP_LOAD(hip->runtime, hip->module_load, "hipModuleLoadData");
   IR_HIP_LOAD(hip->runtime, hip->module_function, "hipModuleGetFunction");

   if (!ir_hip_ok(get_device(&hip->device), "hipGetDevice") ||
       !ir_hip_ok(get_name(device_name, sizeof(device_name), hip->device),
                  "hipDeviceGetName"))
      goto fail;
   if (!strstr(device_name, "MI355")) {
      fprintf(stderr, "instinct: gfx950 bridge requires MI355, got %s\n",
              device_name);
      goto fail;
   }

   hip->rtc = ir_hip_open_rtc(hip);
   if (!hip->rtc)
      goto fail;

   IR_HIP_LOAD(hip->rtc, hip->rtc_create, "hiprtcCreateProgram");
   IR_HIP_LOAD(hip->rtc, hip->rtc_compile, "hiprtcCompileProgram");
   IR_HIP_LOAD(hip->rtc, hip->rtc_destroy, "hiprtcDestroyProgram");
   IR_HIP_LOAD(hip->rtc, hip->rtc_code_size, "hiprtcGetCodeSize");
   IR_HIP_LOAD(hip->rtc, hip->rtc_get_code, "hiprtcGetCode");
   IR_HIP_LOAD(hip->rtc, hip->rtc_log_size, "hiprtcGetProgramLogSize");
   IR_HIP_LOAD(hip->rtc, hip->rtc_get_log, "hiprtcGetProgramLog");

   /*
    * The clear module is owned by hip itself, so take it out of the
    * ir_hip_module wrapper and drop the reference the wrapper held.
    */
   module = ir_hip_compile(hip, ir_hip_clear_source, &error);
   if (!module) {
      fprintf(stderr, "instinct: clear compilation failed: %s\n",
              error ? error : "unknown error");
      free(error);
      goto fail;
   }
   hip->module = module->module;
   free(module);
   atomic_fetch_sub(&hip->refs, 1);

   if (!ir_hip_ok(hip->module_function(&hip->clear, hip->module, "ir_clear"),
                  "hipModuleGetFunction") ||
       !ir_hip_ok(stream_create(&hip->stream, IR_HIP_STREAM_NON_BLOCKING),
                  "hipStreamCreateWithFlags"))
      goto fail;
   return hip;

fail:
   {
      const char *dl_error = dlerror();

      fprintf(stderr, "instinct: HIP initialization failed%s%s\n",
              dl_error ? ": " : "", dl_error ? dl_error : "");
   }
   ir_hip_release(hip);
   return NULL;
}

struct ir_hip_module *
ir_hip_compile(struct ir_hip *hip, const char *source, char **error)
{
   static const char *options[] = {"--gpu-architecture=gfx950", "-O3"};
   struct ir_hip_module *module = NULL;
   void *program = NULL;
   char *code = NULL, *log = NULL;
   size_t bytes = 0;

   if (error)
      *error = NULL;
   if (!source || !ir_hip_select_device(hip))
      return NULL;

   if (!ir_hip_ok(hip->rtc_create(&program, source, "instinct.hip", 0, NULL,
                                  NULL),
                  "hiprtcCreateProgram"))
      goto fail;

   if (hip->rtc_compile(program, 2, options)) {
      if (!hip->rtc_log_size(program, &bytes) && bytes < SIZE_MAX) {
         log = calloc(bytes + 1, 1);
         if (log)
            hip->rtc_get_log(program, log);
      }
      goto fail;
   }

   if (!ir_hip_ok(hip->rtc_code_size(program, &bytes), "hiprtcGetCodeSize") ||
       !bytes)
      goto fail;

   code = malloc(bytes);
   module = calloc(1, sizeof(*module));
   if (!code || !module ||
       !ir_hip_ok(hip->rtc_get_code(program, code), "hiprtcGetCode") ||
       !ir_hip_ok(hip->module_load(&module->module, code),
                  "hipModuleLoadData"))
      goto fail;

   hip->rtc_destroy(&program);
   free(code);
   module->hip = hip;
   atomic_fetch_add(&hip->refs, 1);
   return module;

fail:
   if (program)
      hip->rtc_destroy(&program);
   free(code);
   free(module);
   if (!log)
      log = strdup("HIP module compilation or loading failed");
   fprintf(stderr, "instinct: %s\n",
           log ? log : "out of memory compiling module");
   if (error)
      *error = log;
   else
      free(log);
   return NULL;
}

void
ir_hip_module_destroy(struct ir_hip_module *module)
{
   if (!module)
      return;

   /* If the sync fails the module may still be in use: leak it. */
   if (ir_hip_synchronize(module->hip))
      ir_hip_ok(module->hip->module_unload(module->module), "hipModuleUnload");
   ir_hip_release(module->hip);
   free(module);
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
   return ir_hip_ok(hip->module_function(&function, module->module, name),
                    "hipModuleGetFunction") &&
          ir_hip_ok(hip->launch(function, grid_x, grid_y, grid_z, block_x,
                                block_y, block_z, shared_bytes, hip->stream,
                                args, NULL),
                    "hipModuleLaunchKernel");
}

bool
ir_hip_synchronize(struct ir_hip *hip)
{
   return ir_hip_select_device(hip) &&
          ir_hip_ok(hip->sync(hip->stream), "hipStreamSynchronize");
}

void
ir_hip_destroy(struct ir_hip *hip)
{
   if (!hip)
      return;
   ir_hip_synchronize(hip);
   ir_hip_release(hip);
}

void *
ir_hip_alloc(struct ir_hip *hip, size_t bytes)
{
   void *ptr = NULL;

   if (!ir_hip_select_device(hip) || !bytes ||
       !ir_hip_ok(hip->mem_alloc(&ptr, bytes), "hipMalloc"))
      return NULL;
   return ptr;
}

void
ir_hip_free(struct ir_hip *hip, void *ptr)
{
   if (ptr && ir_hip_synchronize(hip))
      ir_hip_ok(hip->mem_free(ptr), "hipFree");
}

static bool
ir_hip_copy(struct ir_hip *hip, void *dst, const void *src, size_t bytes,
            int kind)
{
   return ir_hip_select_device(hip) &&
          ir_hip_ok(hip->copy(dst, src, bytes, kind, hip->stream),
                    "hipMemcpyAsync") &&
          ir_hip_synchronize(hip);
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
ir_hip_copy_d2d_async(struct ir_hip *hip, void *dst, const void *src,
                      size_t bytes)
{
   return ir_hip_select_device(hip) &&
          ir_hip_ok(hip->copy(dst, src, bytes, IR_HIP_MEMCPY_D2D, hip->stream),
                    "hipMemcpyAsync(D2D)");
}

void *
ir_hip_alloc_pinned(struct ir_hip *hip, size_t bytes)
{
   void *ptr = NULL;

   if (!bytes || !ir_hip_select_device(hip) ||
       !ir_hip_ok(hip->host_alloc(&ptr, bytes, 0), "hipHostMalloc"))
      return NULL;
   return ptr;
}

void
ir_hip_free_pinned(struct ir_hip *hip, void *ptr)
{
   if (ptr && ir_hip_synchronize(hip))
      ir_hip_ok(hip->host_free(ptr), "hipHostFree");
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
          ir_hip_ok(hip->copy2d(dst, dst_pitch, src, src_pitch, width_bytes,
                                height, kind, hip->stream),
                    "hipMemcpy2DAsync") &&
          ir_hip_synchronize(hip);
}

bool
ir_hip_copy2d_h2d(struct ir_hip *hip, void *dst, size_t dst_pitch,
                  const void *src, size_t src_pitch, size_t width_bytes,
                  size_t height)
{
   return ir_hip_copy2d(hip, dst, dst_pitch, src, src_pitch, width_bytes,
                        height, IR_HIP_MEMCPY_H2D);
}

bool
ir_hip_copy2d_d2h(struct ir_hip *hip, void *dst, size_t dst_pitch,
                  const void *src, size_t src_pitch, size_t width_bytes,
                  size_t height)
{
   return ir_hip_copy2d(hip, dst, dst_pitch, src, src_pitch, width_bytes,
                        height, IR_HIP_MEMCPY_D2H);
}

bool
ir_hip_clear(struct ir_hip *hip, void *dst, size_t row_stride,
             size_t layer_stride, unsigned x, unsigned y, unsigned z,
             unsigned width, unsigned height, unsigned depth,
             unsigned element_bytes, const void *pattern, const void *mask)
{
   struct { unsigned char b[IR_HIP_MAX_ELEMENT_BYTES]; } value = {{0}};
   struct { unsigned char b[IR_HIP_MAX_ELEMENT_BYTES]; } bits = {{0}};
   uint64_t end_x, end_row, last_y, last_z;
   uint64_t row, layer, count, blocks_needed;
   unsigned blocks;
   void *args[12];

   if (!width || !height || !depth)
      return true;

   if (!dst || !pattern || !element_bytes ||
       element_bytes > IR_HIP_MAX_ELEMENT_BYTES ||
       (uint64_t)width * height > UINT64_MAX / depth ||
       (uint64_t)x + width > UINT_MAX || (uint64_t)y + height > UINT_MAX ||
       (uint64_t)z + depth > UINT_MAX)
      return false;

   /* Reject a box whose last byte offset would overflow. */
   end_x = ((uint64_t)x + width) * element_bytes;
   last_y = (uint64_t)y + height - 1;
   last_z = (uint64_t)z + depth - 1;
   if (last_y && row_stride > (SIZE_MAX - end_x) / last_y)
      return false;
   end_row = last_y * row_stride + end_x;
   if (last_z && layer_stride > (SIZE_MAX - end_row) / last_z)
      return false;

   memcpy(value.b, pattern, element_bytes);
   if (mask)
      memcpy(bits.b, mask, element_bytes);
   else
      memset(bits.b, 255, element_bytes);

   row = row_stride;
   layer = layer_stride;
   count = (uint64_t)width * height * depth;
   blocks_needed = count / IR_HIP_CLEAR_BLOCK_SIZE +
                   (count % IR_HIP_CLEAR_BLOCK_SIZE != 0);
   blocks = (unsigned)(blocks_needed > IR_HIP_CLEAR_MAX_BLOCKS ?
                       IR_HIP_CLEAR_MAX_BLOCKS : blocks_needed);

   args[0] = &dst;
   args[1] = &row;
   args[2] = &layer;
   args[3] = &x;
   args[4] = &y;
   args[5] = &z;
   args[6] = &width;
   args[7] = &height;
   args[8] = &count;
   args[9] = &element_bytes;
   args[10] = &value;
   args[11] = &bits;

   return ir_hip_select_device(hip) &&
          ir_hip_ok(hip->launch(hip->clear, blocks, 1, 1,
                                IR_HIP_CLEAR_BLOCK_SIZE, 1, 1, 0, hip->stream,
                                args, NULL),
                    "hipModuleLaunchKernel(clear)");
}

struct ir_hip_event *
ir_hip_event_record(struct ir_hip *hip)
{
   struct ir_hip_event *event;

   if (!ir_hip_select_device(hip))
      return NULL;

   event = calloc(1, sizeof(*event));
   if (!event)
      return NULL;

   if (!ir_hip_ok(hip->event_create(&event->event,
                                    IR_HIP_EVENT_DISABLE_TIMING),
                  "hipEventCreateWithFlags")) {
      free(event);
      return NULL;
   }
   if (!ir_hip_ok(hip->event_record(event->event, hip->stream),
                  "hipEventRecord")) {
      hip->event_destroy(event->event);
      free(event);
      return NULL;
   }

   event->hip = hip;
   atomic_fetch_add(&hip->refs, 1);
   return event;
}

bool
ir_hip_event_ready(struct ir_hip_event *event)
{
   int status;

   if (!event || !ir_hip_select_device(event->hip))
      return false;

   status = event->hip->event_query(event->event);
   if (status == IR_HIP_ERROR_NOT_READY)
      return false;
   return ir_hip_ok(status, "hipEventQuery");
}

static uint64_t
ir_hip_monotonic_ns(void)
{
   struct timespec now;

   clock_gettime(CLOCK_MONOTONIC, &now);
   return (uint64_t)now.tv_sec * 1000000000 + (uint64_t)now.tv_nsec;
}

bool
ir_hip_event_wait(struct ir_hip_event *event, uint64_t timeout_ns)
{
   uint64_t start;

   if (!event || !ir_hip_select_device(event->hip))
      return false;

   if (timeout_ns == UINT64_MAX)
      return ir_hip_ok(event->hip->event_sync(event->event),
                       "hipEventSynchronize");

   start = ir_hip_monotonic_ns();
   for (;;) {
      int status = event->hip->event_query(event->event);
      uint64_t elapsed, delay;
      struct timespec wait;

      if (status != IR_HIP_ERROR_NOT_READY)
         return ir_hip_ok(status, "hipEventQuery");

      elapsed = ir_hip_monotonic_ns() - start;
      if (elapsed >= timeout_ns)
         return false;

      /* Poll at most every 100 us. */
      delay = timeout_ns - elapsed;
      if (delay > 100000)
         delay = 100000;
      wait.tv_sec = 0;
      wait.tv_nsec = (long)delay;
      nanosleep(&wait, NULL);
   }
}

void
ir_hip_event_destroy(struct ir_hip_event *event)
{
   if (!event)
      return;

   if (ir_hip_select_device(event->hip))
      ir_hip_ok(event->hip->event_destroy(event->event), "hipEventDestroy");
   ir_hip_release(event->hip);
   free(event);
}
