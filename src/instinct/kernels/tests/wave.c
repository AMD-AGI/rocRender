/* SPDX-License-Identifier: MIT */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <glob.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ir_compiler_options.h"
#include "ir_target.h"
#include "ir_wave_source.h"

/* HIP's C entry points use opaque handles and integer status codes. Keep the
 * test buildable without ROCm headers, like the runtime itself. */
#define LOAD(lib, fn) do { \
   void *sym = dlsym(lib, #fn); \
   if (!sym) { fprintf(stderr, "missing %s: %s\n", #fn, dlerror()); return 1; } \
   memcpy(&fn, &sym, sizeof(sym)); \
} while (0)
#define CHECK(call) do { \
   int status = (call); \
   if (status) { fprintf(stderr, "%s: status %d\n", #call, status); return 1; } \
} while (0)

/* SPDX-License-Identifier: MIT */
static const char check_source[] =
   "\n"
   "static __device__ bool test_active(unsigned pattern, unsigned k)\n"
   "{\n"
   "   if (k >= 64) return false;\n"
   "   switch (pattern) {\n"
   "   case 0: return true;\n"
   "   case 1: return (k & 1) != 0;\n"
   "   case 2: return k >= 32;\n"
   "   case 3: return k < 32;\n"
   "   case 4: return false;\n"
   "   default: return k == 0 || k == 31 || k == 32 || k == 63;\n"
   "   }\n"
   "}\n"
   "extern \"C\" __global__ void check_wave(unsigned *mismatch, unsigned *actual, unsigned *expected)\n"
   "{\n"
   "   unsigned k = threadIdx.x, lane = k % IR_WAVE_SIZE;\n"
   "   unsigned first = k - lane;\n"
   "   unsigned want = IR_WAVE_SIZE * (2 * first + IR_WAVE_SIZE + 1) / 2;\n"
   "   unsigned sum = ir_wave_sum(k + 1);\n"
   "   unsigned long long wide = ir_wave_sum((1ull << 32) + k + 1);\n"
   "   unsigned bad = !lane && (sum != want || wide != ((1ull << 32) * IR_WAVE_SIZE + want)) ? 1 : 0;\n"
   "   __shared__ unsigned count, slots[64], seen[64];\n"
   "   for (unsigned pattern = 0; pattern < 6; pattern++) {\n"
   "      if (!k) count = 0;\n"
   "      if (k < 64) { slots[k] = ~0u; seen[k] = 0; }\n"
   "      __syncthreads();\n"
   "      bool active = test_active(pattern, k);\n"
   "      unsigned index = ir_wave_append_index(active, &count);\n"
   "      if (active) {\n"
   "         if (index < 64) slots[index] = k;\n"
   "         else bad |= 2;\n"
   "      }\n"
   "      __syncthreads();\n"
   "      if (k < count && k < 64 && slots[k] < 64) atomicAdd(&seen[slots[k]], 1u);\n"
   "      __syncthreads();\n"
   "      unsigned counts[] = {64, 32, 32, 32, 0, 4};\n"
   "      if (count != counts[pattern] || (k < 64 && seen[k] != (unsigned)active)) bad |= 4;\n"
   "      __syncthreads();\n"
   "   }\n"
   "   mismatch[k] = bad;\n"
   "   actual[k] = sum;\n"
   "   expected[k] = want;\n"
   "}\n"
;
#define CHECK_KERNEL "check_wave"

static int
same_library(void *symbol, const char *path)
{
   Dl_info info;
   char expected[PATH_MAX], actual[PATH_MAX];
   return symbol && dladdr(symbol, &info) && realpath(path, expected) &&
          realpath(info.dli_fname, actual) && !strcmp(expected, actual);
}

int
main(void)
{
   void *hip = dlopen("libamdhip64.so", RTLD_NOW | RTLD_LOCAL);
   if (!hip) {
      puts("SKIP: HIP runtime unavailable");
      return 77;
   }
   int (*hipInit)(unsigned);
   int (*hipGetDeviceCount)(int *);
   int (*hipSetDevice)(int);
   int (*hipMalloc)(void **, size_t);
   int (*hipFree)(void *);
   int (*hipMemcpyDtoH)(void *, void *, size_t);
   int (*hipModuleLoadData)(void **, const void *);
   int (*hipModuleGetFunction)(void **, void *, const char *);
   int (*hipModuleLaunchKernel)(void *, unsigned, unsigned, unsigned,
                               unsigned, unsigned, unsigned, unsigned,
                               void *, void **, void **);
   int (*hipModuleUnload)(void *);
   LOAD(hip, hipInit);
   LOAD(hip, hipGetDeviceCount);
   LOAD(hip, hipSetDevice);
   int count = 0;
   int status = hipInit(0);
   if (status == 100) { /* hipErrorNoDevice */
      puts("SKIP: no HIP device");
      return 77;
   }
   CHECK(status);
   status = hipGetDeviceCount(&count);
   if (status == 100 || (!status && !count)) {
      puts("SKIP: no HIP device");
      return 77;
   }
   CHECK(status);
   CHECK(hipSetDevice(0));
   struct ir_target target;
   if (!ir_target_query(&target, hip, 0)) return 1;
   char architecture[96], wave_size[32];
   snprintf(architecture, sizeof(architecture), "--gpu-architecture=%s", target.id);
   snprintf(wave_size, sizeof(wave_size), "-DIR_WAVE_SIZE=%u", target.wave_size);
   LOAD(hip, hipMalloc);
   LOAD(hip, hipFree);
   LOAD(hip, hipMemcpyDtoH);
   LOAD(hip, hipModuleLoadData);
   LOAD(hip, hipModuleGetFunction);
   LOAD(hip, hipModuleLaunchKernel);
   LOAD(hip, hipModuleUnload);

   /* Match ir_hip_compiler_paths: compiler DSOs adjacent to hipMalloc's DSO,
    * one clang bitcode directory, otherwise HIPRTC's default device libs.
    * Keep this resolution and the identity checks in sync with ir_hip.c and
    * ir_compiler.c. No filesystem include paths: HIPRTC supplies builtins. */
   Dl_info info;
   const char *slash;
   char rtc_path[PATH_MAX], comgr_path[PATH_MAX], pattern[PATH_MAX];
   char bitcode[PATH_MAX], device_lib[PATH_MAX + 32] = "";
   if (!dladdr(dlsym(hip, "hipMalloc"), &info) ||
       !(slash = strrchr(info.dli_fname, '/')))
      return 1;
   int prefix = slash - info.dli_fname;
   if (snprintf(rtc_path, sizeof(rtc_path), "%.*s/libhiprtc.so", prefix,
                info.dli_fname) >= sizeof(rtc_path) ||
       snprintf(comgr_path, sizeof(comgr_path), "%.*s/libamd_comgr.so.3", prefix,
                info.dli_fname) >= sizeof(comgr_path) ||
       snprintf(pattern, sizeof(pattern), "%.*s/../llvm/lib/clang/*/lib/amdgcn/bitcode/",
                prefix, info.dli_fname) >= sizeof(pattern))
      return 1;
   glob_t dirs = {0}, files = {0};
   if (!glob(pattern, 0, NULL, &dirs) && dirs.gl_pathc == 1 &&
       realpath(dirs.gl_pathv[0], bitcode) &&
       snprintf(pattern, sizeof(pattern), "%s/*.bc", bitcode) < sizeof(pattern) &&
       !glob(pattern, 0, NULL, &files) && files.gl_pathc)
      snprintf(device_lib, sizeof(device_lib), "--hip-device-lib-path=%s", bitcode);
   globfree(&files);
   globfree(&dirs);

   void *comgr = dlopen(comgr_path, RTLD_NOW | RTLD_GLOBAL);
   void *rtc = dlopen(rtc_path, RTLD_NOW | RTLD_LOCAL);
   if (!comgr || !rtc) {
      fprintf(stderr, "HIPRTC/compiler libraries unavailable: %s\n", dlerror());
      return 1;
   }
   int (*hiprtcCreateProgram)(void **, const char *, const char *, int,
                              const char **, const char **);
   int (*hiprtcCompileProgram)(void *, int, const char **);
   int (*hiprtcGetProgramLogSize)(void *, size_t *);
   int (*hiprtcGetProgramLog)(void *, char *);
   int (*hiprtcGetCodeSize)(void *, size_t *);
   int (*hiprtcGetCode)(void *, char *);
   int (*hiprtcDestroyProgram)(void **);
   LOAD(rtc, hiprtcCreateProgram);
   LOAD(rtc, hiprtcCompileProgram);
   LOAD(rtc, hiprtcGetProgramLogSize);
   LOAD(rtc, hiprtcGetProgramLog);
   LOAD(rtc, hiprtcGetCodeSize);
   LOAD(rtc, hiprtcGetCode);
   LOAD(rtc, hiprtcDestroyProgram);
   void *action = dlsym(rtc, "amd_comgr_do_action");
   if (!action)
      action = dlsym(comgr, "amd_comgr_do_action");
   if (!same_library(action, comgr_path) ||
       !same_library(dlsym(rtc, "hiprtcCompileProgram"), rtc_path)) {
      fputs("HIPRTC/compiler library identity mismatch\n", stderr);
      return 1;
   }

   /* Same header prefix as ir_hip_prepare_blit, then the actual format source
    * generated by kernels/meson.build. Never duplicate the lookup table. */
   const char *parts[] = {ir_wave_source, check_source};
   size_t bytes = 1;
   for (unsigned i = 0; i < sizeof(parts) / sizeof(parts[0]); i++)
      bytes += strlen(parts[i]);
   char *source = calloc(bytes, 1);
   if (!source)
      return 1;
   for (unsigned i = 0; i < sizeof(parts) / sizeof(parts[0]); i++)
      strcat(source, parts[i]);
   void *program = NULL;
   CHECK(hiprtcCreateProgram(&program, source, "instinct.hip", 0, NULL, NULL));
   free(source);
   const char *options[] = {IR_HIPRTC_OPTIONS(architecture, wave_size, device_lib)};
   status = hiprtcCompileProgram(program, IR_HIPRTC_OPTION_COUNT(device_lib), options);
   CHECK(hiprtcGetProgramLogSize(program, &bytes));
   if (bytes) {
      char *log = calloc(bytes + 1, 1);
      if (!log)
         return 1;
      CHECK(hiprtcGetProgramLog(program, log));
      if (log[0])
         fprintf(stderr, "%s\n", log);
      free(log);
   }
   CHECK(status);
   CHECK(hiprtcGetCodeSize(program, &bytes));
   char *code = malloc(bytes);
   if (!code)
      return 1;
   CHECK(hiprtcGetCode(program, code));
   CHECK(hiprtcDestroyProgram(&program));
   void *module = NULL, *kernel = NULL, *gpu = NULL;
   CHECK(hipModuleLoadData(&module, code));
   free(code);
   CHECK(hipModuleGetFunction(&kernel, module, CHECK_KERNEL));
   unsigned out[3][256];
   CHECK(hipMalloc(&gpu, sizeof(out)));
   void *actual = (char *)gpu + sizeof(out[0]);
   void *expected = (char *)actual + sizeof(out[0]);
   void *args[] = {&gpu, &actual, &expected};
   const unsigned threads = 64;
   CHECK(hipModuleLaunchKernel(kernel, 1, 1, 1, threads, 1, 1, 0, NULL, args, NULL));
   CHECK(hipMemcpyDtoH(out, gpu, sizeof(out)));
   unsigned mismatches = 0;
   for (unsigned k = 0; k < threads; k++) {
      if (out[0][k]) {
         printf("wave[%u]: mismatch bits 0x%x (actual %u, expected %u)\n",
                k, out[0][k], out[1][k], out[2][k]);
         mismatches++;
      }
   }
   CHECK(hipFree(gpu));
   CHECK(hipModuleUnload(module));
   printf("native wave%u: append patterns and 32/64-bit sums, %u mismatches\n",
          target.wave_size, mismatches);
   return mismatches != 0;
}
