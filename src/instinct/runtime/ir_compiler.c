#define _GNU_SOURCE
/* HIPRTC runs outside the renderer: compiler global destructors cannot race
 * renderer compiler jobs or another framework's runtime teardown. */
#include <dlfcn.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>
#include <signal.h>
#include <sys/prctl.h>
#include <time.h>
#include <sched.h>
#include <sys/resource.h>
#include "ir_compiler_options.h"

#define SOURCE_LIMIT (64u * 1024u * 1024u)
#define CODE_LIMIT (256u * 1024u * 1024u)
#define LOG_LIMIT (16u * 1024u * 1024u)
struct response { uint64_t status, code_size, log_size; };
static int io(int fd, void *data, size_t size, int writing)
{
   char *p = data;
   while (size) {
      ssize_t n = writing ? write(fd, p, size) : read(fd, p, size);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) return 0;
      p += n; size -= n;
   }
   return 1;
}
int main(int argc, char **argv)
{
   /* Close the spawn-to-exec race with the parent's PID passed explicitly. */
   if (argc != 7 || prctl(PR_SET_PDEATHSIG, SIGKILL) ||
       getppid() != (pid_t)strtol(argv[4], NULL, 10))
      _exit(1);
   if (!strcmp(argv[5], "idle")) {
      setpriority(PRIO_PROCESS, 0, 19);
      struct sched_param param = {0};
      sched_setscheduler(0, SCHED_IDLE, &param);
   }
   struct response reply = {1, 0, 0};
   uint64_t size;
   char *source = NULL, *code = NULL, *log = NULL;
   void *program = NULL, *rtc = NULL;
   int (*create)(void **, const char *, const char *, int, const char **, const char **);
   int (*compile)(void *, int, const char **), (*destroy)(void **);
   int (*code_size)(void *, size_t *), (*get_code)(void *, char *);
   int (*log_size)(void *, size_t *), (*get_log)(void *, char *);
   if (!io(3, &size, sizeof(size), 0) || !size || size > SOURCE_LIMIT) goto done;
   source = calloc((size_t)size + 1, 1);
   if (!source || !io(3, source, size, 0)) goto done;
   void *comgr = dlopen(argv[3], RTLD_NOW | RTLD_GLOBAL);
   if (!comgr) goto done;
   rtc = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
   if (!rtc) goto done;
#define LOAD(dst, name) do { *(void **)(&(dst)) = dlsym(rtc, name); if (!(dst)) goto done; } while (0)
   LOAD(create, "hiprtcCreateProgram"); LOAD(compile, "hiprtcCompileProgram");
   LOAD(destroy, "hiprtcDestroyProgram"); LOAD(code_size, "hiprtcGetCodeSize");
   LOAD(get_code, "hiprtcGetCode"); LOAD(log_size, "hiprtcGetProgramLogSize"); LOAD(get_log, "hiprtcGetProgramLog");
   if (create(&program, source, "instinct.hip", 0, NULL, NULL)) goto done;
   Dl_info actual;
   char expected_path[4096], actual_path[4096];
   void *action = dlsym(rtc, "amd_comgr_do_action");
   if (!action) action = dlsym(comgr, "amd_comgr_do_action");
   if (!action || !dladdr(action, &actual) || !realpath(argv[3], expected_path) ||
       !realpath(actual.dli_fname, actual_path) || strcmp(expected_path, actual_path)) goto done;
   if (!dladdr((void *)compile, &actual) || !realpath(argv[1], expected_path) ||
       !realpath(actual.dli_fname, actual_path) || strcmp(expected_path, actual_path)) goto done;
   const char *options[] = {IR_HIPRTC_OPTIONS(argv[6], argv[2])};
   bool profile = getenv("INSTINCT_COMPILE_PROFILE") != NULL;
   struct timespec start, end;
   if (profile) clock_gettime(CLOCK_MONOTONIC, &start);
   int result = compile(program, IR_HIPRTC_OPTION_COUNT(argv[2]), options);
   if (profile) clock_gettime(CLOCK_MONOTONIC, &end);
   size_t bytes = 0;
   if (!log_size(program, &bytes) && bytes && bytes <= LOG_LIMIT) {
      log = calloc(bytes + 1, 1);
      if (log && !get_log(program, log)) reply.log_size = bytes;
   }
   if (!result && !code_size(program, &bytes) && bytes && bytes <= CODE_LIMIT) {
      code = malloc(bytes);
      if (code && !get_code(program, code)) { reply.code_size = bytes; reply.status = 0; }
   }
   if (profile)
      fprintf(stderr, "instinct compile profile: source_bytes=%llu code_bytes=%llu hiprtc_ns=%lld status=%d\n",
              (unsigned long long)size, (unsigned long long)reply.code_size,
              (long long)(end.tv_sec - start.tv_sec) * 1000000000ll + end.tv_nsec - start.tv_nsec, result);
   destroy(&program);
done:
   if (reply.status && !reply.log_size) {
      const char *message = "isolated HIPRTC compiler failed";
      free(log); log = strdup(message); reply.log_size = log ? strlen(message) + 1 : 0;
   }
   int ok = io(4, &reply, sizeof(reply), 1) &&
      (!reply.code_size || io(4, code, reply.code_size, 1)) &&
      (!reply.log_size || io(4, log, reply.log_size, 1));
   free(source); free(code); free(log);
   /* The job is complete; the OS reclaims compiler globals without executing
    * third-party destructor code. No compiler jobs can survive this child. */
   _exit(ok ? 0 : 1);
}
