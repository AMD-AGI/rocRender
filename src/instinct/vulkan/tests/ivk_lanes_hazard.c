/* SPDX-License-Identifier: MIT */
/* Hazard-summary verdicts (INSTINCT_DEBUG=hazards) for back-to-back submits
 * without semaphores or fences. Three 64x64 images A, B, T share one
 * VkDeviceMemory at different offsets, so disjointness must come from exact
 * ranges, not allocations. The test sets INSTINCT_DEBUG=hazards and
 * MESA_LOG_FILE itself, then checks the driver's verdict for each pair:
 *   raw      draw A;            then sample A -> B        expect conflict
 *   war      sample T -> A;     then draw T              expect conflict
 *   waw      draw A (clear);    then draw A (load)       expect conflict
 *   disjoint sample T -> A;     then sample T -> B       expect disjoint (shared read)
 *            draw A;            then draw T              expect disjoint
 *   unknown  copy B -> buffer                            expect unknown
 * The final copy also checks that B holds T's colour (sampling worked).
 *
 * Modes "batch-raw", "batch-war", "batch-waw", "batch-disjoint" and
 * "batch-unknown" check batching (run without INSTINCT_DEBUG=nobatch): a
 * stalled first submit keeps the queue deep so every later submit is a
 * deferral candidate; each mode checks the dependent images and the driver's
 * defer, conflict-flush and batched-launch counters (see batch_test).
 *
 * Build: gcc -I<mesa>/include ivk_lanes_hazard.c -lvulkan -o ivk_lanes_hazard
 * Run:   ivk_lanes_hazard [raw|war|waw|disjoint|unknown|all|batch-<mode>] [extent]
 *        (VK_DRIVER_FILES selects the ICD; default extent is 64, maximum 256.)
 * Shaders are compiled with glslangValidator found in PATH. Needs Vulkan 1.3. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <unistd.h>
#include <limits.h>
#include <vulkan/vulkan.h>

static unsigned image_size = 64;
#define N image_size
#define IMAGES 40
static bool lanes_test;
static bool held_test;
static unsigned lane_count = 2;
static unsigned draw_repeat = 1;
static bool retain_log;
static bool warmup_phase;
static long measured_log_offset;
static bool validate;
static unsigned validation_errors, validation_warnings;

static VKAPI_ATTR VkBool32 VKAPI_CALL
validation_message(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                   VkDebugUtilsMessageTypeFlagsEXT type,
                   const VkDebugUtilsMessengerCallbackDataEXT *data, void *user)
{
   (void)type; (void)user;
   validation_errors += !!(severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT);
   validation_warnings += !!(severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT);
   fprintf(stderr, "validation: %s\n", data->pMessage);
   return VK_FALSE;
}

static bool validation_failed(void)
{
   if (validate)
      printf("validation: errors=%u warnings=%u\n", validation_errors, validation_warnings);
   return validation_errors || validation_warnings;
}

static FILE *open_measured_log(const char *path)
{
   FILE *log = fopen(path, "r");
   if (log && fseek(log, measured_log_offset, SEEK_SET)) {
      fclose(log);
      return NULL;
   }
   return log;
}

static void finish_log(const char *path)
{
   if (retain_log)
      printf("driver log kept: %s\n", path);
   else
      unlink(path);
}
#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s:%d %s = %d\n", __FILE__, __LINE__, #x, r_); exit(2); } } while (0)

static const char *vert_src =
   "#version 450\n"
   "void main() { vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);\n"
   "  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }\n";
static const char *solid_src =
   "#version 450\n"
   "layout(push_constant) uniform P { vec4 c; } p;\n"
   "layout(location=0) out vec4 o;\n"
   "void main() { o = p.c; }\n";
static const char *sample_src =
   "#version 450\n"
   "layout(set=0, binding=0) uniform sampler2D s;\n"
   "layout(location=0) out vec4 o;\n"
   "void main() { o = texelFetch(s, ivec2(gl_FragCoord.xy), 0); }\n";

static VkDevice dev;

static VkShaderModule shader(const char *src, const char *stage)
{
   char in[64], out[80], cmd[256];
   snprintf(in, sizeof in, "/tmp/ivk_lh_%d_%p.%s", (int)getpid(), (void *)src, stage);
   snprintf(out, sizeof out, "%s.spv", in);
   FILE *f = fopen(in, "w"); fputs(src, f); fclose(f);
   snprintf(cmd, sizeof cmd, "glslangValidator -V -S %s -o %s %s >/dev/null", stage, out, in);
   if (system(cmd)) { fprintf(stderr, "glslangValidator failed\n"); exit(2); }
   f = fopen(out, "rb"); fseek(f, 0, SEEK_END); size_t size = ftell(f); rewind(f);
   uint32_t *code = malloc(size); if (fread(code, 1, size, f) != size) exit(2); fclose(f);
   VkShaderModule m;
   CK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size, .pCode = code}, NULL, &m));
   free(code); unlink(in); unlink(out);
   return m;
}

static VkPipeline pipeline(VkPipelineLayout layout, VkShaderModule vs, VkShaderModule fs)
{
   VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
   VkPipelineShaderStageCreateInfo st[2] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"}};
   VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   VkPipeline p;
   CK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &(VkGraphicsPipelineCreateInfo){.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &(VkPipelineRenderingCreateInfo){.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = 1, .pColorAttachmentFormats = &format},
      .stageCount = 2, .pStages = st,
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST},
      .pViewportState = &(VkPipelineViewportStateCreateInfo){.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1,
         .pViewports = &(VkViewport){0, 0, N, N, 0, 1}, .scissorCount = 1, .pScissors = &(VkRect2D){{0, 0}, {N, N}}},
      .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .cullMode = VK_CULL_MODE_NONE, .lineWidth = 1},
      .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT},
      .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &blend},
      .layout = layout}, NULL, &p));
   return p;
}

static VkCommandBuffer begin(VkCommandPool pool)
{
   VkCommandBuffer cb;
   CK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1}, &cb));
   CK(vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
   /* Cross-submit memory dependency on the previous submit (no semaphores). */
   vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1,
      .pMemoryBarriers = &(VkMemoryBarrier2){.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT}});
   return cb;
}

static void copy_to_host(VkCommandBuffer cb)
{
   vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1, .pMemoryBarriers = &(VkMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT, .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT, .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT}});
}

/* One full-screen draw into `target`: solid `color` if set is NULL, else a copy of the sampled set. */
static VkCommandBuffer render(VkCommandPool pool, VkImageView target, bool load, VkPipeline p,
                              VkPipelineLayout layout, VkDescriptorSet set, const float color[4])
{
   VkCommandBuffer cb = begin(pool);
   vkCmdBeginRendering(cb, &(VkRenderingInfo){.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {N, N}}, .layerCount = 1,
      .colorAttachmentCount = 1, .pColorAttachments = &(VkRenderingAttachmentInfo){.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = target, .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = load ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE}});
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
   if (set)
      vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, NULL);
   else
      vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, color);
   for (unsigned i = 0; i < draw_repeat; i++)
      vkCmdDraw(cb, 3, 1, 0, 0);
   vkCmdEndRendering(cb);
   CK(vkEndCommandBuffer(cb));
   return cb;
}

static void submit(VkQueue q, VkCommandBuffer cb, const VkSemaphoreSubmitInfo *wait)
{
   CK(vkQueueSubmit2(q, 1, &(VkSubmitInfo2){.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = wait ? 1 : 0, .pWaitSemaphoreInfos = wait, .commandBufferInfoCount = 1,
      .pCommandBufferInfos = &(VkCommandBufferSubmitInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb}}, VK_NULL_HANDLE));
}

static unsigned check_pixels(const uint8_t *px, const char *name, const uint8_t want[4])
{
   unsigned bad = 0;
   for (unsigned i = 0; i < N * N; i++)
      if (memcmp(px + i * 4, want, 4) && bad++ < 2)
         fprintf(stderr, "%s pixel %u = %u,%u,%u,%u, want %u,%u,%u,%u\n", name, i, px[i * 4], px[i * 4 + 1],
                 px[i * 4 + 2], px[i * 4 + 3], want[0], want[1], want[2], want[3]);
   printf("%-8s image %s (%u pixels)\n", name, bad ? "FAIL" : "PASS", N * N);
   return bad != 0;
}

static unsigned count_log(const char *log_path, const char *what)
{
   FILE *log = open_measured_log(log_path);
   char line[512]; unsigned n = 0;
   while (log && fgets(line, sizeof line, log))
      n += strstr(line, what) != NULL;
   if (log)
      fclose(log);
   return n;
}

/* Batching: hold the queue on a timeline semaphore so later submits queue up
 * behind it (the submit thread only defers when more submits are queued),
 * then release it and check the dependent images. T is green beforehand;
 * each mode's pair follows independent draws to C (gated) and D, so both
 * halves are deferral candidates and only the pair itself may conflict:
 *   raw      A = red;  B = sample A           B red
 *   war      B = sample T (green); T = blue   B green, T blue
 *   waw      A = red;  A = blue (load)        A blue
 *   disjoint B = sample T; A = red            both deferred, one batch
 *   unknown  copy into the readback buffer   runs, flushing deferred work */
static int batch_test(const char *mode, VkQueue q, VkCommandPool pool, VkImageView *view, VkImage *img, VkBuffer buf,
                      VkDeviceMemory bufmem, VkPipeline solid, VkPipelineLayout solid_layout,
                      VkPipeline sample, VkPipelineLayout sample_layout, VkDescriptorSet *sets,
                      const char *log_path)
{
   const float red[4] = {1, 0, 0, 1}, green[4] = {0, 1, 0, 1}, blue[4] = {0, 0, 1, 1}, white[4] = {1, 1, 1, 1};
   const uint8_t RED[4] = {255, 0, 0, 255}, GREEN[4] = {0, 255, 0, 255}, BLUE[4] = {0, 0, 255, 255};
   VkSemaphore gate;
   CK(vkCreateSemaphore(dev, &(VkSemaphoreCreateInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
      .pNext = &(VkSemaphoreTypeCreateInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
         .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE}}, NULL, &gate));
   /* T green, complete before the batched sequence starts. */
   submit(q, render(pool, view[2], false, solid, solid_layout, VK_NULL_HANDLE, green), NULL);
   CK(vkQueueWaitIdle(q));
   /* C (never read) behind the host-signalled gate; D likewise, ungated. */
   VkSemaphoreSubmitInfo wait = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = gate, .value = 1,
                                 .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
   submit(q, render(pool, view[3], false, solid, solid_layout, VK_NULL_HANDLE, white), &wait);
   VkCommandBuffer pair[2];
   const uint8_t *want[2] = {NULL, NULL};
   int read[2] = {1, 0}; /* images read back: B, A by default */
   bool conflict = true;
   if (!strcmp(mode, "held-raw")) {
      /* Keep A executing while B/C are prepared; unlike a semaphore/event
       * command this stays inside the known graphics hazard allowlist. */
      VkShaderModule vs = shader(vert_src, "vert");
      VkShaderModule fs = shader(
         "#version 450\n"
         "layout(push_constant) uniform P { vec4 c; } p;\n"
         "layout(location=0) out vec4 o;\n"
         "void main() { float x=gl_FragCoord.x;\n"
         "for (int i=0;i<1000000;i++) x=sin(x+float(i));\n"
         "o=p.c+vec4(x*1e-12); }\n", "frag");
      VkPipeline heavy = pipeline(solid_layout, vs, fs);
      pair[0] = render(pool, view[0], false, heavy, solid_layout, VK_NULL_HANDLE, red);
      pair[1] = render(pool, view[1], false, sample, sample_layout, sets[0], NULL);
      want[0] = RED;
   } else if (!strcmp(mode, "raw")) {
      pair[0] = render(pool, view[0], false, solid, solid_layout, VK_NULL_HANDLE, red);
      pair[1] = render(pool, view[1], false, sample, sample_layout, sets[0], NULL);
      want[0] = RED;
   } else if (!strcmp(mode, "war")) {
      pair[0] = render(pool, view[1], false, sample, sample_layout, sets[1], NULL);
      pair[1] = render(pool, view[2], false, solid, solid_layout, VK_NULL_HANDLE, blue);
      want[0] = GREEN; want[1] = BLUE; read[1] = 2;
   } else if (!strcmp(mode, "waw")) {
      pair[0] = render(pool, view[0], false, solid, solid_layout, VK_NULL_HANDLE, red);
      pair[1] = render(pool, view[0], true, solid, solid_layout, VK_NULL_HANDLE, blue);
      want[1] = BLUE;
   } else if (!strcmp(mode, "disjoint")) {
      pair[0] = render(pool, view[1], false, sample, sample_layout, sets[1], NULL);
      pair[1] = render(pool, view[0], false, solid, solid_layout, VK_NULL_HANDLE, red);
      want[0] = GREEN; want[1] = RED;
      conflict = false;
   } else { /* unknown: a copy between two deferred draws */
      pair[0] = render(pool, view[1], false, sample, sample_layout, sets[1], NULL);
      pair[1] = begin(pool);
      vkCmdCopyImageToBuffer(pair[1], img[2], VK_IMAGE_LAYOUT_GENERAL, buf, 1,
         &(VkBufferImageCopy){.bufferOffset = 2 * N * N * 4, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {N, N, 1}});
      CK(vkEndCommandBuffer(pair[1]));
      want[0] = GREEN;
      conflict = false;
   }
   if (lanes_test) {
      /* A on lane0: the hazard under test plus 7 independent draws.
       * B on lane1 and C on lane0 each contain 8 distinct filler images.
       * D on lane1 conflicts with A, NOT C: the two-batches-back regression.
       * A/B/C reach the production cap (8); D remains a candidate because
       * a final host-visible signal/readback is already queued behind it. */
      submit(q, pair[0], NULL);
      for (unsigned i = 0; i < 23; i++)
         submit(q, render(pool, view[4 + i], false, solid, solid_layout, VK_NULL_HANDLE, white), NULL);
   } else {
      submit(q, render(pool, view[4], false, solid, solid_layout, VK_NULL_HANDLE, white), NULL);
      submit(q, pair[0], NULL);
   }
   submit(q, pair[1], NULL);
   VkCommandBuffer copy = begin(pool);
   for (int i = 0; i < 2; i++)
      vkCmdCopyImageToBuffer(copy, img[read[i]], VK_IMAGE_LAYOUT_GENERAL, buf, 1,
         &(VkBufferImageCopy){.bufferOffset = i * N * N * 4, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {N, N, 1}});
   copy_to_host(copy);
   CK(vkEndCommandBuffer(copy));
   VkSemaphore done = VK_NULL_HANDLE;
   if (lanes_test) {
      CK(vkCreateSemaphore(dev, &(VkSemaphoreCreateInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
         .pNext = &(VkSemaphoreTypeCreateInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE}}, NULL, &done));
      CK(vkQueueSubmit2(q, 1, &(VkSubmitInfo2){.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
         .commandBufferInfoCount = 1, .pCommandBufferInfos = &(VkCommandBufferSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = copy},
         .signalSemaphoreInfoCount = 1, .pSignalSemaphoreInfos = &(VkSemaphoreSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = done, .value = 1,
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT}}, VK_NULL_HANDLE));
   } else {
      submit(q, copy, NULL);
   }
   usleep(200000); /* let the submit thread queue up behind the gate */
   CK(vkSignalSemaphore(dev, &(VkSemaphoreSignalInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, .semaphore = gate, .value = 1}));
   if (lanes_test) {
      /* Do NOT call QueueWaitIdle before inspecting the pixels: only the
       * exported signal event may make readback and BOTH lanes host-visible. */
      CK(vkWaitSemaphores(dev, &(VkSemaphoreWaitInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
         .semaphoreCount = 1, .pSemaphores = &done, .pValues = &(uint64_t){1}}, UINT64_MAX));
   } else {
      CK(vkQueueWaitIdle(q));
   }
   void *map; CK(vkMapMemory(dev, bufmem, 0, VK_WHOLE_SIZE, 0, &map));
   unsigned bad = 0;
   const char *names[3] = {"A", "B", "T"};
   for (int i = 0; i < 2; i++)
      if (want[i])
         bad += check_pixels((uint8_t *)map + i * N * N * 4, names[read[i]], want[i]);
   if (!strcmp(mode, "unknown"))
      bad += check_pixels((uint8_t *)map + 2 * N * N * 4, "T copy", GREEN);
   vkUnmapMemory(dev, bufmem);
   vkDeviceWaitIdle(dev);
   /* The rehearsal warms the exact mixed heavy/solid batch, solid batches,
    * sampling and readback modules. Its pixels must be correct, but it is not
    * counted as overlap coverage: only the following measured run must prove
    * a still-live source conflict. */
   if (warmup_phase) {
      printf("held fixture rehearsal: pixel failures=%u\n", bad);
      return bad != 0;
   }
   unsigned defers = count_log(log_path, "batch: submit defers");
   unsigned flushes = count_log(log_path, "batch: submit flushes first");
   unsigned batched = count_log(log_path, "batch: emitted");
   /* C, D and pair[0] defer, and C and D (same pipeline) batch. A conflicting
    * pair[1] flushes first, exactly once; a disjoint one defers too; the
    * unknown copy runs, which flushes without a conflict. */
   unsigned lane0 = 0, lane1 = 0, joins = 0;
   unsigned lane_submits[4] = {0};
   if (lanes_test) {
      FILE *log = open_measured_log(log_path); char line[512];
      while (log && fgets(line, sizeof line, log)) {
         unsigned lane, submits;
         char *p = strstr(line, "lanes: emitted lane=");
         if (p && sscanf(p, "lanes: emitted lane=%u submits=%u", &lane, &submits) == 2) {
            if (lane < 4) lane_submits[lane] += submits;
            if (lane == 0) lane0 += submits; else if (lane == 1) lane1 += submits;
         }
         joins += strstr(line, "lanes: join 1 <- 0") != NULL;
      }
      if (log) fclose(log);
      printf("lanes: lane0 submits=%u lane1 submits=%u lane2 submits=%u lane3 submits=%u joins-to-lane1=%u\n",
             lane0, lane1, lane_submits[2], lane_submits[3], joins);
   }
   /* Completion pruning may finish A before D is prepared; then no join is
    * necessary. Both a tracker conflict and proven completion are safe, but
    * report which occurred rather than claiming every run forced a race. */
   unsigned conflicts = count_log(log_path, lane_count == 4 ? "lanes: conflict 3 <- 0" : "lanes: conflict 1 <- 0");
   unsigned completions = count_log(log_path, "lanes: completed lane=0");
   if (lanes_test)
      printf("lanes: cross-lane conflicts=%u source completion retirements=%u\n", conflicts, completions);
   bool landed = lane_count == 4 ? lane0 >= 8 && lane1 >= 8 && lane_submits[2] >= 8 && lane_submits[3] >= 1 :
      lane0 >= 16 && lane1 >= 8;
   bool ok = lanes_test ? landed &&
      (held_test ? conflicts >= 1 : !conflict || conflicts || completions) :
      defers >= 3 && flushes == (conflict ? 1u : 0u) && batched >= 1;
   printf("%-8s deferred %u, conflict flushes %u, batched launches %u %s\n", mode, defers, flushes, batched,
          ok ? "PASS" : "FAIL");
   bad += !ok;
   bad += validation_failed();
   finish_log(log_path);
   printf("%s: batch %s\n", bad ? "FAIL" : "PASS", mode);
   return bad != 0;
}

int main(int argc, char **argv)
{
   const char *mode = argc > 1 ? argv[1] : "all";
   if (argc > 2) {
      char *end = NULL;
      unsigned long value = strtoul(argv[2], &end, 10);
      if (!argv[2][0] || *end || value < 1 || value > 256) {
         fprintf(stderr, "image extent must be in [1,256]\n");
         return 2;
      }
      image_size = value;
   }
   if (argc > 3) return 2;
   printf("image extent=%ux%u\n", N, N);
   char log_path[PATH_MAX];
   const char *requested_log = getenv("IVK_LH_LOG_FILE");
   int log_size = requested_log && requested_log[0] ?
      snprintf(log_path, sizeof log_path, "%s", requested_log) :
      snprintf(log_path, sizeof log_path, "/tmp/ivk_lanes_hazard_%d.log", (int)getpid());
   if (log_size < 0 || (size_t)log_size >= sizeof log_path) {
      fprintf(stderr, "driver log path is too long\n");
      return 2;
   }
   retain_log = (requested_log && requested_log[0]) || getenv("IVK_LH_KEEP_LOG");
   lanes_test = !strncmp(mode, "lanes-", 6);
   held_test = !strcmp(mode, "lanes-held-raw") || !strcmp(mode, "lanes4-held-raw");
   if (!strncmp(mode, "lanes4-", 7)) {
      lanes_test = true;
      lane_count = 4;
   }
   /* Ordinary batch modes verify the unchanged single-lane path; lane modes
    * exercise production lanes. Preserve the caller's kill switch for all. */
   const char *debug = getenv("INSTINCT_DEBUG");
   setenv("INSTINCT_DEBUG", lanes_test ? (lane_count == 4 ? "hazards,batchlanes,lanes4" : "hazards,batchlanes,lanes2") :
          !strncmp(mode, "batch-", 6) || (debug && strstr(debug, "nolanes")) ?
          "hazards,nolanes" : "hazards", 1);
   setenv("MESA_LOG_FILE", log_path, 1);

   const char *layer = "VK_LAYER_KHRONOS_validation", *extension = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
   validate = getenv("IVK_LH_VALIDATE") && !strcmp(getenv("IVK_LH_VALIDATE"), "1");
   VkDebugUtilsMessengerCreateInfoEXT debug_info = {
      .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
      .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
                         VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT,
      .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                     VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                     VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
      .pfnUserCallback = validation_message,
   };
   VkInstance inst;
   CK(vkCreateInstance(&(VkInstanceCreateInfo){.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo){.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3},
      .pNext = validate ? &debug_info : NULL, .enabledLayerCount = validate,
      .ppEnabledLayerNames = &layer, .enabledExtensionCount = validate,
      .ppEnabledExtensionNames = &extension}, NULL, &inst));
   if (validate) {
      PFN_vkCreateDebugUtilsMessengerEXT create_debug =
         (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(inst, "vkCreateDebugUtilsMessengerEXT");
      VkDebugUtilsMessengerEXT messenger;
      if (!create_debug) return 2;
      CK(create_debug(inst, &debug_info, NULL, &messenger));
   }
   uint32_t n = 1; VkPhysicalDevice pd;
   VkResult r = vkEnumeratePhysicalDevices(inst, &n, &pd);
   if (r != VK_SUCCESS && r != VK_INCOMPLETE) return 2;
   float prio = 1;
   CK(vkCreateDevice(pd, &(VkDeviceCreateInfo){.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &(VkPhysicalDeviceVulkan13Features){.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .dynamicRendering = VK_TRUE, .synchronization2 = VK_TRUE,
         .pNext = &(VkPhysicalDeviceVulkan12Features){.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .timelineSemaphore = VK_TRUE}},
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueCount = 1, .pQueuePriorities = &prio}}, NULL, &dev));
   VkQueue q; vkGetDeviceQueue(dev, 0, 0, &q);
   VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);

   /* A, B, T, C, D suballocated from one VkDeviceMemory. */
   VkImage img[IMAGES]; VkImageView view[IMAGES]; VkDeviceSize offset[IMAGES], total = 0; uint32_t bits = ~0u;
   for (int i = 0; i < IMAGES; i++) {
      CK(vkCreateImage(dev, &(VkImageCreateInfo){.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM, .extent = {N, N, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT}, NULL, &img[i]));
      VkMemoryRequirements req; vkGetImageMemoryRequirements(dev, img[i], &req);
      offset[i] = (total + req.alignment - 1) / req.alignment * req.alignment;
      total = offset[i] + req.size;
      bits &= req.memoryTypeBits;
   }
   uint32_t type = ~0u;
   for (uint32_t j = 0; j < mp.memoryTypeCount && type == ~0u; j++)
      if ((bits & (1u << j)) && (mp.memoryTypes[j].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) type = j;
   if (type == ~0u) { fprintf(stderr, "no memory type\n"); return 2; }
   VkDeviceMemory mem;
   CK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = total, .memoryTypeIndex = type}, NULL, &mem));
   for (int i = 0; i < IMAGES; i++) {
      CK(vkBindImageMemory(dev, img[i], mem, offset[i]));
      CK(vkCreateImageView(dev, &(VkImageViewCreateInfo){.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = img[i],
         .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}, NULL, &view[i]));
   }
   VkBuffer buf; VkDeviceMemory bufmem;
   CK(vkCreateBuffer(dev, &(VkBufferCreateInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 3 * N * N * 4, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT}, NULL, &buf));
   VkMemoryRequirements breq; vkGetBufferMemoryRequirements(dev, buf, &breq);
   const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   type = ~0u;
   for (uint32_t j = 0; j < mp.memoryTypeCount && type == ~0u; j++)
      if ((breq.memoryTypeBits & (1u << j)) && (mp.memoryTypes[j].propertyFlags & host) == host) type = j;
   if (type == ~0u) { fprintf(stderr, "no host memory type\n"); return 2; }
   CK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = breq.size, .memoryTypeIndex = type}, NULL, &bufmem));
   CK(vkBindBufferMemory(dev, buf, bufmem, 0));

   VkSampler sampler;
   CK(vkCreateSampler(dev, &(VkSamplerCreateInfo){.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO}, NULL, &sampler));
   VkDescriptorSetLayout dsl;
   CK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1,
      .pBindings = &(VkDescriptorSetLayoutBinding){0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL}}, NULL, &dsl));
   VkDescriptorPool dpool;
   CK(vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 2, .poolSizeCount = 1,
      .pPoolSizes = &(VkDescriptorPoolSize){VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2}}, NULL, &dpool));
   VkDescriptorSet sets[2]; /* samples A, samples T */
   VkDescriptorSetLayout dsls[2] = {dsl, dsl};
   CK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool,
      .descriptorSetCount = 2, .pSetLayouts = dsls}, sets));
   for (int i = 0; i < 2; i++)
      vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets[i], .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .pImageInfo = &(VkDescriptorImageInfo){sampler, view[i ? 2 : 0], VK_IMAGE_LAYOUT_GENERAL}}, 0, NULL);

   VkPipelineLayout solid_layout, sample_layout;
   CK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1,
      .pPushConstantRanges = &(VkPushConstantRange){VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16}}, NULL, &solid_layout));
   CK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
      .pSetLayouts = &dsl}, NULL, &sample_layout));
   VkShaderModule vs = shader(vert_src, "vert");
   VkPipeline solid = pipeline(solid_layout, vs, shader(solid_src, "frag"));
   VkPipeline sample = pipeline(sample_layout, vs, shader(sample_src, "frag"));

   VkCommandPool pool;
   CK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}, NULL, &pool));
   /* Layout initialization is not a hazard verdict case. Complete it before
    * warming/measuring graphics and exclude its trace from every gate. */
   VkCommandBuffer init = begin(pool);
   VkImageMemoryBarrier2 transitions[IMAGES];
   for (unsigned i = 0; i < IMAGES; i++)
      transitions[i] = (VkImageMemoryBarrier2){.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_NONE, .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = img[i], .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
   vkCmdPipelineBarrier2(init, &(VkDependencyInfo){.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = IMAGES, .pImageMemoryBarriers = transitions});
   CK(vkEndCommandBuffer(init));
   submit(q, init, NULL);
   CK(vkQueueWaitIdle(q));
   fflush(NULL);
   FILE *init_log = fopen(log_path, "r");
   if (!init_log || fseek(init_log, 0, SEEK_END) || (measured_log_offset = ftell(init_log)) < 0) {
      fprintf(stderr, "cannot delimit initialization trace\n");
      if (init_log) fclose(init_log);
      return 2;
   }
   fclose(init_log);
   printf("fixture initialization log ends at byte %ld\n", measured_log_offset);
   const float red[4] = {1, 0, 0, 1}, green[4] = {0, 1, 0, 1}, blue[4] = {0, 0, 1, 1};
   if (held_test) {
      warmup_phase = true;
      int bad = batch_test(mode + (lane_count == 4 ? 7 : 6), q, pool, view, img, buf, bufmem,
                           solid, solid_layout, sample, sample_layout, sets, log_path);
      warmup_phase = false;
      if (bad) return bad;
      fflush(NULL);
      FILE *log = fopen(log_path, "r");
      if (!log || fseek(log, 0, SEEK_END) || (measured_log_offset = ftell(log)) < 0) {
         fprintf(stderr, "cannot delimit warmed fixture log\n");
         if (log) fclose(log);
         return 2;
      }
      fclose(log);
      printf("held fixture measured log starts at byte %ld\n", measured_log_offset);
   }
   if (lanes_test || !strncmp(mode, "batch-", 6))
      return batch_test(mode + (lane_count == 4 ? 7 : 6), q, pool, view, img, buf, bufmem, solid, solid_layout, sample, sample_layout, sets, log_path);
   enum { DRAW_A, LOAD_A, DRAW_T, A_TO_B, T_TO_A, T_TO_B, COPY_B };
   /* Each submit's verdict compares it with the previous submit. */
   static const struct { const char *mode, *expect; } checks[] = {
      {NULL, NULL}, {NULL, NULL},     /* draw T, draw A: set-up */
      {"raw", "conflict"},            /* sample A -> B */
      {NULL, NULL}, {"war", "conflict"},
      {NULL, NULL}, {"waw", "conflict"},
      {NULL, NULL}, {"disjoint", "disjoint"},
      {NULL, NULL}, {"disjoint", "disjoint"},
      {"unknown", "unknown"},
   };
   static const int order[] = {DRAW_T, DRAW_A, A_TO_B, T_TO_A, DRAW_T, DRAW_A, LOAD_A,
                               T_TO_A, T_TO_B, DRAW_A, DRAW_T, COPY_B};
   const unsigned count = sizeof(order) / sizeof(order[0]);
   /* A fresh command buffer per submit: none is pending twice. */
   for (unsigned i = 0; i < count; i++) {
      VkCommandBuffer cb;
      switch (order[i]) {
      case DRAW_A: cb = render(pool, view[0], false, solid, solid_layout, VK_NULL_HANDLE, red); break;
      case LOAD_A: cb = render(pool, view[0], true, solid, solid_layout, VK_NULL_HANDLE, blue); break;
      case DRAW_T: cb = render(pool, view[2], false, solid, solid_layout, VK_NULL_HANDLE, green); break;
      case A_TO_B: cb = render(pool, view[1], false, sample, sample_layout, sets[0], NULL); break;
      case T_TO_A: cb = render(pool, view[0], false, sample, sample_layout, sets[1], NULL); break;
      case T_TO_B: cb = render(pool, view[1], false, sample, sample_layout, sets[1], NULL); break;
      default:
         cb = begin(pool);
         vkCmdCopyImageToBuffer(cb, img[1], VK_IMAGE_LAYOUT_GENERAL, buf, 1,
            &(VkBufferImageCopy){.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {N, N, 1}});
         copy_to_host(cb);
         CK(vkEndCommandBuffer(cb));
      }
      CK(vkQueueSubmit(q, 1, &(VkSubmitInfo){.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb}, VK_NULL_HANDLE));
   }
   CK(vkQueueWaitIdle(q));

   unsigned bad = 0;
   void *map; CK(vkMapMemory(dev, bufmem, 0, VK_WHOLE_SIZE, 0, &map));
   const uint8_t *px = map, want[4] = {0, 255, 0, 255}; /* B = T = green */
   if (!strcmp(mode, "all") || !strcmp(mode, "unknown"))
      for (unsigned i = 0; i < N * N; i++)
         if (memcmp(px + i * 4, want, 4) && bad++ < 4)
            fprintf(stderr, "B pixel %u = %u,%u,%u,%u, want 0,255,0,255\n", i, px[i * 4], px[i * 4 + 1], px[i * 4 + 2], px[i * 4 + 3]);
   if (!strcmp(mode, "all") || !strcmp(mode, "unknown"))
      printf("B reference: %u pixels checked against 0,255,0,255\n", N * N);
   vkDeviceWaitIdle(dev);

   FILE *log = open_measured_log(log_path);
   if (!log) { fprintf(stderr, "no driver log %s (driver without INSTINCT_DEBUG=hazards?)\n", log_path); return 2; }
   char line[512]; unsigned seen = 0;
   while (fgets(line, sizeof line, log)) {
      const char *verdict = strstr(line, "hazard: submit");
      if (!verdict || !(verdict = strstr(verdict, "-> ")))
         continue;
      verdict += 3;
      unsigned i = seen++;
      if (i >= count || !checks[i].mode || (strcmp(mode, "all") && strcmp(mode, checks[i].mode)))
         continue;
      bool ok = !strncmp(verdict, checks[i].expect, strlen(checks[i].expect));
      printf("%-8s submit %2u: %s (want %s) %s", checks[i].mode, i, ok ? "PASS" : "FAIL", checks[i].expect, verdict);
      bad += !ok;
   }
   fclose(log);
   if (seen != count) {
      fprintf(stderr, "saw %u hazard verdicts, want %u\n", seen, count);
      bad++;
   }
   bad += validation_failed();
   finish_log(log_path);
   printf("%s: %s\n", bad ? "FAIL" : "PASS", mode);
   return bad != 0;
}
