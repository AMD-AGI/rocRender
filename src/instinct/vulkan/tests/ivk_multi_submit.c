/* SPDX-License-Identifier: MIT */
/* Regression: one vkQueueSubmit carrying more raster command buffers than the
 * executor's 3-slot frame ring, repeated, must neither hang nor corrupt output.
 * Each command buffer draws one stripe into a shared image; the result is read
 * back and every stripe checked.
 *
 * Build: gcc -I<mesa>/include ivk_multi_submit.c -lvulkan -o ivk_multi_submit
 * Run:   ivk_multi_submit [command_buffers=8] [iterations=50]  (VK_DRIVER_FILES selects the ICD)
 * The test compiles its shaders with glslangValidator found in PATH. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#define W 256
#define H 64
#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s:%d %s = %d\n", __FILE__, __LINE__, #x, r_); exit(2); } } while (0)

static const char *vert_src =
   "#version 450\n"
   "layout(push_constant) uniform P { float x0, x1; uint color; } p;\n"
   "layout(location=0) out flat uint c;\n"
   "void main() {\n"
   "  vec2 u = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);\n"
   "  float x = mix(p.x0, p.x1, u.x);\n"
   "  gl_Position = vec4(x * 2.0 - 1.0, u.y * 2.0 - 1.0, 0.0, 1.0);\n"
   "  c = p.color; }\n";
/* a triangle strip is not used: 3 vertices with u in {0,2} cover x0..2*x1-x0, so
 * we clip to the stripe by scissor instead. */
static const char *frag_src =
   "#version 450\n"
   "layout(location=0) in flat uint c;\n"
   "layout(location=0) out vec4 o;\n"
   "void main() { o = vec4(float(c & 255u), float((c >> 8) & 255u), float((c >> 16) & 255u), 255.0) / 255.0; }\n";

static uint32_t *load_spv(const char *src, const char *stage, size_t *size)
{
   char in[64], out[80], cmd[256];
   snprintf(in, sizeof in, "/tmp/ivk_ms_%d.%s", (int)(intptr_t)stage[0], stage);
   snprintf(out, sizeof out, "%s.spv", in);
   FILE *f = fopen(in, "w"); fputs(src, f); fclose(f);
   snprintf(cmd, sizeof cmd, "glslangValidator -V -S %s -o %s %s >/dev/null", stage, out, in);
   if (system(cmd)) { fprintf(stderr, "glslangValidator failed\n"); exit(2); }
   f = fopen(out, "rb"); fseek(f, 0, SEEK_END); *size = ftell(f); rewind(f);
   uint32_t *d = malloc(*size); if (fread(d, 1, *size, f) != *size) exit(2); fclose(f);
   return d;
}

int main(int argc, char **argv)
{
   unsigned ncb = argc > 1 ? atoi(argv[1]) : 8, iters = argc > 2 ? atoi(argv[2]) : 50;
   if (ncb < 2 || ncb > 64) return 2;
   VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_1};
   VkInstance inst;
   CK(vkCreateInstance(&(VkInstanceCreateInfo){.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app}, NULL, &inst));
   uint32_t n = 1; VkPhysicalDevice pd;
   VkResult r = vkEnumeratePhysicalDevices(inst, &n, &pd);
   if (r != VK_SUCCESS && r != VK_INCOMPLETE) return 2;
   float prio = 1;
   VkDevice dev;
   CK(vkCreateDevice(pd, &(VkDeviceCreateInfo){.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &prio}}, NULL, &dev));
   VkQueue q; vkGetDeviceQueue(dev, 0, 0, &q);
   VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);

   VkImage img;
   CK(vkCreateImage(dev, &(VkImageCreateInfo){.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM, .extent = {W, H, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED}, NULL, &img));
   VkBuffer buf;
   CK(vkCreateBuffer(dev, &(VkBufferCreateInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = W * H * 4,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT}, NULL, &buf));
   struct { VkMemoryRequirements req; VkMemoryPropertyFlags want; } a[2];
   vkGetImageMemoryRequirements(dev, img, &a[0].req); a[0].want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
   vkGetBufferMemoryRequirements(dev, buf, &a[1].req); a[1].want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   VkDeviceMemory mem[2];
   for (int i = 0; i < 2; i++) {
      unsigned t = ~0u;
      for (unsigned j = 0; j < mp.memoryTypeCount; j++)
         if ((a[i].req.memoryTypeBits & (1u << j)) && (mp.memoryTypes[j].propertyFlags & a[i].want) == a[i].want) { t = j; break; }
      if (t == ~0u) { fprintf(stderr, "no memory type\n"); return 2; }
      CK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = a[i].req.size, .memoryTypeIndex = t}, NULL, &mem[i]));
   }
   CK(vkBindImageMemory(dev, img, mem[0], 0));
   CK(vkBindBufferMemory(dev, buf, mem[1], 0));
   VkImageView view;
   CK(vkCreateImageView(dev, &(VkImageViewCreateInfo){.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = img, .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}, NULL, &view));

   VkRenderPass rp[2]; /* 0 clears from UNDEFINED, 1 loads */
   for (int i = 0; i < 2; i++) {
      VkAttachmentDescription att = {.format = VK_FORMAT_R8G8B8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = i ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .initialLayout = i ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
         .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
      VkAttachmentReference ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
      VkSubpassDescription sp = {.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS, .colorAttachmentCount = 1, .pColorAttachments = &ref};
      CK(vkCreateRenderPass(dev, &(VkRenderPassCreateInfo){.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, .attachmentCount = 1, .pAttachments = &att,
         .subpassCount = 1, .pSubpasses = &sp}, NULL, &rp[i]));
   }
   VkFramebuffer fb[2];
   for (int i = 0; i < 2; i++)
      CK(vkCreateFramebuffer(dev, &(VkFramebufferCreateInfo){.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = rp[i], .attachmentCount = 1,
         .pAttachments = &view, .width = W, .height = H, .layers = 1}, NULL, &fb[i]));

   size_t vs, fs;
   uint32_t *vc = load_spv(vert_src, "vert", &vs), *fc = load_spv(frag_src, "frag", &fs);
   VkShaderModule vm, fm;
   CK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = vs, .pCode = vc}, NULL, &vm));
   CK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = fs, .pCode = fc}, NULL, &fm));
   VkPipelineLayout pl;
   CK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1,
      .pPushConstantRanges = &(VkPushConstantRange){VK_SHADER_STAGE_VERTEX_BIT, 0, 12}}, NULL, &pl));
   VkPipelineShaderStageCreateInfo st[2] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vm, .pName = "main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fm, .pName = "main"}};
   VkPipelineColorBlendAttachmentState cba = {.colorWriteMask = 0xf};
   VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
   VkPipeline pipe;
   CK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &(VkGraphicsPipelineCreateInfo){.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = 2, .pStages = st,
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST},
      .pViewportState = &(VkPipelineViewportStateCreateInfo){.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1},
      .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .cullMode = VK_CULL_MODE_NONE, .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1},
      .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT},
      .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &cba},
      .pDynamicState = &(VkPipelineDynamicStateCreateInfo){.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2, .pDynamicStates = dyn},
      .layout = pl, .renderPass = rp[0]}, NULL, &pipe));

   VkCommandPool pool;
   CK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT}, NULL, &pool));
   unsigned total = ncb + 1; /* ncb stripe draws + one readback */
   VkCommandBuffer cbs[65];
   CK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = total}, cbs));
   unsigned sw = W / ncb;
   for (unsigned i = 0; i < ncb; i++) {
      CK(vkBeginCommandBuffer(cbs[i], &(VkCommandBufferBeginInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
      VkClearValue cv = {.color = {{0, 0, 0, 1}}};
      vkCmdBeginRenderPass(cbs[i], &(VkRenderPassBeginInfo){.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = rp[i ? 1 : 0],
         .framebuffer = fb[i ? 1 : 0], .renderArea = {{0, 0}, {W, H}}, .clearValueCount = 1, .pClearValues = &cv}, VK_SUBPASS_CONTENTS_INLINE);
      vkCmdBindPipeline(cbs[i], VK_PIPELINE_BIND_POINT_GRAPHICS, pipe); /* pipeline made for rp[0]; compatible with rp[1] */
      vkCmdSetViewport(cbs[i], 0, 1, &(VkViewport){0, 0, W, H, 0, 1});
      vkCmdSetScissor(cbs[i], 0, 1, &(VkRect2D){{i * sw, 0}, {sw, H}});
      struct { float x0, x1; uint32_t color; } pc = {0, 1, 0};
      pc.color = (50 + i * 23 & 255) | ((200 - i * 17 & 255) << 8) | ((i * 40 & 255) << 16);
      vkCmdPushConstants(cbs[i], pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof pc, &pc);
      vkCmdDraw(cbs[i], 3, 1, 0, 0);
      vkCmdEndRenderPass(cbs[i]);
      CK(vkEndCommandBuffer(cbs[i]));
   }
   VkCommandBuffer rb = cbs[ncb];
   CK(vkBeginCommandBuffer(rb, &(VkCommandBufferBeginInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
   vkCmdPipelineBarrier(rb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1,
      &(VkImageMemoryBarrier){.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}});
   vkCmdCopyImageToBuffer(rb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1,
      &(VkBufferImageCopy){.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {W, H, 1}});
   CK(vkEndCommandBuffer(rb));

   void *map; CK(vkMapMemory(dev, mem[1], 0, VK_WHOLE_SIZE, 0, &map));
   VkFence fence;
   CK(vkCreateFence(dev, &(VkFenceCreateInfo){.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}, NULL, &fence));
   unsigned bad = 0;
   for (unsigned it = 0; it < iters; it++) {
      memset(map, 0xcd, W * H * 4);
      CK(vkQueueSubmit(q, 1, &(VkSubmitInfo){.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = total, .pCommandBuffers = cbs}, fence));
      VkResult w = vkWaitForFences(dev, 1, &fence, VK_TRUE, 60ull * 1000000000ull);
      if (w != VK_SUCCESS) { fprintf(stderr, "FAIL: fence wait %d (hang) at iteration %u\n", w, it); return 1; }
      CK(vkResetFences(dev, 1, &fence));
      const uint8_t *px = map;
      for (unsigned y = 0; y < H; y += 7)
         for (unsigned x = 0; x < sw * ncb; x += 3) {
            unsigned i = x / sw;
            uint8_t e[4] = {(50 + i * 23) & 255, (200 - i * 17) & 255, (i * 40) & 255, 255};
            const uint8_t *p = px + (y * W + x) * 4;
            if (memcmp(p, e, 4) && bad++ < 8)
               fprintf(stderr, "mismatch it=%u (%u,%u): got %u,%u,%u,%u want %u,%u,%u,%u\n", it, x, y, p[0], p[1], p[2], p[3], e[0], e[1], e[2], e[3]);
         }
   }
   printf("%s: %u command buffers/submit (ring=3), %u iterations, %u mismatches\n", bad ? "FAIL" : "PASS", total, iters, bad);
   return bad != 0;
}
