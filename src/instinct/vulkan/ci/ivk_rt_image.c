/* SPDX-License-Identifier: MIT
 * Public Vulkan RT image smoke, run unchanged on Instinct and lavapipe.
 */
#include <vulkan/vulkan.h>
#include <stdbool.h>
#include <string.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

#define CHECK(x) do { VkResult r = (x); if (r != VK_SUCCESS) { fprintf(stderr, "%s: %d\n", #x, r); abort(); } } while (0)
static uint64_t now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000ull + t.tv_nsec; }
struct buffer { VkBuffer buffer; VkDeviceMemory memory; uint64_t address; void *host; };
static struct buffer alloc_buffer(VkDevice d, VkPhysicalDevice p, uint64_t size, VkBufferUsageFlags usage)
{
   struct buffer b = {0};
   VkBufferCreateInfo ci = {.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,.size=size,.usage=usage|VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT};
   CHECK(vkCreateBuffer(d,&ci,NULL,&b.buffer));
   VkMemoryRequirements req; vkGetBufferMemoryRequirements(d,b.buffer,&req);
   VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(p,&mp);
   uint32_t type=0;
   while (!(req.memoryTypeBits & (1u<<type)) || (mp.memoryTypes[type].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) != (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) type++;
   VkMemoryAllocateFlagsInfo flags={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,.flags=VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
   VkMemoryAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,.pNext=&flags,.allocationSize=req.size,.memoryTypeIndex=type};
   CHECK(vkAllocateMemory(d,&ai,NULL,&b.memory)); CHECK(vkBindBufferMemory(d,b.buffer,b.memory,0));
   CHECK(vkMapMemory(d,b.memory,0,VK_WHOLE_SIZE,0,&b.host));
   VkBufferDeviceAddressInfo bi={.sType=VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,.buffer=b.buffer}; b.address=vkGetBufferDeviceAddress(d,&bi);
   return b;
}
static void free_buffer(VkDevice d, struct buffer *b) { if(b->host)vkUnmapMemory(d,b->memory);vkDestroyBuffer(d,b->buffer,NULL);vkFreeMemory(d,b->memory,NULL); }
static unsigned validation_errors;
static VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
   VkDebugUtilsMessageTypeFlagsEXT type, const VkDebugUtilsMessengerCallbackDataEXT *data, void *user)
{
   if(severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) validation_errors++;
   fprintf(stderr,"validation: %s\n",data->pMessage);return VK_FALSE;
}
int main(int argc, char **argv)
{
   VkApplicationInfo app={.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,.apiVersion=VK_API_VERSION_1_3};
   const char *layer="VK_LAYER_KHRONOS_validation", *ext="VK_EXT_debug_utils";
   VkDebugUtilsMessengerCreateInfoEXT debug={.sType=VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,.messageSeverity=VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT|VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT,.messageType=VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT|VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT|VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,.pfnUserCallback=debug_callback};
   VkInstanceCreateInfo ici={.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&app,.enabledLayerCount=1,.ppEnabledLayerNames=&layer,.enabledExtensionCount=1,.ppEnabledExtensionNames=&ext,.pNext=&debug};
   VkInstance instance; CHECK(vkCreateInstance(&ici,NULL,&instance));
   PFN_vkCreateDebugUtilsMessengerEXT create_debug=(PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(instance,"vkCreateDebugUtilsMessengerEXT");PFN_vkDestroyDebugUtilsMessengerEXT destroy_debug=(PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(instance,"vkDestroyDebugUtilsMessengerEXT");VkDebugUtilsMessengerEXT messenger;CHECK(create_debug(instance,&debug,NULL,&messenger));
   uint32_t count=8; VkPhysicalDevice devices[8]; CHECK(vkEnumeratePhysicalDevices(instance,&count,devices)); VkPhysicalDevice p=devices[0];
   float priority=1; VkDeviceQueueCreateInfo qci={.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,.queueCount=1,.pQueuePriorities=&priority};
   VkPhysicalDeviceRayTracingPipelineFeaturesKHR rt={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,.rayTracingPipeline=true};
   VkPhysicalDeviceAccelerationStructureFeaturesKHR as={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,.pNext=&rt,.accelerationStructure=true};
   VkPhysicalDeviceBufferDeviceAddressFeatures bda={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,.pNext=&as,.bufferDeviceAddress=true};
   const char *extensions[]={VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME};
   VkDeviceCreateInfo dci={.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,.pNext=&bda,.queueCreateInfoCount=1,.pQueueCreateInfos=&qci,.enabledExtensionCount=3,.ppEnabledExtensionNames=extensions};
   VkDevice d; CHECK(vkCreateDevice(p,&dci,NULL,&d)); VkQueue q; vkGetDeviceQueue(d,0,0,&q);
   PFN_vkGetAccelerationStructureBuildSizesKHR GetAccelerationStructureBuildSizesKHR=(PFN_vkGetAccelerationStructureBuildSizesKHR)vkGetDeviceProcAddr(d,"vkGetAccelerationStructureBuildSizesKHR"); assert(GetAccelerationStructureBuildSizesKHR);
   PFN_vkCreateAccelerationStructureKHR CreateAccelerationStructureKHR=(PFN_vkCreateAccelerationStructureKHR)vkGetDeviceProcAddr(d,"vkCreateAccelerationStructureKHR"); assert(CreateAccelerationStructureKHR);
   PFN_vkCmdBuildAccelerationStructuresKHR CmdBuildAccelerationStructuresKHR=(PFN_vkCmdBuildAccelerationStructuresKHR)vkGetDeviceProcAddr(d,"vkCmdBuildAccelerationStructuresKHR"); assert(CmdBuildAccelerationStructuresKHR);
   PFN_vkCmdCopyAccelerationStructureToMemoryKHR CmdCopyAccelerationStructureToMemoryKHR=(PFN_vkCmdCopyAccelerationStructureToMemoryKHR)vkGetDeviceProcAddr(d,"vkCmdCopyAccelerationStructureToMemoryKHR"); assert(CmdCopyAccelerationStructureToMemoryKHR);
   PFN_vkCmdCopyMemoryToAccelerationStructureKHR CmdCopyMemoryToAccelerationStructureKHR=(PFN_vkCmdCopyMemoryToAccelerationStructureKHR)vkGetDeviceProcAddr(d,"vkCmdCopyMemoryToAccelerationStructureKHR"); assert(CmdCopyMemoryToAccelerationStructureKHR);
   PFN_vkCreateRayTracingPipelinesKHR CreateRayTracingPipelinesKHR=(PFN_vkCreateRayTracingPipelinesKHR)vkGetDeviceProcAddr(d,"vkCreateRayTracingPipelinesKHR"); assert(CreateRayTracingPipelinesKHR);
   PFN_vkGetRayTracingShaderGroupHandlesKHR GetRayTracingShaderGroupHandlesKHR=(PFN_vkGetRayTracingShaderGroupHandlesKHR)vkGetDeviceProcAddr(d,"vkGetRayTracingShaderGroupHandlesKHR"); assert(GetRayTracingShaderGroupHandlesKHR);
   PFN_vkCmdTraceRaysKHR CmdTraceRaysKHR=(PFN_vkCmdTraceRaysKHR)vkGetDeviceProcAddr(d,"vkCmdTraceRaysKHR"); assert(CmdTraceRaysKHR);
   struct buffer vertices=alloc_buffer(d,p,4096,VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
   float triangle[9]={-1,-1,0, 1,-1,0, 0,1,0}; memcpy(vertices.host,triangle,sizeof(triangle));
   VkAccelerationStructureGeometryKHR geometry={.sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,.geometryType=VK_GEOMETRY_TYPE_TRIANGLES_KHR,.flags=VK_GEOMETRY_OPAQUE_BIT_KHR,
      .geometry.triangles={.sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,.vertexFormat=VK_FORMAT_R32G32B32_SFLOAT,.vertexData.deviceAddress=vertices.address,.vertexStride=12,.maxVertex=2,.indexType=VK_INDEX_TYPE_NONE_KHR}};
   VkAccelerationStructureBuildGeometryInfoKHR build={.sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,.type=VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,.mode=VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,.flags=VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,.geometryCount=1,.pGeometries=&geometry};
   uint32_t primitives=1; VkAccelerationStructureBuildSizesInfoKHR sizes={.sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
   uint64_t start=now(); GetAccelerationStructureBuildSizesKHR(d,VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,&build,&primitives,&sizes);
   printf("builder_pipeline_init_ns=%llu as_size=%llu scratch=%llu\n",(unsigned long long)(now()-start),(unsigned long long)sizes.accelerationStructureSize,(unsigned long long)sizes.buildScratchSize); fflush(stdout);
   assert(sizes.buildScratchSize);
   struct buffer blas=alloc_buffer(d,p,sizes.accelerationStructureSize,VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
   struct buffer scratch=alloc_buffer(d,p,sizes.buildScratchSize,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
   VkAccelerationStructureCreateInfoKHR aci={.sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,.buffer=blas.buffer,.size=sizes.accelerationStructureSize,.type=build.type};
   CHECK(CreateAccelerationStructureKHR(d,&aci,NULL,&build.dstAccelerationStructure)); VkAccelerationStructureKHR blas_as=build.dstAccelerationStructure; build.scratchData.deviceAddress=scratch.address;
   VkCommandPoolCreateInfo cpci={.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT}; VkCommandPool pool; CHECK(vkCreateCommandPool(d,&cpci,NULL,&pool));
   VkCommandBufferAllocateInfo cai={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,.commandPool=pool,.commandBufferCount=1}; VkCommandBuffer cmd; CHECK(vkAllocateCommandBuffers(d,&cai,&cmd));
   VkCommandBufferBeginInfo begin={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CHECK(vkBeginCommandBuffer(cmd,&begin));
   VkAccelerationStructureBuildRangeInfoKHR range={.primitiveCount=1}; const VkAccelerationStructureBuildRangeInfoKHR *ranges=&range;
   CmdBuildAccelerationStructuresKHR(cmd,1,&build,&ranges); CHECK(vkEndCommandBuffer(cmd));
   VkSubmitInfo si={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cmd}; start=now(); CHECK(vkQueueSubmit(q,1,&si,VK_NULL_HANDLE)); CHECK(vkQueueWaitIdle(q)); printf("blas_complete_ns=%llu\n",(unsigned long long)(now()-start));
   struct buffer instances=alloc_buffer(d,p,4096,VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
   VkAccelerationStructureInstanceKHR inst={.transform.matrix={{1,0,0,0},{0,1,0,0},{0,0,1,0}},.mask=255,.accelerationStructureReference=blas.address}; memcpy(instances.host,&inst,sizeof(inst));
   geometry.geometryType=VK_GEOMETRY_TYPE_INSTANCES_KHR; geometry.geometry.instances=(VkAccelerationStructureGeometryInstancesDataKHR){.sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,.data.deviceAddress=instances.address}; build.type=VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
   GetAccelerationStructureBuildSizesKHR(d,VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,&build,&primitives,&sizes);
   struct buffer tlas=alloc_buffer(d,p,sizes.accelerationStructureSize,VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
   aci.buffer=tlas.buffer; aci.size=sizes.accelerationStructureSize; aci.type=build.type; CHECK(CreateAccelerationStructureKHR(d,&aci,NULL,&build.dstAccelerationStructure));
   CHECK(vkResetCommandBuffer(cmd,0)); CHECK(vkBeginCommandBuffer(cmd,&begin)); CmdBuildAccelerationStructuresKHR(cmd,1,&build,&ranges); CHECK(vkEndCommandBuffer(cmd)); start=now(); CHECK(vkQueueSubmit(q,1,&si,VK_NULL_HANDLE)); CHECK(vkQueueWaitIdle(q)); printf("tlas_complete_ns=%llu\n",(unsigned long long)(now()-start));
   if (argc == 4) {
      VkDescriptorSetLayoutBinding bindings[2]={{.descriptorType=VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,.descriptorCount=1,.stageFlags=VK_SHADER_STAGE_RAYGEN_BIT_KHR},{.binding=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,.descriptorCount=1,.stageFlags=VK_SHADER_STAGE_RAYGEN_BIT_KHR}};
      VkDescriptorSetLayoutCreateInfo lci={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,.bindingCount=2,.pBindings=bindings}; VkDescriptorSetLayout layout; CHECK(vkCreateDescriptorSetLayout(d,&lci,NULL,&layout));
      VkPipelineLayoutCreateInfo plci={.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,.setLayoutCount=1,.pSetLayouts=&layout}; VkPipelineLayout pl; CHECK(vkCreatePipelineLayout(d,&plci,NULL,&pl));
      VkPipelineShaderStageCreateInfo stages[3]; VkShaderModule modules[3];
      VkShaderStageFlagBits bits[3]={VK_SHADER_STAGE_RAYGEN_BIT_KHR,VK_SHADER_STAGE_MISS_BIT_KHR,VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR};
      for(unsigned i=0;i<3;i++) {
         FILE *f=fopen(argv[i+1],"rb"); assert(f); fseek(f,0,SEEK_END); size_t size=ftell(f); rewind(f); uint32_t *code=malloc(size); assert(fread(code,1,size,f)==size); fclose(f);
         VkShaderModuleCreateInfo smci={.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,.codeSize=size,.pCode=code}; CHECK(vkCreateShaderModule(d,&smci,NULL,&modules[i])); free(code);
         stages[i]=(VkPipelineShaderStageCreateInfo){.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=bits[i],.module=modules[i],.pName="main"};
      }
      VkRayTracingShaderGroupCreateInfoKHR groups[3];
      for(unsigned i=0;i<3;i++) groups[i]=(VkRayTracingShaderGroupCreateInfoKHR){.sType=VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,.type=i==2?VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR:VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,.generalShader=i==2?VK_SHADER_UNUSED_KHR:i,.closestHitShader=i==2?2:VK_SHADER_UNUSED_KHR,.anyHitShader=VK_SHADER_UNUSED_KHR,.intersectionShader=VK_SHADER_UNUSED_KHR};
      VkRayTracingPipelineCreateInfoKHR pci={.sType=VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,.stageCount=3,.pStages=stages,.groupCount=3,.pGroups=groups,.maxPipelineRayRecursionDepth=8,.layout=pl}; VkPipeline pipeline; start=now(); CHECK(CreateRayTracingPipelinesKHR(d,VK_NULL_HANDLE,VK_NULL_HANDLE,1,&pci,NULL,&pipeline)); printf("rt_pipeline_ns=%llu\n",(unsigned long long)(now()-start)); fflush(stdout);
      struct buffer sbt=alloc_buffer(d,p,192,VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR); uint8_t handles[96]; CHECK(GetRayTracingShaderGroupHandlesKHR(d,pipeline,0,3,sizeof(handles),handles)); for(unsigned i=0;i<3;i++) memcpy((uint8_t*)sbt.host+i*64,handles+i*32,32);
      struct buffer output=alloc_buffer(d,p,8192,VK_BUFFER_USAGE_TRANSFER_DST_BIT);
      VkImageCreateInfo image_ci={.sType=VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,.imageType=VK_IMAGE_TYPE_2D,.format=VK_FORMAT_R32_UINT,.extent={64,32,1},.mipLevels=1,.arrayLayers=1,.samples=VK_SAMPLE_COUNT_1_BIT,.tiling=VK_IMAGE_TILING_OPTIMAL,.usage=VK_IMAGE_USAGE_STORAGE_BIT|VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
      VkImage image;CHECK(vkCreateImage(d,&image_ci,NULL,&image));VkMemoryRequirements req;vkGetImageMemoryRequirements(d,image,&req);VkPhysicalDeviceMemoryProperties mp;vkGetPhysicalDeviceMemoryProperties(p,&mp);unsigned type=0;while(!(req.memoryTypeBits&(1u<<type))||!(mp.memoryTypes[type].propertyFlags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))type++;
      VkMemoryAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,.allocationSize=req.size,.memoryTypeIndex=type};VkDeviceMemory imem;CHECK(vkAllocateMemory(d,&ai,NULL,&imem));CHECK(vkBindImageMemory(d,image,imem,0));
      VkImageViewCreateInfo vci={.sType=VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,.image=image,.viewType=VK_IMAGE_VIEW_TYPE_2D,.format=VK_FORMAT_R32_UINT,.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1}};VkImageView view;CHECK(vkCreateImageView(d,&vci,NULL,&view));
      VkDescriptorPoolSize ps[2]={{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,1},{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,1}}; VkDescriptorPoolCreateInfo dpci={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,.maxSets=1,.poolSizeCount=2,.pPoolSizes=ps}; VkDescriptorPool dp; CHECK(vkCreateDescriptorPool(d,&dpci,NULL,&dp));
      VkDescriptorSetAllocateInfo dai={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,.descriptorPool=dp,.descriptorSetCount=1,.pSetLayouts=&layout}; VkDescriptorSet set; CHECK(vkAllocateDescriptorSets(d,&dai,&set));
      VkWriteDescriptorSetAccelerationStructureKHR asw={.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,.accelerationStructureCount=1,.pAccelerationStructures=&build.dstAccelerationStructure}; VkDescriptorImageInfo dbi={.imageView=view,.imageLayout=VK_IMAGE_LAYOUT_GENERAL}; VkWriteDescriptorSet writes[2]={{.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.pNext=&asw,.dstSet=set,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},{.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=set,.dstBinding=1,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,.pImageInfo=&dbi}}; vkUpdateDescriptorSets(d,2,writes,0,NULL);
      VkStridedDeviceAddressRegionKHR rg={sbt.address,32,32}, ms={sbt.address+64,32,32}, ht={sbt.address+128,32,32}, cb={0};
      CHECK(vkResetCommandBuffer(cmd,0)); CHECK(vkBeginCommandBuffer(cmd,&begin));
      VkImageMemoryBarrier ib={.sType=VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,.srcAccessMask=0,.dstAccessMask=VK_ACCESS_SHADER_WRITE_BIT,.oldLayout=VK_IMAGE_LAYOUT_UNDEFINED,.newLayout=VK_IMAGE_LAYOUT_GENERAL,.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,.image=image,.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1}};
      vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,0,0,NULL,0,NULL,1,&ib);
      vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,pipeline); vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,pl,0,1,&set,0,NULL); CmdTraceRaysKHR(cmd,&rg,&ms,&ht,&cb,64,32,1);
      ib.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;ib.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;ib.oldLayout=VK_IMAGE_LAYOUT_GENERAL;ib.newLayout=VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,NULL,0,NULL,1,&ib);
      VkBufferImageCopy region={.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1},.imageExtent={64,32,1}};vkCmdCopyImageToBuffer(cmd,image,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,output.buffer,1,&region);
      VkMemoryBarrier mb={.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT,.dstAccessMask=VK_ACCESS_HOST_READ_BIT};vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&mb,0,NULL,0,NULL);CHECK(vkEndCommandBuffer(cmd)); start=now(); CHECK(vkQueueSubmit(q,1,&si,VK_NULL_HANDLE)); CHECK(vkQueueWaitIdle(q)); printf("trace_complete_ns=%llu results=%u,%u\n",(unsigned long long)(now()-start),((uint32_t*)output.host)[0],((uint32_t*)output.host)[1]); FILE *file=fopen("image.bin","wb");assert(file);assert(fwrite(output.host,4,2048,file)==2048);fclose(file);
      for(unsigned y=0;y<32;y++)for(unsigned x=0;x<64;x++) { float fx=((float)x+.5f)/64*2-1,fy=((float)y+.5f)/32*2-1;uint32_t expected=fy<=1-2*fabsf(fx)?7:3;assert(((uint32_t*)output.host)[y*64+x]==expected); }
      vkDestroyImageView(d,view,NULL);vkDestroyImage(d,image,NULL);vkFreeMemory(d,imem,NULL);
      vkDestroyDescriptorPool(d,dp,NULL);vkDestroyPipeline(d,pipeline,NULL);for(unsigned i=0;i<3;i++)vkDestroyShaderModule(d,modules[i],NULL);vkDestroyPipelineLayout(d,pl,NULL);vkDestroyDescriptorSetLayout(d,layout,NULL);free_buffer(d,&sbt);free_buffer(d,&output);
   }
   vkDestroyCommandPool(d,pool,NULL);
   PFN_vkDestroyAccelerationStructureKHR destroy_as=(PFN_vkDestroyAccelerationStructureKHR)vkGetDeviceProcAddr(d,"vkDestroyAccelerationStructureKHR");destroy_as(d,build.dstAccelerationStructure,NULL);destroy_as(d,blas_as,NULL);
   free_buffer(d,&tlas);free_buffer(d,&instances);free_buffer(d,&blas);free_buffer(d,&scratch);free_buffer(d,&vertices);
   printf("validation_errors=%u\n",validation_errors);assert(!validation_errors);
   puts("public RT image smoke: PASS");
   vkDestroyDevice(d,NULL);destroy_debug(instance,messenger,NULL);vkDestroyInstance(instance,NULL);
   return 0;
}
