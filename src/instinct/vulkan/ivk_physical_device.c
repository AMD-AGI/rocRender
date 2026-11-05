/* SPDX-License-Identifier: MIT */
#include "ivk_private.h"
#include "ivk_entrypoints.h"
#include "ivk_image.h"
#include "vk_format.h"
#include "vk_util.h"
#include "util/os_misc.h"
#include "util/u_math.h"
#include "vulkan/wsi/wsi_common_entrypoints.h"

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
ivk_wsi_proc_addr(VkPhysicalDevice physicalDevice, const char *name)
{
   VK_FROM_HANDLE(ivk_physical_device, pdev, physicalDevice);
   return vk_instance_get_proc_addr_unchecked(pdev->vk.instance, name);
}

static uint64_t
ivk_host_heap_size(void)
{
   uint64_t size = 0, limit = UINT64_MAX;
   os_get_total_physical_memory(&size);
   FILE *file = fopen("/sys/fs/cgroup/memory.max", "r");
   if (!file)
      file = fopen("/sys/fs/cgroup/memory/memory.limit_in_bytes", "r");
   if (file) {
      unsigned long long value;
      if (fscanf(file, "%llu", &value) == 1)
         limit = value;
      fclose(file);
   }
   uint64_t available = size;
   os_get_available_system_memory(&available);
   return os_gpu_heap_size_calculate(MIN3(size, limit, available), 0.75f, NULL);
}

static void
ivk_get_properties(struct ivk_physical_device *pdev, struct ivk_instance *instance)
{
   /* Optional shader features stay disabled until their lowering/execution path
    * is validated. Reporting an API version is not a conformance claim.
    */
   struct vk_properties *p = &pdev->vk.properties;
   *p = (struct vk_properties){
      .maxTransformFeedbackStreams = IR_GS_MAX_STREAMS,
      .maxTransformFeedbackBuffers = 4,
      .maxTransformFeedbackBufferSize = UINT32_MAX,
      .maxTransformFeedbackStreamDataSize = 512,
      .maxTransformFeedbackBufferDataSize = 512,
      .maxTransformFeedbackBufferDataStride = 2048,
      .transformFeedbackQueries = true,
      .transformFeedbackStreamsLinesTriangles = false,
      .transformFeedbackRasterizationStreamSelect = false,
      .transformFeedbackDraw = true,
      .apiVersion = IVK_API_VERSION,
      .driverVersion = vk_get_driver_version(),
      .vendorID = 0x1002,
      .deviceID = pdev->info.pci_device_id,
      .pciDomain = pdev->info.pci_domain, .pciBus = pdev->info.pci_bus,
      .pciDevice = pdev->info.pci_device, .pciFunction = pdev->info.pci_function,
      /* No Khronos-registered Instinct driver ID yet; do not impersonate a
       * registered implementation. See the V2 ledger registration TODO.
       */
      .driverID = 0,
      .deviceType = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
      .maxImageDimension1D = 16384,
      .maxImageDimension2D = 16384,
      .maxImageDimension3D = 2048,
      .maxImageDimensionCube = 16384,
      .maxImageArrayLayers = 2048,
      .maxTexelBufferElements = 1 << 27,
      .maxUniformBufferRange = 65536,
      .maxStorageBufferRange = UINT32_MAX,
      .maxPushConstantsSize = IVK_MAX_PUSH_SIZE,
      .maxMultiviewViewCount = 32,
      .maxMultiviewInstanceIndex = (1u << 27) - 1,
      .maxGeometryCount = (1u << 24) - 1,
      .maxInstanceCount = (1u << 24) - 1,
      .maxPrimitiveCount = (1u << 29) - 1,
      .maxPerStageDescriptorAccelerationStructures = 4096,
      .maxPerStageDescriptorUpdateAfterBindAccelerationStructures = 500000,
      .maxDescriptorSetAccelerationStructures = 32768,
      .maxDescriptorSetUpdateAfterBindAccelerationStructures = 500000,
      .minAccelerationStructureScratchOffsetAlignment = 8,
      .shaderGroupHandleSize = 32,
      .maxRayRecursionDepth = 31,
      .maxShaderGroupStride = 16384,
      .shaderGroupBaseAlignment = 32,
      .shaderGroupHandleAlignment = 16,
      .maxRayDispatchInvocationCount = 1u << 30,
      .maxRayHitAttributeSize = 32,
      .maxMemoryAllocationCount = 4096,
      .maxSamplerAllocationCount = 4000,
      .bufferImageGranularity = 64,
      .maxBoundDescriptorSets = IVK_MAX_SETS,
      .maxPushDescriptors = 32,
      .maxCombinedImageSamplerDescriptorCount = 1,
      .blockTexelViewCompatibleMultipleLayers = false,
      .maxInlineUniformBlockSize = 4096,
      .maxInlineUniformTotalSize = 65536,
      .maxPerSetDescriptors = 500000,
      .maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = 16,
      .maxDescriptorSetUpdateAfterBindInlineUniformBlocks = 16,
      .storageTexelBufferOffsetAlignmentBytes = 16,
      .uniformTexelBufferOffsetAlignmentBytes = 16,
      .maxPerStageDescriptorInlineUniformBlocks = 16,
      .maxDescriptorSetInlineUniformBlocks = 16,
      /* Descriptor sets are address-based and are not limited by the legacy
       * core per-draw descriptor table used by GL. */
      .maxPerStageDescriptorSamplers = 4096,
      .maxPerStageDescriptorUniformBuffers = 4096,
      .maxPerStageDescriptorStorageBuffers = 4096,
      .maxPerStageDescriptorSampledImages = 4096,
      .maxPerStageDescriptorStorageImages = 4096,
      .maxPerStageDescriptorInputAttachments = 4096,
      .maxPerStageResources = 16384,
      .maxDescriptorSetSamplers = 32768,
      .maxDescriptorSetUniformBuffers = 32768,
      .maxDescriptorSetUniformBuffersDynamic = 16,
      .maxDescriptorSetStorageBuffers = 32768,
      .maxDescriptorSetStorageBuffersDynamic = 16,
      .maxDescriptorSetSampledImages = 32768,
      .maxDescriptorSetStorageImages = 32768,
      .maxUpdateAfterBindDescriptorsInAllPools = 1 << 20,
      .maxPerStageDescriptorUpdateAfterBindSamplers = 500000,
      .maxPerStageDescriptorUpdateAfterBindUniformBuffers = 4096,
      .maxPerStageDescriptorUpdateAfterBindStorageBuffers = 500000,
      .maxPerStageDescriptorUpdateAfterBindSampledImages = 500000,
      .maxPerStageDescriptorUpdateAfterBindStorageImages = 500000,
      .maxPerStageDescriptorUpdateAfterBindInputAttachments = 4096,
      .maxPerStageUpdateAfterBindResources = 500000,
      .maxDescriptorSetUpdateAfterBindSamplers = 500000,
      .maxDescriptorSetUpdateAfterBindUniformBuffers = 32768,
      .maxDescriptorSetUpdateAfterBindUniformBuffersDynamic = 16,
      .maxDescriptorSetUpdateAfterBindStorageBuffers = 500000,
      .maxDescriptorSetUpdateAfterBindStorageBuffersDynamic = 16,
      .maxDescriptorSetUpdateAfterBindSampledImages = 500000,
      .maxDescriptorSetUpdateAfterBindStorageImages = 500000,
      .maxDescriptorSetUpdateAfterBindInputAttachments = 32768,
      .maxDescriptorSetInputAttachments = 32768,
      .maxComputeSharedMemorySize = pdev->info.shared_size,
      .maxComputeWorkGroupInvocations = pdev->info.max_threads,
      .maxComputeWorkGroupCount = {pdev->info.grid_size[0], pdev->info.grid_size[1],
                                   pdev->info.grid_size[2]},
      .maxComputeWorkGroupSize = {pdev->info.block_size[0], pdev->info.block_size[1],
                                  pdev->info.block_size[2]},
      .subPixelPrecisionBits = 8,
      .subTexelPrecisionBits = 8,
      .mipmapPrecisionBits = 8,
      .maxMultiDrawCount = 2048,
      .maxVertexAttribDivisor = UINT32_MAX,
      .supportsNonZeroFirstInstance = true,
      .maxTessellationGenerationLevel = 64,
      .maxTessellationPatchSize = 32,
      .maxTessellationControlPerVertexInputComponents = 128,
      .maxTessellationControlPerVertexOutputComponents = 128,
      .maxTessellationControlPerPatchOutputComponents = 120,
      .maxTessellationControlTotalOutputComponents = 32 * 128 + 120,
      .maxTessellationEvaluationInputComponents = 128,
      .maxTessellationEvaluationOutputComponents = 128,
      .maxGeometryShaderInvocations = 32,
      .maxGeometryInputComponents = 128,
      .maxGeometryOutputComponents = 128,
      .maxGeometryOutputVertices = 256,
      .maxGeometryTotalOutputComponents = 1024,
      .maxVertexInputAttributes = 32,
      .maxVertexInputBindings = 32,
      .maxVertexInputAttributeOffset = 2047,
      .maxVertexInputBindingStride = 2048,
      .maxVertexOutputComponents = 128,
      .maxFragmentInputComponents = 128,
      .maxFragmentOutputAttachments = 8,
      .maxFragmentDualSrcAttachments = 1,
      .maxClipDistances = 8,
      .maxCullDistances = 8,
      .maxCombinedClipAndCullDistances = 8,
      .maxFragmentCombinedOutputResources = 128,
      .maxDrawIndexedIndexValue = UINT32_MAX,
      .maxDrawIndirectCount = 65535,
      .minTexelOffset = -8, .maxTexelOffset = 7,
      .minTexelGatherOffset = -8,
      .maxTexelGatherOffset = 7,
      .minInterpolationOffset = -0.5f, .maxInterpolationOffset = 0.4375f,
      .subPixelInterpolationOffsetBits = 4,
      .discreteQueuePriorities = 2,
      .maxSamplerLodBias = 16,
      .maxSamplerAnisotropy = 16,
      .maxViewports = IR_MAX_VIEWPORTS,
      .maxViewportDimensions = {16384, 16384},
      .viewportBoundsRange = {-32768, 32768},
      .viewportSubPixelBits = 8,
      .minMemoryMapAlignment = 64,
      .minTexelBufferOffsetAlignment = 16,
      .minUniformBufferOffsetAlignment = 16,
      .minStorageBufferOffsetAlignment = 16,
      .maxFramebufferWidth = 16384,
      .maxFramebufferHeight = 16384,
      .maxFramebufferLayers = 2048,
      .framebufferColorSampleCounts = IVK_SAMPLE_COUNTS,
      .framebufferIntegerColorSampleCounts = IVK_SAMPLE_COUNTS,
      .framebufferDepthSampleCounts = IVK_SAMPLE_COUNTS,
      .framebufferStencilSampleCounts = IVK_SAMPLE_COUNTS,
      .framebufferNoAttachmentsSampleCounts = IVK_SAMPLE_COUNTS,
      .sampledImageColorSampleCounts = IVK_SAMPLE_COUNTS,
      .sampledImageIntegerSampleCounts = VK_SAMPLE_COUNT_1_BIT,
      .sampledImageDepthSampleCounts = IVK_SAMPLE_COUNTS,
      .sampledImageStencilSampleCounts = IVK_SAMPLE_COUNTS,
      .storageImageSampleCounts = VK_SAMPLE_COUNT_1_BIT,
      .maxColorAttachments = 8,
      /* Core NIR equations use premultiplied colors and uncorrelated overlap. */
      .advancedBlendMaxColorAttachments = 1,
      .advancedBlendIndependentBlend = false,
      .advancedBlendNonPremultipliedSrcColor = false,
      .advancedBlendNonPremultipliedDstColor = false,
      .advancedBlendCorrelatedOverlap = false,
      .advancedBlendAllOperations = false,
      .maxSampleMaskWords = 1,
      .standardSampleLocations = true,
      .dynamicRenderingLocalReadDepthStencilAttachments = true,
      .dynamicRenderingLocalReadMultisampledAttachments = true,
      .earlyFragmentMultisampleCoverageAfterSampleCounting = true,
      .earlyFragmentSampleMaskTestBeforeSampleCounting = true,
      .depthStencilSwizzleOneSupport = true,
      .polygonModePointSize = true,
      .nonStrictSinglePixelWideLinesUseParallelogram = true,
      .nonStrictWideLinesUseParallelogram = true,
      .supportedDepthResolveModes = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT | VK_RESOLVE_MODE_AVERAGE_BIT |
                                   VK_RESOLVE_MODE_MIN_BIT | VK_RESOLVE_MODE_MAX_BIT,
      .supportedStencilResolveModes = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT | VK_RESOLVE_MODE_MIN_BIT | VK_RESOLVE_MODE_MAX_BIT,
      .independentResolveNone = true, .independentResolve = true,
      .timestampPeriod = 1000000.0f / pdev->info.timestamp_khz,
      .timestampComputeAndGraphics = true,
      .pointSizeRange = {1, 256},
      .lineWidthRange = {1, 8},
      .pointSizeGranularity = 1.f / 256.f,
      .lineWidthGranularity = 1.f / 256.f,
      .lineSubPixelPrecisionBits = 8,
      .optimalBufferCopyOffsetAlignment = 16,
      .optimalBufferCopyRowPitchAlignment = 16,
      .nonCoherentAtomSize = 64,
      .shaderSignedZeroInfNanPreserveFloat16 = true,
      .shaderSignedZeroInfNanPreserveFloat32 = true,
      .shaderSignedZeroInfNanPreserveFloat64 = true,
      .shaderRoundingModeRTEFloat16 = true,
      .shaderRoundingModeRTEFloat32 = true,
      .shaderRoundingModeRTEFloat64 = true,
      .shaderDenormPreserveFloat16 = true,
      .shaderDenormPreserveFloat32 = true,
      .shaderDenormPreserveFloat64 = true,
      .subgroupSize = 64,
      .subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
      .subgroupSupportedOperations = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
                                     VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                                     VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
                                     VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT | VK_SUBGROUP_FEATURE_QUAD_BIT |
                                     VK_SUBGROUP_FEATURE_CLUSTERED_BIT |
                                     VK_SUBGROUP_FEATURE_ROTATE_BIT | VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT,
      .minSubgroupSize = 64,
      .maxSubgroupSize = 64,
      .requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT,
      .maxComputeWorkgroupSubgroups = pdev->info.max_threads / 64,
      .maxMemoryAllocationSize = pdev->info.memory_size - IR_HIP_MEMORY_RESERVE_FLOOR,
      .maxBufferSize = pdev->info.memory_size - IR_HIP_MEMORY_RESERVE_FLOOR,
      .maxTimelineSemaphoreValueDifference = UINT64_MAX,
      .robustStorageBufferAccessSizeAlignment = 1,
      .robustUniformBufferAccessSizeAlignment = 1,
      .defaultRobustnessStorageBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
      .defaultRobustnessUniformBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
      .defaultRobustnessVertexInputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
      .defaultRobustnessImages = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS,
      .maxCombinedImageSamplerDescriptorCount = 3,
      .integerDotProduct4x8BitPackedUnsignedAccelerated = true,
      .integerDotProduct4x8BitPackedSignedAccelerated = true,
      .integerDotProductAccumulatingSaturating4x8BitPackedUnsignedAccelerated = true,
      .integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated = true,
   };
   /* ROCm may expose the generic "AMD Radeon Graphics" marketing string for
    * CDNA. The verified MI355 PCI ID is more useful than that fallback.
    */
   const char *name = pdev->info.pci_device_id == 0x75a3 ? "AMD Instinct MI355X" : pdev->info.name;
   snprintf(p->deviceName, sizeof(p->deviceName), "%s (Instinct)", name);
   snprintf(p->driverName, sizeof(p->driverName), "instinct");
   snprintf(p->driverInfo, sizeof(p->driverInfo), "Mesa %s (experimental)", PACKAGE_VERSION);
   memcpy(p->deviceUUID, pdev->info.uuid, VK_UUID_SIZE);
   memcpy(p->driverUUID, instance->driver_uuid, VK_UUID_SIZE);
   memcpy(p->pipelineCacheUUID, instance->driver_uuid, VK_UUID_SIZE);
   memcpy(p->shaderBinaryUUID, instance->driver_uuid, VK_UUID_SIZE);
}

VkResult
ivk_enumerate_physical_devices(struct vk_instance *vk_instance)
{
   struct ivk_instance *instance = container_of(vk_instance, struct ivk_instance, vk);
   uint32_t count;
   if (!ir_hip_enumerate_devices(&count))
      return vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED, "HIP device enumeration failed");

   for (uint32_t i = 0; i < count; i++) {
      struct ir_hip_device_info info;
      if (!ir_hip_get_device_info(i, &info))
         continue;
      struct ivk_physical_device *pdev = vk_zalloc(&instance->vk.alloc, sizeof(*pdev), 8,
                                                  VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
      if (!pdev)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      struct vk_physical_device_dispatch_table dispatch;
      vk_physical_device_dispatch_table_from_entrypoints(&dispatch,
                                                         &ivk_physical_device_entrypoints, true);
      vk_physical_device_dispatch_table_from_entrypoints(&dispatch, &wsi_physical_device_entrypoints, false);
      VkResult result = vk_physical_device_init(&pdev->vk, &instance->vk,
                                               NULL, NULL, NULL, &dispatch);
      if (result != VK_SUCCESS) {
         vk_free(&instance->vk.alloc, pdev);
         return result;
      }
      pdev->info = info;
      /* Both A-high 4444 layouts have real sampled/attachment codecs. Their
       * uniform-texel support is independent of optional storage-image use. */
      pdev->vk.supported_extensions.EXT_4444_formats = true;
      pdev->vk.supported_features.formatA4R4G4B4 = true;
      pdev->vk.supported_features.formatA4B4G4R4 = true;
      pdev->vk.supported_extensions.EXT_memory_budget = true;
      pdev->vk.supported_extensions.EXT_pci_bus_info = true;
      pdev->vk.supported_extensions.KHR_external_memory = true;
      pdev->vk.supported_extensions.KHR_external_memory_fd = true;
      pdev->vk.supported_extensions.KHR_external_semaphore = true;
      pdev->vk.supported_extensions.KHR_external_semaphore_fd = true;
      pdev->vk.supported_extensions.KHR_swapchain = true;
      pdev->vk.supported_extensions.KHR_bind_memory2 = true;
      pdev->vk.supported_extensions.KHR_device_group = true;
      pdev->vk.supported_extensions.KHR_maintenance1 = true;
      pdev->vk.supported_extensions.KHR_maintenance2 = true;
      pdev->vk.supported_extensions.KHR_maintenance3 = true;
      pdev->vk.supported_extensions.KHR_descriptor_update_template = true;
      pdev->vk.supported_extensions.KHR_create_renderpass2 = true;
      pdev->vk.supported_extensions.KHR_relaxed_block_layout = true;
      pdev->vk.supported_extensions.KHR_image_format_list = true;
      pdev->vk.supported_extensions.KHR_shader_float_controls = true;
      pdev->vk.supported_extensions.KHR_spirv_1_4 = true;
      pdev->vk.supported_extensions.KHR_shader_non_semantic_info = true;
      pdev->vk.supported_extensions.KHR_copy_commands2 = true;
      pdev->vk.supported_extensions.KHR_format_feature_flags2 = true;
      pdev->vk.supported_extensions.KHR_driver_properties = true;
      /* Dedicated allocations use the ordinary memory backing; neither images
       * nor buffers require a special allocation class. */
      pdev->vk.supported_extensions.KHR_dedicated_allocation = true;
      pdev->vk.supported_extensions.KHR_get_memory_requirements2 = true;
      pdev->vk.supported_extensions.KHR_map_memory2 = true;
      pdev->vk.supported_extensions.KHR_timeline_semaphore = true;
      pdev->vk.supported_features.timelineSemaphore = true;
      pdev->vk.supported_extensions.KHR_synchronization2 = true;
      pdev->vk.supported_features.synchronization2 = true;
      pdev->vk.supported_extensions.EXT_host_query_reset = true;
      pdev->vk.supported_features.hostQueryReset = true;
      pdev->vk.supported_extensions.EXT_pipeline_creation_cache_control = true;
      pdev->vk.supported_features.pipelineCreationCacheControl = true;
      pdev->vk.supported_extensions.EXT_private_data = true;
      pdev->vk.supported_features.privateData = true;
      pdev->vk.supported_features.occlusionQueryPrecise = true;
      pdev->vk.supported_features.pipelineStatisticsQuery = true;
      pdev->vk.supported_features.sampleRateShading = true;
      pdev->vk.supported_features.alphaToOne = true;
      pdev->vk.supported_extensions.KHR_depth_stencil_resolve = true;
      pdev->vk.supported_features.textureCompressionBC = true;
      pdev->vk.supported_features.samplerAnisotropy = true;
      pdev->vk.supported_features.multiview = true;
      pdev->vk.supported_features.multiviewGeometryShader = true;
      pdev->vk.supported_features.multiviewTessellationShader = true;
      pdev->vk.supported_extensions.KHR_multiview = true;
      pdev->vk.supported_features.geometryShader = true;
      pdev->vk.supported_features.tessellationShader = true;
      pdev->vk.supported_features.shaderTessellationAndGeometryPointSize = true;
      pdev->vk.supported_extensions.EXT_transform_feedback = true;
      pdev->vk.supported_features.transformFeedback = true;
      pdev->vk.supported_features.geometryStreams = true;
      pdev->vk.supported_extensions.EXT_primitives_generated_query = true;
      pdev->vk.supported_features.primitivesGeneratedQuery = true;
      pdev->vk.supported_features.primitivesGeneratedQueryWithRasterizerDiscard = true;
      pdev->vk.supported_features.primitivesGeneratedQueryWithNonZeroStreams = true;
      pdev->vk.supported_features.imageCubeArray = true;
      pdev->vk.supported_features.fragmentStoresAndAtomics = true;
      pdev->vk.supported_features.vertexPipelineStoresAndAtomics = true;
      pdev->vk.supported_features.depthClamp = true;
      pdev->vk.supported_features.depthBounds = true;
      pdev->vk.supported_features.dualSrcBlend = true;
      pdev->vk.supported_features.logicOp = true;
      pdev->vk.supported_features.shaderClipDistance = true;
      pdev->vk.supported_features.shaderCullDistance = true;
      pdev->vk.supported_extensions.EXT_depth_clip_enable = true;
      pdev->vk.supported_features.depthClipEnable = true;
      pdev->vk.supported_extensions.EXT_depth_clip_control = true;
      pdev->vk.supported_features.depthClipControl = true;
      pdev->vk.supported_features.multiViewport = true;
      pdev->vk.supported_features.shaderOutputLayer = true;
      pdev->vk.supported_features.shaderOutputViewportIndex = true;
      pdev->vk.supported_extensions.EXT_shader_viewport_index_layer = true;
      pdev->vk.supported_features.fillModeNonSolid = true;
      pdev->vk.supported_features.shaderDrawParameters = true;
      pdev->vk.supported_extensions.KHR_shader_draw_parameters = true;
      pdev->vk.supported_extensions.EXT_multi_draw = true;
      pdev->vk.supported_features.multiDraw = true;
      pdev->vk.supported_features.multiDrawIndirect = true;
      pdev->vk.supported_features.drawIndirectFirstInstance = true;
      pdev->vk.supported_extensions.KHR_draw_indirect_count = true;
      pdev->vk.supported_features.drawIndirectCount = true;
      pdev->vk.supported_extensions.EXT_vertex_attribute_divisor = true;
      pdev->vk.supported_extensions.KHR_vertex_attribute_divisor = true;
      pdev->vk.supported_features.vertexAttributeInstanceRateDivisor = true;
      pdev->vk.supported_features.vertexAttributeInstanceRateZeroDivisor = true;
      pdev->vk.supported_extensions.EXT_index_type_uint8 = true;
      pdev->vk.supported_extensions.KHR_index_type_uint8 = true;
      pdev->vk.supported_features.indexTypeUint8 = true;
      pdev->vk.supported_extensions.KHR_dynamic_rendering = true;
      pdev->vk.supported_features.dynamicRendering = true;
      pdev->vk.supported_extensions.KHR_dynamic_rendering_local_read = true;
      pdev->vk.supported_features.dynamicRenderingLocalRead = true;
      pdev->vk.supported_extensions.KHR_imageless_framebuffer = true;
      pdev->vk.supported_features.imagelessFramebuffer = true;
      pdev->vk.supported_extensions.EXT_shader_object = true;
      pdev->vk.supported_features.shaderObject = true;
      pdev->vk.supported_extensions.EXT_extended_dynamic_state = true;
      pdev->vk.supported_features.extendedDynamicState = true;
      pdev->vk.supported_extensions.EXT_extended_dynamic_state2 = true;
      pdev->vk.supported_features.extendedDynamicState2 = true;
      pdev->vk.supported_features.extendedDynamicState2PatchControlPoints = true;
      pdev->vk.supported_features.extendedDynamicState3TessellationDomainOrigin = true;
      pdev->vk.supported_features.extendedDynamicState2LogicOp = true;
      pdev->vk.supported_features.extendedDynamicState3LogicOpEnable = true;
      pdev->vk.supported_features.extendedDynamicState3DepthClipEnable = true;
      pdev->vk.supported_features.extendedDynamicState3DepthClipNegativeOneToOne = true;
      pdev->vk.supported_extensions.EXT_extended_dynamic_state3 = true;
      pdev->vk.supported_features.extendedDynamicState3PolygonMode = true;
      pdev->vk.supported_features.extendedDynamicState3RasterizationSamples = true;
      pdev->vk.supported_features.extendedDynamicState3SampleMask = true;
      pdev->vk.supported_features.extendedDynamicState3AlphaToCoverageEnable = true;
      pdev->vk.supported_features.extendedDynamicState3AlphaToOneEnable = true;
      pdev->vk.supported_extensions.EXT_blend_operation_advanced = true;
      /* Tile execution orders primitives and retains each destination update. */
      pdev->vk.supported_features.advancedBlendCoherentOperations = true;
      pdev->vk.supported_features.extendedDynamicState3ColorBlendAdvanced = true;
      pdev->vk.supported_extensions.EXT_vertex_input_dynamic_state = true;
      pdev->vk.supported_features.vertexInputDynamicState = true;
      pdev->vk.supported_extensions.EXT_mutable_descriptor_type = true;
      pdev->vk.supported_features.mutableDescriptorType = true;
      pdev->vk.supported_extensions.EXT_descriptor_indexing = true;
      pdev->vk.supported_features.descriptorIndexing = true;
      pdev->vk.supported_features.runtimeDescriptorArray = true;
      pdev->vk.supported_features.shaderUniformBufferArrayDynamicIndexing = true;
      pdev->vk.supported_features.shaderSampledImageArrayDynamicIndexing = true;
      pdev->vk.supported_features.shaderStorageBufferArrayDynamicIndexing = true;
      pdev->vk.supported_features.shaderStorageImageArrayDynamicIndexing = true;
      pdev->vk.supported_features.shaderUniformTexelBufferArrayDynamicIndexing = true;
      pdev->vk.supported_features.shaderStorageTexelBufferArrayDynamicIndexing = true;
      pdev->vk.supported_features.shaderInputAttachmentArrayDynamicIndexing = true;
      pdev->vk.supported_features.shaderUniformBufferArrayNonUniformIndexing = true;
      pdev->vk.supported_features.shaderSampledImageArrayNonUniformIndexing = true;
      pdev->vk.supported_features.shaderStorageBufferArrayNonUniformIndexing = true;
      pdev->vk.supported_features.shaderStorageImageArrayNonUniformIndexing = true;
      pdev->vk.supported_features.shaderUniformTexelBufferArrayNonUniformIndexing = true;
      pdev->vk.supported_features.shaderStorageTexelBufferArrayNonUniformIndexing = true;
      pdev->vk.supported_features.shaderInputAttachmentArrayNonUniformIndexing = true;
      pdev->vk.supported_features.descriptorBindingUniformBufferUpdateAfterBind = true;
      pdev->vk.supported_features.descriptorBindingSampledImageUpdateAfterBind = true;
      pdev->vk.supported_features.descriptorBindingStorageImageUpdateAfterBind = true;
      pdev->vk.supported_features.descriptorBindingStorageBufferUpdateAfterBind = true;
      pdev->vk.supported_features.descriptorBindingUniformTexelBufferUpdateAfterBind = true;
      pdev->vk.supported_features.descriptorBindingStorageTexelBufferUpdateAfterBind = true;
      pdev->vk.supported_features.descriptorBindingUpdateUnusedWhilePending = true;
      pdev->vk.supported_features.descriptorBindingPartiallyBound = true;
      pdev->vk.supported_features.descriptorBindingVariableDescriptorCount = true;
      pdev->vk.supported_extensions.KHR_zero_initialize_workgroup_memory = true;
      pdev->vk.supported_features.shaderZeroInitializeWorkgroupMemory = true;
      pdev->vk.supported_extensions.KHR_workgroup_memory_explicit_layout = true;
      pdev->vk.supported_features.workgroupMemoryExplicitLayout = true;
      pdev->vk.supported_features.workgroupMemoryExplicitLayoutScalarBlockLayout = true;
      pdev->vk.supported_features.workgroupMemoryExplicitLayout8BitAccess = true;
      pdev->vk.supported_features.workgroupMemoryExplicitLayout16BitAccess = true;
      pdev->vk.supported_extensions.KHR_uniform_buffer_standard_layout = true;
      pdev->vk.supported_features.uniformBufferStandardLayout = true;
      pdev->vk.supported_extensions.EXT_scalar_block_layout = true;
      pdev->vk.supported_features.scalarBlockLayout = true;
      pdev->vk.supported_extensions.KHR_separate_depth_stencil_layouts = true;
      pdev->vk.supported_features.separateDepthStencilLayouts = true;
      pdev->vk.supported_extensions.EXT_shader_demote_to_helper_invocation = true;
      pdev->vk.supported_features.shaderDemoteToHelperInvocation = true;
      pdev->vk.supported_extensions.KHR_shader_terminate_invocation = true;
      pdev->vk.supported_features.shaderTerminateInvocation = true;
      pdev->vk.supported_extensions.KHR_shader_expect_assume = true;
      pdev->vk.supported_features.shaderExpectAssume = true;
      pdev->vk.supported_extensions.KHR_shader_float_controls2 = true;
      pdev->vk.supported_features.shaderFloatControls2 = true;
      pdev->vk.supported_extensions.KHR_line_rasterization = true;
      pdev->vk.supported_features.bresenhamLines = true;
      pdev->vk.supported_features.rectangularLines = true;
      pdev->vk.supported_features.smoothLines = true;
      pdev->vk.supported_features.stippledBresenhamLines = true;
      pdev->vk.supported_features.stippledRectangularLines = true;
      pdev->vk.supported_features.stippledSmoothLines = true;
      pdev->vk.supported_features.wideLines = true;
      pdev->vk.supported_features.largePoints = true;
      pdev->vk.supported_features.extendedDynamicState3LineRasterizationMode = true;
      pdev->vk.supported_features.extendedDynamicState3LineStippleEnable = true;
      pdev->vk.supported_extensions.EXT_color_write_enable = true;
      pdev->vk.supported_features.colorWriteEnable = true;
      pdev->vk.supported_extensions.KHR_push_descriptor = true;
      pdev->vk.supported_features.pushDescriptor = true;
      pdev->vk.supported_extensions.EXT_inline_uniform_block = true;
      pdev->vk.supported_features.inlineUniformBlock = true;
      pdev->vk.supported_features.descriptorBindingInlineUniformBlockUpdateAfterBind = true;
      pdev->vk.supported_extensions.KHR_shader_subgroup_extended_types = true;
      pdev->vk.supported_features.shaderSubgroupExtendedTypes = true;
      pdev->vk.supported_features.subgroupBroadcastDynamicId = true;
      pdev->vk.supported_extensions.KHR_shader_subgroup_rotate = true;
      pdev->vk.supported_features.shaderSubgroupRotate = true;
      pdev->vk.supported_features.shaderSubgroupRotateClustered = true;
      pdev->vk.supported_extensions.EXT_subgroup_size_control = true;
      pdev->vk.supported_features.subgroupSizeControl = true;
      pdev->vk.supported_features.computeFullSubgroups = true;
      pdev->vk.supported_extensions.KHR_maintenance4 = true;
      pdev->vk.supported_features.maintenance4 = true;
      pdev->vk.supported_extensions.KHR_maintenance5 = true;
      pdev->vk.supported_features.maintenance5 = true;
      pdev->vk.supported_extensions.KHR_global_priority = true;
      pdev->vk.supported_features.globalPriorityQuery = true;
      pdev->vk.supported_extensions.KHR_maintenance6 = true;
      pdev->vk.supported_features.maintenance6 = true;
      pdev->vk.supported_extensions.KHR_storage_buffer_storage_class = true;
      pdev->vk.supported_extensions.KHR_16bit_storage = true;
      pdev->vk.supported_extensions.KHR_8bit_storage = true;
      pdev->vk.supported_extensions.KHR_shader_float16_int8 = true;
      pdev->vk.supported_extensions.KHR_buffer_device_address = true;
      pdev->vk.supported_extensions.EXT_robustness2 = true;
      pdev->vk.supported_extensions.KHR_robustness2 = true;
      pdev->vk.supported_features.nullDescriptor = true;
      pdev->vk.supported_features.robustImageAccess2 = true;
      /* Both image pointers and texel fetches validate signed coordinates
       * against the view before address arithmetic. OOB stores/atomics no-op;
       * loads return zero stored components with normal format completion. */
      pdev->vk.supported_extensions.EXT_image_robustness = true;
      pdev->vk.supported_features.variablePointers = true;
      pdev->vk.supported_features.variablePointersStorageBuffer = true;
      pdev->vk.supported_extensions.KHR_variable_pointers = true;
      pdev->vk.supported_features.samplerMirrorClampToEdge = true;
      pdev->vk.supported_extensions.KHR_sampler_mirror_clamp_to_edge = true;
      pdev->vk.supported_features.shaderImageGatherExtended = true;
      pdev->vk.supported_features.fullDrawIndexUint32 = true;
      pdev->vk.supported_features.independentBlend = true;
      pdev->vk.supported_features.depthBiasClamp = true;
      pdev->vk.supported_features.robustImageAccess = true;
      pdev->vk.supported_extensions.EXT_pipeline_robustness = true;
      pdev->vk.supported_features.pipelineRobustness = true;
      pdev->vk.supported_extensions.EXT_shader_atomic_float = true;
      pdev->vk.supported_features.shaderBufferFloat32Atomics = true;
      pdev->vk.supported_features.shaderBufferFloat32AtomicAdd = true;
      pdev->vk.supported_features.shaderSharedFloat32Atomics = true;
      pdev->vk.supported_features.shaderSharedFloat32AtomicAdd = true;
      pdev->vk.supported_features.robustBufferAccess = true;
      pdev->vk.supported_features.robustBufferAccess2 = true;
      pdev->vk.supported_extensions.KHR_acceleration_structure = true;
      pdev->vk.supported_extensions.KHR_ray_query = true;
      pdev->vk.supported_extensions.KHR_ray_tracing_pipeline = true;
      pdev->vk.supported_extensions.KHR_pipeline_library = true;
      pdev->vk.supported_extensions.KHR_deferred_host_operations = true;
      pdev->vk.supported_features.accelerationStructure = true;
      pdev->vk.supported_features.descriptorBindingAccelerationStructureUpdateAfterBind = true;
      pdev->vk.supported_features.rayQuery = true;
      pdev->vk.supported_features.rayTracingPipeline = true;
      pdev->vk.supported_features.rayTracingPipelineTraceRaysIndirect = true;
      pdev->vk.supported_features.rayTraversalPrimitiveCulling = true;
      pdev->vk.supported_features.vulkanMemoryModel = true;
      pdev->vk.supported_features.vulkanMemoryModelDeviceScope = true;
      pdev->vk.supported_extensions.KHR_vulkan_memory_model = true;
      pdev->vk.supported_features.bufferDeviceAddress = true;
      pdev->vk.supported_extensions.KHR_sampler_ycbcr_conversion = true;
      pdev->vk.supported_features.samplerYcbcrConversion = true;
      pdev->vk.supported_extensions.EXT_ycbcr_image_arrays = true;
      pdev->vk.supported_features.ycbcrImageArrays = true;
      pdev->vk.supported_extensions.KHR_shader_integer_dot_product = true;
      pdev->vk.supported_features.shaderIntegerDotProduct = true;
      pdev->vk.supported_features.shaderStorageImageExtendedFormats = true;
      pdev->vk.supported_features.shaderStorageImageReadWithoutFormat = true;
      pdev->vk.supported_features.shaderStorageImageWriteWithoutFormat = true;
      pdev->vk.supported_features.shaderInt64 = true;
      /* 64-bit buffer/shared/image atomics lower to native gfx950 _x2 ops. */
      pdev->vk.supported_extensions.KHR_shader_atomic_int64 = true;
      pdev->vk.supported_features.shaderBufferInt64Atomics = true;
      pdev->vk.supported_features.shaderSharedInt64Atomics = true;
      pdev->vk.supported_extensions.EXT_shader_image_atomic_int64 = true;
      pdev->vk.supported_features.shaderImageInt64Atomics = true;
      pdev->vk.supported_features.shaderInt16 = true;
      pdev->vk.supported_features.shaderInt8 = true;
      pdev->vk.supported_features.shaderFloat16 = true;
      pdev->vk.supported_features.shaderFloat64 = true;
      pdev->vk.supported_features.storageBuffer16BitAccess = true;
      pdev->vk.supported_features.uniformAndStorageBuffer16BitAccess = true;
      pdev->vk.supported_features.storagePushConstant16 = true;
      pdev->vk.supported_features.storageBuffer8BitAccess = true;
      pdev->vk.supported_features.uniformAndStorageBuffer8BitAccess = true;
      pdev->vk.supported_features.storagePushConstant8 = true;
      ivk_get_properties(pdev, instance);
      pdev->timeline_type = vk_sync_timeline_get_type(&ivk_sync_type);
      pdev->sync_types[0] = &ivk_sync_type;
      pdev->sync_types[1] = &pdev->timeline_type.sync;
      pdev->vk.supported_sync_types = pdev->sync_types;
      result = wsi_device_init(&pdev->wsi, ivk_physical_device_to_handle(pdev), ivk_wsi_proc_addr,
                               &instance->vk.alloc, -1, NULL,
                               &(struct wsi_device_options){.sw_device = true});
      if (result != VK_SUCCESS) {
         vk_physical_device_finish(&pdev->vk);
         vk_free(&instance->vk.alloc, pdev);
         return result;
      }
      /* Headless linear images need no external-memory export or blit queue. */
      pdev->wsi.wants_linear = true;
      pdev->vk.wsi_device = &pdev->wsi;
      list_addtail(&pdev->vk.link, &instance->vk.physical_devices.list);
   }
   return VK_SUCCESS;
}

void
ivk_physical_device_destroy(struct vk_physical_device *vk_pdev)
{
   struct ivk_physical_device *pdev = container_of(vk_pdev, struct ivk_physical_device, vk);
   pdev->vk.wsi_device = NULL;
   wsi_device_finish(&pdev->wsi, &pdev->vk.instance->alloc);
   vk_physical_device_finish(&pdev->vk);
   vk_free(&vk_pdev->instance->alloc, pdev);
}

VKAPI_ATTR void VKAPI_CALL
ivk_GetPhysicalDeviceQueueFamilyProperties2(VkPhysicalDevice physicalDevice,
                                            uint32_t *pCount,
                                            VkQueueFamilyProperties2 *pProperties)
{
   VK_OUTARRAY_MAKE_TYPED(VkQueueFamilyProperties2, out, pProperties, pCount);
   for (unsigned family = 0; family < 2; family++) {
      vk_outarray_append_typed(VkQueueFamilyProperties2, &out, p) {
         p->queueFamilyProperties = (VkQueueFamilyProperties){
            .queueFlags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT |
                          (family ? 0 : VK_QUEUE_GRAPHICS_BIT),
            .queueCount = 1, .timestampValidBits = 64,
            .minImageTransferGranularity = {1, 1, 1},
         };
         VkQueueFamilyGlobalPriorityProperties *priority =
            vk_find_struct(p->pNext, QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES);
         if (priority) {
            /* HIP is a compute runtime, not an OS global-priority scheduler.
             * Only its system-default class is honestly exposed. Local queue
             * priority bands remain independently implemented on HIP streams. */
            priority->priorityCount = 1;
            priority->priorities[0] = VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;
         }
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
ivk_GetPhysicalDeviceMemoryProperties2(VkPhysicalDevice physicalDevice,
                                      VkPhysicalDeviceMemoryProperties2 *pProperties)
{
   VK_FROM_HANDLE(ivk_physical_device, pdev, physicalDevice);
   uint64_t host_size = ivk_host_heap_size();
   /* Heap size is stable even before owners exist. Only the budget reflects
    * the dynamic per-kernel scratch reserve, beyond this fixed floor. */
   pProperties->memoryProperties = (VkPhysicalDeviceMemoryProperties){
      .memoryHeapCount = 2,
      .memoryHeaps[0] = {.size = pdev->info.memory_size - IR_HIP_MEMORY_RESERVE_FLOOR, .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT},
      .memoryHeaps[1] = {.size = host_size},
      .memoryTypeCount = 2,
      .memoryTypes[0] = {.propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, .heapIndex = 0},
      /* hipHostMalloc without WriteCombined supplies cacheable host pages;
       * Mapped|Coherent additionally gives fine-grained device visibility. */
      .memoryTypes[1] = {.propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                        VK_MEMORY_PROPERTY_HOST_CACHED_BIT, .heapIndex = 1},
   };
   VkPhysicalDeviceMemoryBudgetPropertiesEXT *budget =
      vk_find_struct(pProperties->pNext, PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT);
   if (budget) {
      memset(budget->heapBudget, 0, sizeof(budget->heapBudget));
      memset(budget->heapUsage, 0, sizeof(budget->heapUsage));
      uint64_t available = pdev->info.memory_size, total = pdev->info.memory_size;
      ir_hip_get_memory_info(pdev->info.ordinal, &available, &total);
      budget->heapUsage[0] = total - MIN2(total, available);
      uint64_t reserve = ir_hip_memory_reserve(pdev->info.ordinal);
      budget->heapBudget[0] = budget->heapUsage[0] + available - MIN2(available, reserve);
      available = host_size;
      os_get_available_system_memory(&available);
      budget->heapBudget[1] = host_size;
      budget->heapUsage[1] = host_size - MIN2(host_size, available);
   }
}

VKAPI_ATTR void VKAPI_CALL
ivk_GetPhysicalDeviceFormatProperties2(VkPhysicalDevice physicalDevice, VkFormat format,
                                      VkFormatProperties2 *pProperties)
{
   VkFormatFeatureFlags2 features = ivk_format_features(format);
   /* R64 texels are raw storage words with no fetch/vertex codec. */
   bool r64 = format == VK_FORMAT_R64_UINT || format == VK_FORMAT_R64_SINT;
   /* Texel fetch only needs a decode codec, not image-store support. Packed16
    * and reordered plain colors decode logical channels in buffer views too. */
   bool texel_fetch = !r64 && ivk_format_to_ir(format) != UINT32_MAX &&
                      !vk_format_is_depth_or_stencil(format) &&
                      !vk_format_is_compressed(format) && !vk_format_is_srgb(format) &&
                      vk_format_get_plane_count(format) == 1;
   VkFormatFeatureFlags2 buffer = texel_fetch ? VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT : 0;
   if (features & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT)
      buffer |= VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT |
                VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
                VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
   if (features & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT)
      buffer |= VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;
   if (!r64 && ivk_format_to_ir(format) != UINT32_MAX && !vk_format_is_depth_or_stencil(format) &&
       !vk_format_is_compressed(format) && !vk_format_is_srgb(format) &&
       format != VK_FORMAT_E5B9G9R9_UFLOAT_PACK32)
      buffer |= VK_FORMAT_FEATURE_2_VERTEX_BUFFER_BIT;
   if (vk_acceleration_struct_vtx_format_supported(format))
      buffer |= VK_FORMAT_FEATURE_2_ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR;
   pProperties->formatProperties = (VkFormatProperties){
      .linearTilingFeatures = features, .optimalTilingFeatures = features, .bufferFeatures = buffer,
   };
   vk_foreach_struct(ext, pProperties->pNext) {
      if (ext->sType == VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3) {
         VkFormatProperties3 *p = (void *)ext;
         p->linearTilingFeatures = p->optimalTilingFeatures = features;
         p->bufferFeatures = buffer;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
ivk_GetPhysicalDeviceSparseImageFormatProperties2(VkPhysicalDevice physicalDevice,
                                                 const VkPhysicalDeviceSparseImageFormatInfo2 *pInfo,
                                                 uint32_t *pCount, VkSparseImageFormatProperties2 *pProperties)
{
   /* Sparse residency is unsupported for every format and tiling. */
   *pCount = 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_GetPhysicalDeviceSurfaceCapabilities2KHR(VkPhysicalDevice physicalDevice,
                                            const VkPhysicalDeviceSurfaceInfo2KHR *pInfo,
                                            VkSurfaceCapabilities2KHR *pCaps)
{
   VkResult result = wsi_GetPhysicalDeviceSurfaceCapabilities2KHR(physicalDevice, pInfo, pCaps);
   if (result == VK_SUCCESS) {
      VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
      /* Every advertised surface format must support the reported usage. */
      pCaps->surfaceCapabilities.supportedUsageFlags &= usage;
      VkImageUsageFlags2CreateInfoKHR *usage2 = vk_find_struct(pCaps->pNext, IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR);
      if (usage2)
         usage2->usage &= usage;
   }
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_GetPhysicalDeviceSurfaceCapabilitiesKHR(VkPhysicalDevice physicalDevice, VkSurfaceKHR surface,
                                           VkSurfaceCapabilitiesKHR *pCaps)
{
   VkPhysicalDeviceSurfaceInfo2KHR info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR, .surface = surface,
   };
   VkSurfaceCapabilities2KHR caps = {.sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR};
   VkResult result = ivk_GetPhysicalDeviceSurfaceCapabilities2KHR(physicalDevice, &info, &caps);
   *pCaps = caps.surfaceCapabilities;
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_GetPhysicalDeviceImageFormatProperties2(VkPhysicalDevice physicalDevice,
                                           const VkPhysicalDeviceImageFormatInfo2 *pInfo,
                                           VkImageFormatProperties2 *pProperties)
{
   pProperties->imageFormatProperties = (VkImageFormatProperties){0};
   if (!ivk_image_usage_supported(pInfo->format, pInfo->usage, pInfo->flags, pInfo->pNext) ||
       (vk_format_get_plane_count(pInfo->format) > 1 &&
        (pInfo->type != VK_IMAGE_TYPE_2D || (pInfo->flags & VK_IMAGE_CREATE_DISJOINT_BIT))) ||
       pInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT ||
       (pInfo->flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT)))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   const VkPhysicalDeviceExternalImageFormatInfo *external =
      vk_find_struct_const(pInfo->pNext, PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO);
   if (external && external->handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   vk_foreach_struct(ext, pProperties->pNext) {
      if (ext->sType == VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES) {
         VkSamplerYcbcrConversionImageFormatProperties *properties = (void *)ext;
         properties->combinedImageSamplerDescriptorCount = vk_format_get_plane_count(pInfo->format);
      }
      if (ext->sType == VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES) {
         VkExternalImageFormatProperties *properties = (void *)ext;
         properties->externalMemoryProperties = (VkExternalMemoryProperties){0};
         if (external)
            properties->externalMemoryProperties = (VkExternalMemoryProperties){
               .externalMemoryFeatures = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT | VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
               .exportFromImportedHandleTypes = external->handleType,
               .compatibleHandleTypes = external->handleType,
            };
      }
   }
   uint32_t dimension = pInfo->type == VK_IMAGE_TYPE_3D ? 2048 : 16384;
   pProperties->imageFormatProperties = (VkImageFormatProperties){
      .maxExtent = {dimension, pInfo->type == VK_IMAGE_TYPE_1D ? 1 : dimension,
                    pInfo->type == VK_IMAGE_TYPE_3D ? dimension : 1},
      .maxMipLevels = pInfo->type == VK_IMAGE_TYPE_3D ? 12 : 15,
      .maxArrayLayers = pInfo->type == VK_IMAGE_TYPE_3D ? 1 : 2048,
      .sampleCounts = ivk_image_sample_counts(pInfo->format, pInfo->type, pInfo->tiling, pInfo->usage, pInfo->flags),
      .maxResourceSize = UINT32_MAX,
   };
   return VK_SUCCESS;
}
