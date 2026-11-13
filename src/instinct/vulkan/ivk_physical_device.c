/* SPDX-License-Identifier: MIT */
#include "ivk_private.h"
#include "ir_target.h"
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

static const struct vk_device_extension_table ivk_device_extensions = {
   /* Both A-high 4444 layouts have real sampled/attachment codecs. Their
    * uniform-texel support is independent of optional storage-image use. */
   .EXT_4444_formats = true,
   .EXT_memory_budget = true,
   .EXT_pci_bus_info = true,
   .KHR_external_memory = true,
   .KHR_external_memory_fd = true,
   .KHR_external_semaphore = true,
   .KHR_external_semaphore_fd = true,
   .KHR_swapchain = true,
   .KHR_bind_memory2 = true,
   .KHR_device_group = true,
   .KHR_maintenance1 = true,
   .KHR_maintenance2 = true,
   .KHR_maintenance3 = true,
   .KHR_descriptor_update_template = true,
   .KHR_create_renderpass2 = true,
   .KHR_relaxed_block_layout = true,
   .KHR_image_format_list = true,
   .KHR_shader_float_controls = true,
   .KHR_spirv_1_4 = true,
   .KHR_shader_non_semantic_info = true,
   .KHR_copy_commands2 = true,
   .KHR_format_feature_flags2 = true,
   .KHR_driver_properties = true,
   /* Dedicated allocations use the ordinary memory backing; neither images
    * nor buffers require a special allocation class. */
   .KHR_dedicated_allocation = true,
   .KHR_get_memory_requirements2 = true,
   .KHR_map_memory2 = true,
   .KHR_timeline_semaphore = true,
   .KHR_synchronization2 = true,
   .EXT_host_query_reset = true,
   .EXT_pipeline_creation_cache_control = true,
   .EXT_private_data = true,
   .KHR_depth_stencil_resolve = true,
   .KHR_multiview = true,
   .EXT_transform_feedback = true,
   .EXT_primitives_generated_query = true,
   .EXT_depth_clip_enable = true,
   .EXT_depth_clip_control = true,
   .EXT_shader_viewport_index_layer = true,
   .KHR_shader_draw_parameters = true,
   .EXT_multi_draw = true,
   .KHR_draw_indirect_count = true,
   .EXT_vertex_attribute_divisor = true,
   .KHR_vertex_attribute_divisor = true,
   .EXT_index_type_uint8 = true,
   .KHR_index_type_uint8 = true,
   .KHR_dynamic_rendering = true,
   .KHR_dynamic_rendering_local_read = true,
   .KHR_imageless_framebuffer = true,
   .EXT_shader_object = true,
   .EXT_extended_dynamic_state = true,
   .EXT_extended_dynamic_state2 = true,
   .EXT_extended_dynamic_state3 = true,
   .EXT_blend_operation_advanced = true,
   .EXT_vertex_input_dynamic_state = true,
   .EXT_mutable_descriptor_type = true,
   .EXT_descriptor_indexing = true,
   .KHR_zero_initialize_workgroup_memory = true,
   .KHR_workgroup_memory_explicit_layout = true,
   .KHR_uniform_buffer_standard_layout = true,
   .EXT_scalar_block_layout = true,
   .KHR_separate_depth_stencil_layouts = true,
   .EXT_shader_demote_to_helper_invocation = true,
   .KHR_shader_terminate_invocation = true,
   .KHR_shader_expect_assume = true,
   .KHR_shader_float_controls2 = true,
   .KHR_line_rasterization = true,
   .EXT_color_write_enable = true,
   .KHR_push_descriptor = true,
   .EXT_inline_uniform_block = true,
   .KHR_shader_subgroup_extended_types = true,
   .KHR_shader_subgroup_rotate = true,
   .EXT_subgroup_size_control = true,
   .KHR_maintenance4 = true,
   .KHR_maintenance5 = true,
   .KHR_global_priority = true,
   .KHR_maintenance6 = true,
   .KHR_storage_buffer_storage_class = true,
   .KHR_16bit_storage = true,
   .KHR_8bit_storage = true,
   .KHR_shader_float16_int8 = true,
   .KHR_buffer_device_address = true,
   .EXT_robustness2 = true,
   .KHR_robustness2 = true,
   /* Both image pointers and texel fetches validate signed coordinates
    * against the view before address arithmetic. OOB stores/atomics no-op;
    * loads return zero stored components with normal format completion. */
   .EXT_image_robustness = true,
   .KHR_variable_pointers = true,
   .KHR_sampler_mirror_clamp_to_edge = true,
   .EXT_pipeline_robustness = true,
   .EXT_shader_atomic_float = true,
   .KHR_acceleration_structure = true,
   .KHR_ray_query = true,
   .KHR_ray_tracing_pipeline = true,
   /* vk_spirv_to_nir derives ShaderClockKHR from this extension. */
   .KHR_shader_clock = true,
   .KHR_pipeline_library = true,
   .KHR_deferred_host_operations = true,
   .KHR_vulkan_memory_model = true,
   .KHR_sampler_ycbcr_conversion = true,
   .EXT_ycbcr_image_arrays = true,
   .KHR_shader_integer_dot_product = true,
   /* 64-bit buffer/shared/image atomics lower to native CDNA _x2 ops. */
   .KHR_shader_atomic_int64 = true,
   .EXT_shader_image_atomic_int64 = true,
};

static void
ivk_get_features(struct ivk_physical_device *pdev, struct vk_features *f)
{
   *f = (struct vk_features){
      .formatA4R4G4B4 = true,
      .formatA4B4G4R4 = true,
      .timelineSemaphore = true,
      .synchronization2 = true,
      .hostQueryReset = true,
      .pipelineCreationCacheControl = true,
      .privateData = true,
      .occlusionQueryPrecise = true,
      .pipelineStatisticsQuery = true,
      .sampleRateShading = true,
      .alphaToOne = true,
      .textureCompressionBC = true,
      .samplerAnisotropy = true,
      .multiview = true,
      .multiviewGeometryShader = true,
      .multiviewTessellationShader = true,
      .geometryShader = true,
      .tessellationShader = true,
      .shaderTessellationAndGeometryPointSize = true,
      .transformFeedback = true,
      .geometryStreams = true,
      .primitivesGeneratedQuery = true,
      .primitivesGeneratedQueryWithRasterizerDiscard = true,
      .primitivesGeneratedQueryWithNonZeroStreams = true,
      .imageCubeArray = true,
      .fragmentStoresAndAtomics = true,
      .vertexPipelineStoresAndAtomics = true,
      .depthClamp = true,
      .depthBounds = true,
      .dualSrcBlend = true,
      .logicOp = true,
      .shaderClipDistance = true,
      .shaderCullDistance = true,
      .depthClipEnable = true,
      .depthClipControl = true,
      .multiViewport = true,
      .shaderOutputLayer = true,
      .shaderOutputViewportIndex = true,
      .fillModeNonSolid = true,
      .shaderDrawParameters = true,
      .multiDraw = true,
      .multiDrawIndirect = true,
      .drawIndirectFirstInstance = true,
      .drawIndirectCount = true,
      .vertexAttributeInstanceRateDivisor = true,
      .vertexAttributeInstanceRateZeroDivisor = true,
      .indexTypeUint8 = true,
      .dynamicRendering = true,
      .dynamicRenderingLocalRead = true,
      .imagelessFramebuffer = true,
      .shaderObject = true,
      .extendedDynamicState = true,
      .extendedDynamicState2 = true,
      .extendedDynamicState2PatchControlPoints = true,
      .extendedDynamicState3TessellationDomainOrigin = true,
      .extendedDynamicState2LogicOp = true,
      .extendedDynamicState3LogicOpEnable = true,
      .extendedDynamicState3DepthClipEnable = true,
      .extendedDynamicState3DepthClipNegativeOneToOne = true,
      .extendedDynamicState3PolygonMode = true,
      .extendedDynamicState3RasterizationSamples = true,
      .extendedDynamicState3SampleMask = true,
      .extendedDynamicState3AlphaToCoverageEnable = true,
      .extendedDynamicState3AlphaToOneEnable = true,
      /* Tile execution orders primitives and retains each destination update. */
      .advancedBlendCoherentOperations = true,
      .extendedDynamicState3ColorBlendAdvanced = true,
      .vertexInputDynamicState = true,
      .mutableDescriptorType = true,
      .descriptorIndexing = true,
      .runtimeDescriptorArray = true,
      .shaderUniformBufferArrayDynamicIndexing = true,
      .shaderSampledImageArrayDynamicIndexing = true,
      .shaderStorageBufferArrayDynamicIndexing = true,
      .shaderStorageImageArrayDynamicIndexing = true,
      .shaderUniformTexelBufferArrayDynamicIndexing = true,
      .shaderStorageTexelBufferArrayDynamicIndexing = true,
      .shaderInputAttachmentArrayDynamicIndexing = true,
      .shaderUniformBufferArrayNonUniformIndexing = true,
      .shaderSampledImageArrayNonUniformIndexing = true,
      .shaderStorageBufferArrayNonUniformIndexing = true,
      .shaderStorageImageArrayNonUniformIndexing = true,
      .shaderUniformTexelBufferArrayNonUniformIndexing = true,
      .shaderStorageTexelBufferArrayNonUniformIndexing = true,
      .shaderInputAttachmentArrayNonUniformIndexing = true,
      .descriptorBindingUniformBufferUpdateAfterBind = true,
      .descriptorBindingSampledImageUpdateAfterBind = true,
      .descriptorBindingStorageImageUpdateAfterBind = true,
      .descriptorBindingStorageBufferUpdateAfterBind = true,
      .descriptorBindingUniformTexelBufferUpdateAfterBind = true,
      .descriptorBindingStorageTexelBufferUpdateAfterBind = true,
      .descriptorBindingUpdateUnusedWhilePending = true,
      .descriptorBindingPartiallyBound = true,
      .descriptorBindingVariableDescriptorCount = true,
      .shaderZeroInitializeWorkgroupMemory = true,
      .workgroupMemoryExplicitLayout = true,
      .workgroupMemoryExplicitLayoutScalarBlockLayout = true,
      .workgroupMemoryExplicitLayout8BitAccess = true,
      .workgroupMemoryExplicitLayout16BitAccess = true,
      .uniformBufferStandardLayout = true,
      .scalarBlockLayout = true,
      .separateDepthStencilLayouts = true,
      .shaderDemoteToHelperInvocation = true,
      .shaderTerminateInvocation = true,
      .shaderExpectAssume = true,
      .shaderFloatControls2 = true,
      .bresenhamLines = true,
      .rectangularLines = true,
      .smoothLines = true,
      .stippledBresenhamLines = true,
      .stippledRectangularLines = true,
      .stippledSmoothLines = true,
      .wideLines = true,
      .largePoints = true,
      .extendedDynamicState3LineRasterizationMode = true,
      .extendedDynamicState3LineStippleEnable = true,
      .colorWriteEnable = true,
      .pushDescriptor = true,
      .inlineUniformBlock = true,
      .descriptorBindingInlineUniformBlockUpdateAfterBind = true,
      .shaderSubgroupExtendedTypes = true,
      .subgroupBroadcastDynamicId = true,
      .shaderSubgroupRotate = true,
      .shaderSubgroupRotateClustered = true,
      .subgroupSizeControl = true,
      .computeFullSubgroups = true,
      .maintenance4 = true,
      .maintenance5 = true,
      .globalPriorityQuery = true,
      .maintenance6 = true,
      .nullDescriptor = true,
      .robustImageAccess2 = true,
      .variablePointers = true,
      .variablePointersStorageBuffer = true,
      .samplerMirrorClampToEdge = true,
      .shaderImageGatherExtended = true,
      .fullDrawIndexUint32 = true,
      .independentBlend = true,
      .depthBiasClamp = true,
      .robustImageAccess = true,
      .pipelineRobustness = true,
      .shaderBufferFloat32Atomics = true,
      .shaderBufferFloat32AtomicAdd = true,
      .shaderSharedFloat32Atomics = true,
      .shaderSharedFloat32AtomicAdd = true,
      .robustBufferAccess = true,
      .robustBufferAccess2 = true,
      .accelerationStructure = true,
      .descriptorBindingAccelerationStructureUpdateAfterBind = true,
      .rayQuery = true,
      .rayTracingPipeline = true,
      .shaderSubgroupClock = true,
      .shaderDeviceClock = true,
      .rayTracingPipelineTraceRaysIndirect = true,
      .rayTraversalPrimitiveCulling = true,
      .vulkanMemoryModel = true,
      .vulkanMemoryModelDeviceScope = true,
      .bufferDeviceAddress = true,
      .samplerYcbcrConversion = true,
      .ycbcrImageArrays = true,
      .shaderIntegerDotProduct = true,
      .shaderStorageImageExtendedFormats = true,
      .shaderStorageImageReadWithoutFormat = true,
      .shaderStorageImageWriteWithoutFormat = true,
      .shaderInt64 = true,
      .shaderBufferInt64Atomics = true,
      .shaderSharedInt64Atomics = true,
      .shaderImageInt64Atomics = true,
      .shaderInt16 = true,
      .shaderInt8 = true,
      .shaderFloat16 = true,
      .shaderFloat64 = true,
      .storageBuffer16BitAccess = true,
      .uniformAndStorageBuffer16BitAccess = true,
      .storagePushConstant16 = true,
      .storageBuffer8BitAccess = true,
      .uniformAndStorageBuffer8BitAccess = true,
      .storagePushConstant8 = true,
   };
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
       * registered implementation. */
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
      .subgroupSize = pdev->info.subgroup_size,
      .subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
      .subgroupSupportedOperations = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
                                     VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                                     VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
                                     VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT | VK_SUBGROUP_FEATURE_QUAD_BIT |
                                     VK_SUBGROUP_FEATURE_CLUSTERED_BIT |
                                     VK_SUBGROUP_FEATURE_ROTATE_BIT | VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT,
      .minSubgroupSize = pdev->info.subgroup_size,
      .maxSubgroupSize = pdev->info.subgroup_size,
      .requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT,
      .maxComputeWorkgroupSubgroups = pdev->info.max_threads / pdev->info.subgroup_size,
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
   const char *name = ir_target_marketing_name(pdev->info.pci_device_id);
   if (!name)
      name = pdev->info.name;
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
      pdev->vk.supported_extensions = ivk_device_extensions;
      ivk_get_features(pdev, &pdev->vk.supported_features);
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
