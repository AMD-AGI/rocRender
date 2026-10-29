/* SPDX-License-Identifier: MIT */
#include "ivk_private.h"
#include "ivk_entrypoints.h"
#include "util/build_id.h"
#include "util/mesa-blake3.h"
#include "vulkan/wsi/wsi_common_entrypoints.h"

static const struct vk_instance_extension_table ivk_instance_extensions = {
   .KHR_device_group_creation = true,
   .KHR_external_fence_capabilities = true,
   .KHR_external_memory_capabilities = true,
   .KHR_external_semaphore_capabilities = true,
   .KHR_get_physical_device_properties2 = true,
   .EXT_debug_report = true,
   .EXT_debug_utils = true,
   .KHR_surface = true,
   .KHR_get_surface_capabilities2 = true,
   .KHR_surface_protected_capabilities = true,
   .EXT_headless_surface = true,
#ifdef VK_USE_PLATFORM_XCB_KHR
   .KHR_xcb_surface = true,
#endif
#ifdef VK_USE_PLATFORM_XLIB_KHR
   .KHR_xlib_surface = true,
#endif
};

VKAPI_ATTR VkResult VKAPI_CALL
ivk_EnumerateInstanceVersion(uint32_t *pApiVersion)
{
   *pApiVersion = IVK_API_VERSION;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_EnumerateInstanceExtensionProperties(const char *pLayerName,
                                       uint32_t *pPropertyCount,
                                       VkExtensionProperties *pProperties)
{
   if (pLayerName)
      return VK_ERROR_LAYER_NOT_PRESENT;
   return vk_enumerate_instance_extension_properties(&ivk_instance_extensions,
                                                     pPropertyCount, pProperties);
}

VKAPI_ATTR VkResult VKAPI_CALL
ivk_CreateInstance(const VkInstanceCreateInfo *pCreateInfo,
                   const VkAllocationCallbacks *pAllocator,
                   VkInstance *pInstance)
{
   if (!pAllocator)
      pAllocator = vk_default_allocator();
   struct ivk_instance *instance = vk_zalloc(pAllocator, sizeof(*instance), 8,
                                            VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!instance)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   struct vk_instance_dispatch_table dispatch;
   vk_instance_dispatch_table_from_entrypoints(&dispatch,
                                               &ivk_instance_entrypoints, true);
   vk_instance_dispatch_table_from_entrypoints(&dispatch, &wsi_instance_entrypoints, false);
   VkResult result = vk_instance_init(&instance->vk, &ivk_instance_extensions,
                                      &dispatch, pCreateInfo, pAllocator);
   if (result != VK_SUCCESS) {
      vk_free(pAllocator, instance);
      return result;
   }

   instance->vk.physical_devices.enumerate = ivk_enumerate_physical_devices;
   instance->vk.physical_devices.destroy = ivk_physical_device_destroy;
   const struct build_id_note *note = build_id_find_nhdr_for_addr(ivk_CreateInstance);
   if (!note) {
      vk_instance_finish(&instance->vk);
      vk_free(pAllocator, instance);
      return vk_errorf(NULL, VK_ERROR_INITIALIZATION_FAILED, "Missing driver build ID");
   }
   blake3_hash hash;
   _mesa_blake3_compute(build_id_data(note), build_id_length(note), hash);
   memcpy(instance->driver_uuid, hash, VK_UUID_SIZE);
   *pInstance = ivk_instance_to_handle(instance);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ivk_DestroyInstance(VkInstance _instance, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(ivk_instance, instance, _instance);
   if (!instance)
      return;
   vk_instance_finish(&instance->vk);
   vk_free(&instance->vk.alloc, instance);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
ivk_GetInstanceProcAddr(VkInstance _instance, const char *pName)
{
   VK_FROM_HANDLE(ivk_instance, instance, _instance);
   return vk_instance_get_proc_addr(instance ? &instance->vk : NULL,
                                    &ivk_instance_entrypoints, pName);
}

PUBLIC VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName)
{
   return ivk_GetInstanceProcAddr(instance, pName);
}
