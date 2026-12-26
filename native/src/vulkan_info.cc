// What the phone's Vulkan says about itself.
#include "gpu_check.h"
#ifdef LOOPMAP_VULKAN
#include <vulkan/vulkan_core.h>

#include "vulkan_shim.h"

std::string lm::vulkan_info() {
  std::string out;
  auto add = [&](const std::string& k, const std::string& v, bool text) {
    std::string e;
    for (char c : v) { if (c == '"' || c == '\\') e += '\\'; if ((unsigned char)c >= 32) e += c; }
    out += (out.empty() ? "" : ", ") + ("\"" + k + "\": ") + (text ? "\"" + e + "\"" : e);
  };
  auto num = [&](const char* k, unsigned long long v) { add(k, std::to_string(v), false); };
  auto version = [](uint32_t v) { return std::to_string(VK_API_VERSION_MAJOR(v)) + "." + std::to_string(VK_API_VERSION_MINOR(v)) + "." + std::to_string(VK_API_VERSION_PATCH(v)); };
  std::string why;
  if (!open_vulkan(&why)) { add("error", why, true); return out; }
  VkInstance in = VK_NULL_HANDLE;
#define GET(n) auto n = (PFN_##n)vkGetInstanceProcAddr(in, #n)
  GET(vkCreateInstance);
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.apiVersion = VK_API_VERSION_1_2;
  VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ci.pApplicationInfo = &app;
  if (VkResult r = vkCreateInstance ? vkCreateInstance(&ci, nullptr, &in) : VK_ERROR_INITIALIZATION_FAILED) { add("error", "vkCreateInstance: " + std::to_string(r), true); return out; }
  GET(vkDestroyInstance); GET(vkEnumeratePhysicalDevices); GET(vkGetPhysicalDeviceProperties); GET(vkGetPhysicalDeviceProperties2);
  GET(vkGetPhysicalDeviceMemoryProperties); GET(vkEnumerateDeviceExtensionProperties);
  uint32_t n = 1;
  VkPhysicalDevice d = VK_NULL_HANDLE;
  vkEnumeratePhysicalDevices(in, &n, &d);
  if (!d) { add("error", "no device", true); vkDestroyInstance(in, nullptr); return out; }
  VkPhysicalDeviceProperties p1;
  vkGetPhysicalDeviceProperties(d, &p1);
  add("device", p1.deviceName, true); add("version", version(p1.apiVersion), true);
  num("vendor_id", p1.vendorID); num("driver_version", p1.driverVersion);
  if (p1.apiVersion >= VK_API_VERSION_1_2) {
    VkPhysicalDeviceVulkan12Properties v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    VkPhysicalDeviceVulkan11Properties v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES, &v12};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &v11};
    vkGetPhysicalDeviceProperties2(d, &p2);
    add("driver", std::string(v12.driverName) + " " + v12.driverInfo, true);
    num("subgroup_size", v11.subgroupSize); num("subgroup_operations", v11.subgroupSupportedOperations); num("max_allocation", v11.maxMemoryAllocationSize);
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
    vkGetPhysicalDeviceFeatures2(d, &f2);
    num("storage_16bit", f11.storageBuffer16BitAccess); num("fp16", f12.shaderFloat16); num("int8", f12.shaderInt8); num("timeline_semaphore", f12.timelineSemaphore);
    num("robust_buffer_access", f2.features.robustBufferAccess);
  }
  num("max_storage_buffer", p1.limits.maxStorageBufferRange); num("storage_alignment", p1.limits.minStorageBufferOffsetAlignment);
  num("shared_memory", p1.limits.maxComputeSharedMemorySize); num("max_work_group", p1.limits.maxComputeWorkGroupInvocations);
  num("max_work_group_x", p1.limits.maxComputeWorkGroupSize[0]); num("push_constants", p1.limits.maxPushConstantsSize);
  VkPhysicalDeviceMemoryProperties m;
  vkGetPhysicalDeviceMemoryProperties(d, &m);
  for (uint32_t i = 0; i < m.memoryHeapCount; ++i) num(("heap" + std::to_string(i)).c_str(), m.memoryHeaps[i].size);
  n = 0;
  vkEnumerateDeviceExtensionProperties(d, nullptr, &n, nullptr);
  std::vector<VkExtensionProperties> x(n);
  vkEnumerateDeviceExtensionProperties(d, nullptr, &n, x.data());
  std::string names;
  for (auto& e : x) names += (names.empty() ? "" : " ") + std::string(e.extensionName);
  add("extensions", names, true);
  vkDestroyInstance(in, nullptr);
  return out;
}
#else
std::string lm::vulkan_info() { return ""; }
#endif
