// For tests on this Mac: Vulkan from the driver library named by LOOPMAP_VULKAN_LIB (MoltenVK or SwiftShader, if some
// program on the Mac already brings one). It is only opened, not installed or copied.
#include "../src/vulkan_shim.h"

#include <dlfcn.h>
#include <vulkan/vulkan_core.h>

#include <cstdlib>
#include <cstring>

static PFN_vkGetInstanceProcAddr g_get;
static PFN_vkGetDeviceProcAddr g_device;
static PFN_vkGetPhysicalDeviceFeatures2 g_features;
static PFN_vkCmdCopyBuffer g_copy;
// Faults on request, and the GPU disguised as a Mali (vendor and name), so that ggml's rules for Mali are used:
//   VKT_LOST=<n> the GPU is lost at submission n    VKT_HANG=<n> no wait ends after submission n (the time limit is reached at once)
//   VKT_PIPELINE=<n> pipeline n does not compile    VKT_MEMORY=<n> allocation n fails    VKT_SKIP=<n> dispatch n is not executed (VKT_SKIP_ALL=1: none)
//   VKT_NO_GPU=1    VKT_MALI=1 (2: also subgroups of 16)    VKT_NO_FEATURES=1 the device cannot be created
static int want(const char* n) { const char* v = getenv(n); return v ? atoi(v) : 0; }
static bool at(const char* n, int& count) { return want(n) && ++count >= want(n); }
static int n_lost, n_hang, n_pipe, n_mem, n_skip;
static bool g_lost, g_hang;
#define REAL(n) static PFN_##n real_##n
REAL(vkQueueSubmit); REAL(vkWaitForFences); REAL(vkDeviceWaitIdle); REAL(vkCreateComputePipelines); REAL(vkAllocateMemory); REAL(vkCmdDispatch);
REAL(vkEnumeratePhysicalDevices); REAL(vkGetPhysicalDeviceProperties); REAL(vkGetPhysicalDeviceProperties2); REAL(vkCreateDevice);
static VkResult t_vkQueueSubmit(VkQueue q, uint32_t n, const VkSubmitInfo* s, VkFence f) {
  g_lost |= at("VKT_LOST", n_lost); g_hang |= at("VKT_HANG", n_hang);
  return g_lost ? VK_ERROR_DEVICE_LOST : real_vkQueueSubmit(q, n, s, f);
}
static VkResult t_vkWaitForFences(VkDevice d, uint32_t n, const VkFence* f, VkBool32 a, uint64_t t) {
  return g_lost ? VK_ERROR_DEVICE_LOST : g_hang ? VK_TIMEOUT : real_vkWaitForFences(d, n, f, a, t);
}
static VkResult t_vkDeviceWaitIdle(VkDevice d) { return g_lost ? VK_ERROR_DEVICE_LOST : real_vkDeviceWaitIdle(d); }
static VkResult t_vkCreateComputePipelines(VkDevice d, VkPipelineCache c, uint32_t n, const VkComputePipelineCreateInfo* i, const VkAllocationCallbacks* a, VkPipeline* p) {
  return at("VKT_PIPELINE", n_pipe) ? VK_ERROR_UNKNOWN : real_vkCreateComputePipelines(d, c, n, i, a, p);
}
static VkResult t_vkAllocateMemory(VkDevice d, const VkMemoryAllocateInfo* i, const VkAllocationCallbacks* a, VkDeviceMemory* m) {
  return at("VKT_MEMORY", n_mem) ? VK_ERROR_OUT_OF_DEVICE_MEMORY : real_vkAllocateMemory(d, i, a, m);
}
static void t_vkCmdDispatch(VkCommandBuffer c, uint32_t x, uint32_t y, uint32_t z) { if (!want("VKT_SKIP_ALL") && (!want("VKT_SKIP") || ++n_skip != want("VKT_SKIP"))) real_vkCmdDispatch(c, x, y, z); }
static VkResult t_vkEnumeratePhysicalDevices(VkInstance i, uint32_t* n, VkPhysicalDevice* d) {
  if (want("VKT_NO_GPU")) { *n = 0; return VK_SUCCESS; }
  return real_vkEnumeratePhysicalDevices(i, n, d);
}
static void mali(VkPhysicalDeviceProperties& p) { if (want("VKT_MALI")) { p.vendorID = 0x13b5; strcpy(p.deviceName, "Mali-G710 (disguised)"); } }
static void t_vkGetPhysicalDeviceProperties(VkPhysicalDevice d, VkPhysicalDeviceProperties* p) { real_vkGetPhysicalDeviceProperties(d, p); mali(*p); }
static void t_vkGetPhysicalDeviceProperties2(VkPhysicalDevice d, VkPhysicalDeviceProperties2* p) {
  real_vkGetPhysicalDeviceProperties2(d, p); mali(p->properties);
  if (want("VKT_MALI") < 2) return;  // the disguise is false here: programs made for subgroups of 16 cannot work
  for (auto* x = (VkBaseOutStructure*)p->pNext; x; x = x->pNext) {
    if (x->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES) ((VkPhysicalDeviceSubgroupProperties*)x)->subgroupSize = 16;
    if (x->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES) ((VkPhysicalDeviceVulkan11Properties*)x)->subgroupSize = 16;
    if (x->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES) ((VkPhysicalDeviceDriverProperties*)x)->driverID = VK_DRIVER_ID_ARM_PROPRIETARY;
  }
}
static VkResult t_vkCreateDevice(VkPhysicalDevice d, const VkDeviceCreateInfo* i, const VkAllocationCallbacks* a, VkDevice* o) {
  return want("VKT_NO_FEATURES") ? VK_ERROR_FEATURE_NOT_PRESENT : real_vkCreateDevice(d, i, a, o);
}
static PFN_vkVoidFunction wrap(const char* n, PFN_vkVoidFunction f) {
#define W(x) if (f && !strcmp(n, #x)) { real_##x = (PFN_##x)f; return (PFN_vkVoidFunction)t_##x; }
  W(vkQueueSubmit) W(vkWaitForFences) W(vkDeviceWaitIdle) W(vkCreateComputePipelines) W(vkAllocateMemory) W(vkCmdDispatch)
  W(vkEnumeratePhysicalDevices) W(vkGetPhysicalDeviceProperties) W(vkGetPhysicalDeviceProperties2) W(vkCreateDevice)
  if (f && !strcmp(n, "vkGetPhysicalDeviceProperties2KHR")) { real_vkGetPhysicalDeviceProperties2 = (PFN_vkGetPhysicalDeviceProperties2)f; return (PFN_vkVoidFunction)t_vkGetPhysicalDeviceProperties2; }
  if (!strcmp(n, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)vkGetDeviceProcAddr;
  return f;
}
extern "C" {
PFN_vkVoidFunction vkGetInstanceProcAddr(VkInstance i, const char* n) { return wrap(n, g_get(i, n)); }
PFN_vkVoidFunction vkGetDeviceProcAddr(VkDevice d, const char* n) { return wrap(n, g_device(d, n)); }
void vkGetPhysicalDeviceFeatures2(VkPhysicalDevice d, VkPhysicalDeviceFeatures2* f) { g_features(d, f); }
void vkCmdCopyBuffer(VkCommandBuffer c, VkBuffer a, VkBuffer b, uint32_t n, const VkBufferCopy* r) { g_copy(c, a, b, n, r); }
}
bool lm::open_vulkan(std::string* why) {
  static std::string error = [] {
    const char* p = getenv("LOOPMAP_VULKAN_LIB");
    void* h = p ? dlopen(p, RTLD_NOW | RTLD_LOCAL) : nullptr;
    if (!h) return std::string("no Vulkan library: ") + (p ? dlerror() : "LOOPMAP_VULKAN_LIB is not set");
    g_get = (PFN_vkGetInstanceProcAddr)dlsym(h, "vkGetInstanceProcAddr");
    if (!g_get) g_get = (PFN_vkGetInstanceProcAddr)dlsym(h, "vk_icdGetInstanceProcAddr");
    g_device = (PFN_vkGetDeviceProcAddr)dlsym(h, "vkGetDeviceProcAddr");
    g_features = (PFN_vkGetPhysicalDeviceFeatures2)dlsym(h, "vkGetPhysicalDeviceFeatures2");
    g_copy = (PFN_vkCmdCopyBuffer)dlsym(h, "vkCmdCopyBuffer");
    return std::string(g_get && g_device && g_features && g_copy ? "" : "the Vulkan library lacks functions");
  }();
  if (why) *why = error;
  return error.empty();
}
