// The Vulkan functions ggml calls directly, forwarded to the phone's own libvulkan.so. It gets all others from these.
#include "vulkan_shim.h"

#include <dlfcn.h>

#include <mutex>

#define FUNCTIONS(X) \
  X(vkGetInstanceProcAddr) \
  X(vkGetDeviceProcAddr) \
  X(vkGetPhysicalDeviceFeatures2) \
  X(vkCmdCopyBuffer)

enum {
#define X(n) k_##n,
  FUNCTIONS(X)
#undef X
  kCount
};
extern "C" {
__attribute__((visibility("hidden"))) void* lm_vk_table[kCount];
#define X(n)                                                                                         \
  __attribute__((naked, visibility("hidden"))) void n(void) {                                       \
    __asm__("adrp x16, lm_vk_table\n add x16, x16, :lo12:lm_vk_table\n ldr x16, [x16, %0]\n br x16" \
            :: "i"(k_##n * 8));                                                                      \
  }
FUNCTIONS(X)
#undef X
}

bool lm::open_vulkan(std::string* why) {
  static std::once_flag once;
  static std::string error;
  std::call_once(once, [] {
    void* h = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!h) { const char* e = dlerror(); error = std::string("no Vulkan library: ") + (e ? e : ""); return; }
    static const char* const names[] = {
#define X(n) #n,
        FUNCTIONS(X)
#undef X
    };
    for (int i = 0; i < kCount; ++i)
      if (!(lm_vk_table[i] = dlsym(h, names[i]))) { error = std::string("libvulkan.so lacks ") + names[i]; return; }
  });
  if (why) *why = error;
  return error.empty();
}
