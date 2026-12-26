// Opens the phone's libvulkan.so when Vulkan is asked for; the library itself does not need it.
#pragma once
#include <string>
namespace lm { bool open_vulkan(std::string* why); }
