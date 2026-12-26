#pragma once
#include <string>
namespace lm {
bool open_opencl(std::string* why = nullptr);  // false: no usable OpenCL on this phone, and why
const char* opencl_path();                     // the library that was opened
}
