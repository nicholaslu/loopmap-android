// What the phone's OpenCL says about itself.
#include "gpu_check.h"
#ifdef LOOPMAP_OPENCL
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <CL/cl_ext.h>

#include <cstring>

#include "opencl_shim.h"

std::string lm::gpu_info() {
  std::string out;
  auto add = [&](const std::string& k, const std::string& v, bool text) {
    std::string e;
    for (char c : v) { if (c == '"' || c == '\\') e += '\\'; if ((unsigned char)c >= 32) e += c; }
    out += (out.empty() ? "" : ", ") + ("\"" + k + "\": ") + (text ? "\"" + e + "\"" : e);
  };
  std::string why;
  if (!open_opencl(&why)) { add("error", why, true); return out; }
  add("library", opencl_path(), true);
  cl_platform_id p = nullptr; cl_device_id d = nullptr; cl_uint n = 0;
  if (cl_int e = clGetPlatformIDs(1, &p, &n); e || !n) { add("error", "clGetPlatformIDs: " + std::to_string(e), true); return out; }
  if (cl_int e = clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 1, &d, &n); e || !n) { add("error", "clGetDeviceIDs: " + std::to_string(e), true); return out; }
  auto text = [&](const char* k, cl_device_info i) { size_t s = 0; if (clGetDeviceInfo(d, i, 0, nullptr, &s) || !s) return; std::string v(s, 0); clGetDeviceInfo(d, i, s, &v[0], nullptr); add(k, v.c_str(), true); };
  auto number = [&](const char* k, cl_device_info i, auto zero) { auto v = zero; if (!clGetDeviceInfo(d, i, sizeof v, &v, nullptr)) add(k, std::to_string((unsigned long long)v), false); };
  text("device", CL_DEVICE_NAME); text("vendor", CL_DEVICE_VENDOR); text("version", CL_DEVICE_VERSION); text("opencl_c", CL_DEVICE_OPENCL_C_VERSION); text("driver", CL_DRIVER_VERSION);
  number("compute_units", CL_DEVICE_MAX_COMPUTE_UNITS, cl_uint()); number("clock_mhz", CL_DEVICE_MAX_CLOCK_FREQUENCY, cl_uint());
  number("global_memory", CL_DEVICE_GLOBAL_MEM_SIZE, cl_ulong()); number("max_allocation", CL_DEVICE_MAX_MEM_ALLOC_SIZE, cl_ulong());
  number("local_memory", CL_DEVICE_LOCAL_MEM_SIZE, cl_ulong()); number("local_memory_is_global", CL_DEVICE_LOCAL_MEM_TYPE, cl_uint());
  number("max_work_group", CL_DEVICE_MAX_WORK_GROUP_SIZE, size_t()); number("alignment_bits", CL_DEVICE_MEM_BASE_ADDR_ALIGN, cl_uint());
  number("non_uniform_work_groups", CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT, cl_bool());
  number("image2d_width", CL_DEVICE_IMAGE2D_MAX_WIDTH, size_t()); number("image_buffer", CL_DEVICE_IMAGE_MAX_BUFFER_SIZE, size_t());
  // Subgroup size: from a small program, as a driver may choose it per kernel. Not used by the Mali path, only printed.
  cl_int e = 0;
  if (cl_context c = clCreateContext(nullptr, 1, &d, nullptr, nullptr, &e)) {
    for (const char* src : {"#pragma OPENCL EXTENSION cl_khr_subgroups : enable\nkernel void f(global float* x) { x[get_global_id(0)] = sub_group_reduce_add(x[get_global_id(0)]); }",
                            "kernel void f(global float* x) { x[get_global_id(0)] *= 2; }"}) {
      const size_t len = strlen(src);
      cl_program pr = clCreateProgramWithSource(c, 1, (const char**)&src, &len, &e);
      if (e) continue;
      if (!clBuildProgram(pr, 1, &d, "-cl-std=CL3.0", nullptr, nullptr)) {
        if (cl_kernel k = clCreateKernel(pr, "f", &e)) {
          size_t local = 64, s = 0;
          if (strstr(src, "sub_group") && !clGetKernelSubGroupInfo(k, d, CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE, sizeof local, &local, sizeof s, &s, nullptr) && s) add("subgroup_size", std::to_string(s), false);
          if (!strstr(src, "sub_group") && !clGetKernelWorkGroupInfo(k, d, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof s, &s, nullptr)) add("work_group_multiple", std::to_string(s), false);
          clReleaseKernel(k);
        }
      } else if (strstr(src, "sub_group")) add("subgroup_size", "a program with subgroups does not compile", true);
      clReleaseProgram(pr);
    }
    // the shim forwards only what ggml needs, which has no clReleaseContext: one small context stays until the end
  }
  text("extensions", CL_DEVICE_EXTENSIONS);
  return out;
}
#else
std::string lm::gpu_info() { return ""; }
#endif
