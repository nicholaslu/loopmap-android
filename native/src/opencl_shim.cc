// The OpenCL functions ggml calls, forwarded to the phone's own libOpenCL.so, which is opened when the
// GPU is asked for. So the library also loads on phones without OpenCL (linking it would prevent that).
#include "opencl_shim.h"

#include <dlfcn.h>

#include <cstdint>
#include <mutex>
#include <string>

#define FUNCTIONS(X) \
  X(clBuildProgram) \
  X(clCreateBuffer) \
  X(clCreateBufferWithProperties) \
  X(clCreateCommandQueue) \
  X(clCreateContext) \
  X(clCreateImage) \
  X(clCreateKernel) \
  X(clCreateProgramWithBinary) \
  X(clCreateProgramWithSource) \
  X(clCreateSubBuffer) \
  X(clEnqueueBarrierWithWaitList) \
  X(clEnqueueCopyBuffer) \
  X(clEnqueueFillBuffer) \
  X(clEnqueueMapBuffer) \
  X(clEnqueueMarkerWithWaitList) \
  X(clEnqueueNDRangeKernel) \
  X(clEnqueueReadBuffer) \
  X(clEnqueueUnmapMemObject) \
  X(clEnqueueWriteBuffer) \
  X(clFinish) \
  X(clFlush) \
  X(clGetDeviceIDs) \
  X(clGetDeviceInfo) \
  X(clGetEventInfo) \
  X(clGetEventProfilingInfo) \
  X(clGetKernelInfo) \
  X(clGetKernelSubGroupInfo) \
  X(clGetKernelWorkGroupInfo) \
  X(clGetPlatformIDs) \
  X(clGetPlatformInfo) \
  X(clGetProgramBuildInfo) \
  X(clGetProgramInfo) \
  X(clReleaseEvent) \
  X(clReleaseKernel) \
  X(clReleaseMemObject) \
  X(clReleaseProgram) \
  X(clSetKernelArg) \
  X(clWaitForEvents) \

enum {
#define X(n) k_##n,
  FUNCTIONS(X)
#undef X
  kCount
};
extern "C" {
__attribute__((visibility("hidden"))) void* lm_cl_table[kCount];
// Jump to the real function; x16 is free for this at a call. Arguments pass through untouched.
#define X(n)                                                                                         \
  __attribute__((naked, visibility("hidden"))) void n(void) {                                       \
    __asm__("adrp x16, lm_cl_table\n add x16, x16, :lo12:lm_cl_table\n ldr x16, [x16, %0]\n br x16" \
            :: "i"(k_##n * 8));                                                                      \
  }
FUNCTIONS(X)
#undef X
}

namespace {
std::string g_path, g_why;
// Functions that old drivers may lack and that ggml calls only for features it found: they return an error.
int not_available() { return -59; }  // CL_INVALID_OPERATION
void* not_available_ptr(void*, void*, uint64_t, size_t, void*, int* err) { if (err) *err = -59; return nullptr; }

void open_once() {
  void* h = nullptr;
  using Load = void* (*)(const char*);
  Load load = nullptr;
  // On Google's Pixel phones an app may only see libOpenCL-pixel.so, which hands out the functions itself.
  // The same way as TensorFlow Lite's loader; not tested inside an app yet, see docs/integration.md.
  for (const char* p : {"libOpenCL.so", "libOpenCL-pixel.so", "/vendor/lib64/libOpenCL.so", "/system/vendor/lib64/libOpenCL.so"}) {
    if (!(h = dlopen(p, RTLD_NOW | RTLD_LOCAL))) { const char* e = dlerror(); g_why += std::string(g_why.empty() ? "" : "; ") + (e ? e : p); continue; }
    auto enable = (void (*)())dlsym(h, "enableOpenCL");
    load = (Load)dlsym(h, "loadOpenCLPointer");
    if (enable && load) enable(); else load = nullptr;
    g_path = p;
    break;
  }
  if (!h) { g_why = "no OpenCL library: " + g_why; return; }
  static const char* const names[] = {
#define X(n) #n,
      FUNCTIONS(X)
#undef X
  };
  for (int i = 0; i < kCount; ++i) {
    void* f = load ? load(names[i]) : nullptr;
    if (!f) f = dlsym(h, names[i]);
    if (!f && i == k_clCreateBufferWithProperties) f = (void*)not_available_ptr;
    if (!f && i == k_clGetKernelSubGroupInfo) f = (void*)not_available;
    if (!f) { g_why = g_path + " lacks " + names[i]; g_path.clear(); return; }
    lm_cl_table[i] = f;
  }
  g_why.clear();
}
}  // namespace

bool lm::open_opencl(std::string* why) {
  static std::once_flag once;
  std::call_once(once, open_once);
  if (why) *why = g_why;
  return !g_path.empty();
}
const char* lm::opencl_path() { return g_path.c_str(); }
