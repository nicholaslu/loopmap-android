// Tests ggml's OpenCL program cache with our patch on this Mac's own OpenCL driver (tools/test_cl_cache.sh).
#include <CL/cl.h>
#include <unistd.h>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include "cl-program-cache.h"
#include "ggml.h"
namespace fs = std::filesystem;
extern "C" void ggml_log_internal(ggml_log_level, const char* f, ...) { va_list a; va_start(a, f); vfprintf(stderr, f, a); va_end(a); }
static int bad = 0;
static void check(const char* n, bool ok) { printf("%s  %s\n", ok ? "ok  " : "FAIL", n); bad += !ok; }
int main(int argc, char** argv) {
  const std::string dir = argv[1];
  fs::remove_all(dir);
  setenv("GGML_OPENCL_KERNEL_CACHE_DIR", dir.c_str(), 1);
  cl_platform_id pl; cl_device_id dev; cl_int err;
  if (clGetPlatformIDs(1, &pl, nullptr) || clGetDeviceIDs(pl, CL_DEVICE_TYPE_GPU, 1, &dev, nullptr)) { puts("no OpenCL device"); return 2; }
  cl_context ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
  cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, &err);
  const char* src = "kernel void f(global float* x) { x[get_global_id(0)] = x[get_global_id(0)] * K + 1; }";
  auto st = cl_program_cache_init(dev);
  auto run = [&](cl_program p) { float v[4] = {1, 2, 3, 4}; cl_kernel k = clCreateKernel(p, "f", &err); if (err) return false;
    cl_mem m = clCreateBuffer(ctx, CL_MEM_COPY_HOST_PTR, sizeof v, v, &err); clSetKernelArg(k, 0, sizeof m, &m); size_t n = 4;
    clEnqueueNDRangeKernel(q, k, 1, nullptr, &n, nullptr, 0, nullptr, nullptr); clEnqueueReadBuffer(q, m, CL_TRUE, 0, sizeof v, v, 0, nullptr, nullptr);
    return v[0] == 4 && v[3] == 13; };
  auto load = [&](const char* s, const char* o) { return cl_program_cache_try_load(st, ctx, dev, s, o); };
  check("the cache is empty at first", !load(src, "-DK=3"));
  size_t len = strlen(src); cl_program p = clCreateProgramWithSource(ctx, 1, &src, &len, &err); err = clBuildProgram(p, 0, nullptr, "-DK=3", nullptr, nullptr);
  check("compiled program computes", err == 0 && run(p));
  cl_program_cache_try_save(st, p, dev, src, "-DK=3");
  std::string file; int n = 0; for (auto& e : fs::directory_iterator(dir)) { file = e.path(); ++n; }
  check("one file written", n == 1);
  p = load(src, "-DK=3"); check("cached program computes the same", p && run(p));
  check("other options are not mixed up", !load(src, "-DK=4"));
  check("another source is not mixed up", !load("kernel void g() {}", "-DK=3"));
  std::string good; { std::ifstream f(file, std::ios::binary); good.assign(std::istreambuf_iterator<char>(f), {}); }
  auto put = [&](std::string s) { std::ofstream(file, std::ios::binary | std::ios::trunc) << s; return !load(src, "-DK=3"); };
  std::string s = good; s[good.size() / 2] ^= 1; check("one changed bit is refused", put(s));
  check("cut in half is refused", put(good.substr(0, good.size() / 2)));
  check("header only is refused", put(good.substr(0, 48)));
  check("empty file is refused", put(""));
  check("zeros are refused", put(std::string(good.size(), 0)));
  s = good; s[8] = 2; check("older format is refused", put(s));
  s = good; std::string old = st.key_suffix; st.key_suffix[0] ^= 1; put(good); check("another device or driver is a miss", !load(src, "-DK=3")); st.key_suffix = old;
  p = load(src, "-DK=3"); check("the good file works again", p && run(p));
  setenv("GGML_OPENCL_KERNEL_CACHE_DIR", "/dev/null/x", 1); auto none = cl_program_cache_init(dev); check("a folder that cannot be made turns the cache off", none.dir.empty());
  fs::remove_all(dir); return bad;
}
