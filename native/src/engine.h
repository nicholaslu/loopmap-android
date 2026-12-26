// LoopMap's network on ggml. See docs/architecture.md for the names used here.
#pragma once
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "image.h"

struct ggml_backend;
namespace lm {
struct Cancelled {};
struct Pose { double r[9], t[3]; };  // world-to-camera, first image = identity

struct Options {
  std::string model;
  int passes = 2;
  int threads = 0;      // 0 = automatic
  bool gpu = false;     // falls back to the CPU; Info::note says why
  std::string backend = "opencl";  // which GPU interface: opencl, vulkan, or auto = opencl, and vulkan if that fails
  bool must_have_gpu = false;  // internal: no GPU is an error
  bool vk_fast = false;  // Vulkan: allow ggml's matmuls and attention in fp16 and with 8-bit activations; else float32
  int gpu_check = -1;   // compare the GPU with the CPU first: 1 yes, 0 no, -1 all but Adreno with ggml's kernels
  std::string adreno;    // OpenCL on Adreno: ggml = ggml's kernels, own = those of docs/adreno_fast.md or an error, "" = own where the GPU can, else ggml
  // OpenCL on a Mali, or an Adreno with own; on other GPUs they do nothing. -1 or "" = the default, chosen by measurement (docs/mali_fast.md).
  int mali_fuse = -1;    // norm with scale and bias, and the rotary position, in one kernel each: 1
  int gpu_ahead = -1;    // so many graphs, and at most kAheadWork, are given to the GPU before one is waited for: 8. 0 = wait for each
  std::string mali_mm;   // matmul: i8, or f32 (exact)
  std::string mali_fa;   // attention between images: ii (int8), pp (fp16) or ff (exact)
  std::string gpu_cache;  // folder for compiled GPU programs, "" = none
  int chunk = 1024;     // tokens per graph: smaller = less memory
  bool kv_f32 = false;  // keys and values of the global blocks in float32 instead of float16
  bool repack = true;   // CPU: weights in the layout of the fastest kernels
};
struct Info {
  std::string device, backend, cpu, note, weight_type;  // backend: CPU, OpenCL, Vulkan, Metal
  std::string mali_mm, mali_fa;  // the forms used
  double largest_score = 0;  // OpenCL on Mali: the largest attention score where fp16 or int8 was used
  std::string exact_layers;  // layers where it was too large, computed again with the exact form
  std::string check;  // result of the GPU check, "" if it did not run
  int threads = 0;
  double start_s = 0;    // backends started; with OpenCL also the programs every run needs
  double compile_s = 0;  // GPU programs compiled or loaded, inside start, encoder, trunk and head
  int compiled = 0, cached = 0;
  double load_s = 0, encoder_s = 0, trunk_s = 0, head_s = 0;
};
// Called with every intermediate result (tests): name, shape in C order, values.
using Tap = std::function<void(const std::string&, const std::vector<int64_t>&, const std::vector<float>&)>;
using Progress = std::function<void(const char* stage, double fraction)>;

// Images: all w x h, multiples of 16. Throws std::runtime_error or Cancelled.
std::vector<Pose> run(const std::vector<Rgb>& images, const Options& o, const std::atomic<bool>& cancel,
                      const Progress& progress, Info* info, const Tap& tap = nullptr);
int default_threads();
// Tests: f(gpu, cpu) with both backends started as for a run.
void with_gpu(const Options& o, const std::function<void(ggml_backend*, ggml_backend*)>& f);
// Device description, limits and every operation compared with the CPU, as JSON. For tests.
std::string probe(const Options& o);
}  // namespace lm
