// Compares the GPU with exact float32 arithmetic on the CPU, for the operations and shapes LoopMap uses.
#pragma once
#include <functional>
#include <string>
#include <vector>
#include "ggml-backend.h"
namespace lm {
constexpr double kGpuLimit = 1e-3;  // relative error (L2) of one operation, as in the stage test
struct GpuCheck { std::string name; double relative, largest; bool on_gpu; double seconds = 0, limit = kGpuLimit; };
// The limit is larger only on a Mali, whose forms are faster than exact (docs/mali_fast.md). Matmul with tokens rounded to 8 bits: 1.25 times the
// error of the CPU's own q4_0 x q8_0 matmul on the same numbers. Attention between images in fp16: kHalfLimit; in int8: 1.25 times what the same
// rounding, computed here in float32, costs on the same numbers, and the GPU must agree with that rounded result within kHalfLimit.
// This shows that the GPU does what it should; that int8 is good enough for the network was tested with the poses. Scores in fp16 or int8
// are good only while they are small: the largest is measured in every layer, and above kLargestScore the layer is computed again in float32.
constexpr double kHalfLimit = 3e-3, kLargestScore = 64;
// only: a single operation, also one of the extra ones for diagnosis (long attention); -1 = all but those.
// seconds is measured only with `only`: the fastest of 3 runs after a first one. done is called after each.
std::vector<GpuCheck> gpu_check(ggml_backend_t gpu, ggml_backend_t cpu, int only = -1, const std::function<void(const GpuCheck&)>& done = nullptr);
void gpu_outputs(ggml_backend_t gpu, const std::string& file);  // the results of all these operations, to compare two GPUs bit by bit
std::vector<std::string> gpu_check_names(int* regular);  // regular: how many of them the check before a run uses
struct Options;
GpuCheck probe_one(const Options& o, int operation, std::string* device);  // a single operation; throws if the GPU fails
// Device, limits, extensions as JSON members ("name": ..., ...); "" without OpenCL.
std::string gpu_info();
std::string vulkan_info();  // the same for Vulkan
}
