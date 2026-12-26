/*
 * loopmap_api.h - C interface of libloopmap_android.so (camera poses from images, LoopMap).
 *
 * No C++ exception crosses this interface. loopmap_cancel() may be called from any thread.
 * An internal assertion of ggml ends the process, as in any program that uses ggml.
 *
 *   loopmap_job* job = loopmap_create();
 *   int rc = loopmap_run(job, options_text, on_progress, user);   // blocking
 *   const char* report = loopmap_report_json(job);                // valid until the next call
 *   loopmap_destroy(job);
 *
 * options_text: "key=value" lines. Required:
 *   image_dir    folder with undistorted .jpg / .jpeg images of one size, used in name order
 *   output_dir   existing or new folder; images.txt and report.json are written there
 *   model        path of loopmap-poses-*.gguf
 * Optional (default):
 *   long_side (256)   network input size, a multiple of 16
 *   passes (2)        refinement passes, 1 to 32
 *   max_images (100)  more images than this are an error (memory and time grow with the number)
 *   threads (0)       0 = the faster cores of the phone
 *   gpu (0)           opencl or vulkan = use the GPU this way if it works, otherwise the CPU; auto = opencl, if that
 *                     does not work vulkan, then the CPU; 1 = opencl. report.json says what was used ("backend") and why
 *   vk_fast (0)       1 = with Vulkan let ggml compute in fp16 and with 8-bit activations where the GPU can: faster,
 *                     less exact, and the check below may refuse it. The first Vulkan run of a process decides
 *   mali_mm, mali_fa, mali_fuse (-1), gpu_ahead (-1)   for tests with OpenCL on a Mali or Adreno; leave them out. The defaults
 *                     were chosen by measurement, see docs/mali_fast.md and docs/adreno_fast.md
 *   adreno ()         OpenCL on an Adreno: ggml = the kernels of ggml, own = ours, or an error if the GPU cannot run them.
 *                     Default: ours where the GPU can, else those of ggml. Only the Adreno 825 has been measured
 *   gpu_cache ()      an app-owned folder (e.g. the app's cache folder) for compiled GPU programs, so that
 *                     later runs start faster; a new driver, device or library version compiles again, a
 *                     damaged file too. The first run of a process decides the folder. Default: not kept
 *   gpu_check (-1)    before using a GPU, compare every kind of operation with the CPU (a few seconds): 1 yes,
 *                     0 no, -1 always except with ggml's kernels on an Adreno. If it fails, the CPU is used
 *   chunk (1024)      tokens computed at a time; smaller needs less memory
 *   kv_f32 (0)        1 = attention keys and values in float32 (more memory, closer to the original)
 *   repack (1)        0 = keep the weights in the file's layout (slower, for comparison)
 *
 * report.json, "seconds": images (decoding), start (GPU or CPU start; with OpenCL also compiling or loading most of its
 * programs), load (weights), encoder, trunk, head; network is all but images. "gpu_programs": time for GPU
 * programs (Vulkan: compiled and cached count shaders), part of start, encoder, trunk and head, and how many were compiled or came from gpu_cache.
 *
 * images.txt: COLMAP text format, world-to-camera, OpenCV axes; the first image is the identity and the
 * scale is arbitrary. No points and no intrinsics are written.
 */
#pragma once
#if defined(__GNUC__)
#define LOOPMAP_API __attribute__((visibility("default")))
#else
#define LOOPMAP_API
#endif
#ifdef __cplusplus
extern "C" {
#endif
typedef struct loopmap_job loopmap_job;
enum { LOOPMAP_OK = 0, LOOPMAP_BAD_OPTIONS = 1, LOOPMAP_FAILED = 2, LOOPMAP_CANCELLED = 3 };
/* stage: "images", "encoder", "trunk", "head"; fraction of the whole job, 0 to 1. Called on the running thread. */
typedef void (*loopmap_progress)(const char* stage, double fraction, void* user);
LOOPMAP_API const char* loopmap_version(void);
LOOPMAP_API loopmap_job* loopmap_create(void);
LOOPMAP_API int loopmap_run(loopmap_job* job, const char* options_text, loopmap_progress progress, void* user);
/* Device description, limits, and each kind of operation compared with the CPU: JSON in loopmap_report_json.
 * Options: gpu (opencl or vulkan), vk_fast, gpu_cache, threads. LOOPMAP_OK only if a GPU works and every operation is right. */
LOOPMAP_API int loopmap_probe(loopmap_job* job, const char* options_text);
LOOPMAP_API void loopmap_cancel(loopmap_job* job);         /* ends the current or the next run, once */
LOOPMAP_API const char* loopmap_error(const loopmap_job* job);        /* "" if the last run succeeded */
LOOPMAP_API const char* loopmap_report_json(const loopmap_job* job);
LOOPMAP_API void loopmap_destroy(loopmap_job* job);
#ifdef __cplusplus
}
#endif
