# loopmap-android

[LoopMap](https://github.com/facebookresearch/loopmap) for Android: a native library that estimates the camera pose of every
image in a set, on the phone itself. LoopMap is a neural network by Meta for structure from motion.

> **Unofficial port, for noncommercial research only.** It is not made or supported by Meta. It is a derivative work of LoopMap
> and has the same licence, the [FAIR Noncommercial Research License](LICENSE). **The model is not included**, see below.

It is one file, `libloopmap_android.so` (arm64-v8a, Android 8.0 or later), with a small C and Kotlin interface. It runs on
[ggml](https://github.com/ggml-org/ggml), on the GPU through OpenCL (Adreno and Mali) or on the CPU.

| 50 images, 256 x 144 pixels, 2 passes | Time | Median error | After refinement |
|---|---|---|---|
| POCO F7 (Adreno 825), GPU | **36 s** | 0.84°, 52 mm | 0.015°, 0.4 mm |
| Pixel 7a (Mali-G710), GPU | **99 s** | 0.91°, 49 mm | 0.015°, 0.4 mm |
| Pixel 7a, CPU | 266 s | 0.91°, 57 mm | 0.015°, 0.4 mm |
| For reference: original LoopMap on an RTX 4090 | 0.9 s | 1.20°, 69 mm | 0.015°, 0.4 mm |

One set of rendered images of a room, run from the command line; the phones use the 4-bit model. The RTX 4090's time leaves out
loading the model (5 s). With 512 x 288 pixels and 4 passes it needs 3.8 s, with an error of 0.34° and 14 mm.

The poses are a good start, not a final result: refine them with bundle adjustment. Here COLMAP did that on a computer; its time
is not included. LoopMap's strength is a scene with repeating patterns, where matching features goes wrong.

## Get the model
1. Ask for access on [Meta's page at Hugging Face](https://huggingface.co/facebook/loopmap) and download `model.safetensors`.
2. Convert it on a computer. The result has 640 MB, and the licence of the original.

```bash
tools/fetch.sh && ./build_android.sh deps
export PATH="$HOME/Library/Android/sdk/cmake/3.31.6/bin:$PATH"
tools/build_jpeg.sh Darwin
cmake -S native -B build/host -G Ninja && cmake --build build/host
tools/convert.sh model.safetensors models q4_0
```

## Build
```bash
tools/fetch.sh && ./build_android.sh
```

The first script downloads the sources in `deps.lock` and checks them; the second works offline. It needs macOS, JDK 17, Python 3
and the Android SDK with NDK 27.3.13750724 (r27d), CMake 3.31.6, build-tools 35.0.0 and platform 35.

## Use it in an app
Add `out/loopmap-android.aar`. On a worker thread:

```kotlin
val job = LoopMapNative.create()
val code = LoopMapNative.run(job, "image_dir=$images\noutput_dir=$out\nmodel=$model\ngpu=1\ngpu_cache=$cache") { stage, fraction -> }
if (code != LoopMapNative.OK) Log.e(TAG, LoopMapNative.lastError(job))
LoopMapNative.destroy(job)
```

- **Input:** a folder of undistorted JPEGs, and the path of the model. The app must bring the model to the phone itself.
- **Output:** `images.txt` in COLMAP's text format (world-to-camera, OpenCV axes) and `report.json`. The scale is not metric.
- [docs/integration.md](docs/integration.md): what the app must do so that the GPU is used. All options: `native/include/loopmap_api.h`.

## Read more
- [docs/architecture.md](docs/architecture.md): the network, tensor by tensor
- [docs/adreno_fast.md](docs/adreno_fast.md): what makes it fast on Adreno
- [docs/mali.md](docs/mali.md) and [docs/mali_fast.md](docs/mali_fast.md): ggml's OpenCL code on Mali GPUs, and making it fast
- [docs/vulkan.md](docs/vulkan.md): the Vulkan backend

## Licence
Noncommercial research only; [LICENSES.md](LICENSES.md) says what applies to which part. If you publish results made with this
library, the licence asks you to acknowledge LoopMap:

```bibtex
@misc{pan2026loopmap,
  title         = {Structure-from-Motion by Looping a Feedforward Transformer},
  author        = {Pan, Linfei and Rota Bul{\`o}, Samuel and Keetha, Nikhil and Zauss, Duncan and Zhang, Yuchen and
                   Lopez-Antequera, Manuel and Hedman, Peter and Kontschieder, Peter and Sch{\"o}nberger, Johannes},
  year          = {2026},
  eprint        = {2612.10865},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```
