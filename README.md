# loopmap-android

Feed-forward structure from motion on your phone: [LoopMap](https://github.com/facebookresearch/loopmap), a neural network by Meta, as
an Android library. It estimates the camera pose of every image in a set, on the phone itself.

> **Unofficial port, for noncommercial research only.** It is not made or supported by Meta. It is a derivative work of LoopMap
> and has the same licence, the [FAIR Noncommercial Research License](LICENSE). **The model is not included**, see below.

![Rough and refined camera positions of a simulated flight, on a phone](docs/images/room.png)

It is one file, `libloopmap_android.so` (arm64-v8a, Android 8.0 or later), with a small C and Kotlin interface. It runs on
[ggml](https://github.com/ggml-org/ggml), on the GPU through OpenCL (Adreno and Mali) or on the CPU.

## How fast and how exact

| 50 images, 256 x 144 pixels, 2 passes | Time | Median error | After refinement |
|---|---|---|---|
| POCO F7 (Adreno 825), GPU | **36 s** | 0.84°, 52 mm | 0.015°, 0.4 mm |
| Pixel 7a (Mali-G710), GPU | **99 s** | 0.91°, 49 mm | 0.015°, 0.4 mm |
| Pixel 7a, CPU | 266 s | 0.91°, 57 mm | 0.015°, 0.4 mm |
| For reference: original LoopMap on an RTX 4090 | 0.9 s | 1.20°, 69 mm | 0.015°, 0.4 mm |

One set of rendered images of a room, run from the command line; the phones use the 4-bit model. The RTX 4090's time leaves out
loading the model (5 s). With 512 x 288 pixels and 4 passes it needs 3.8 s, with an error of 0.34° and 14 mm.

**The poses are a good start, not a final result.** Refine them with bundle adjustment, for example with
[colmap-android](https://github.com/nicholaslu/colmap-android) (`mapper=given_poses`). In the table, COLMAP did that on a computer, and
its time is not included. Inside an app, both steps together took
1.9 minutes on the POCO F7 and 4.2 minutes on the Pixel 7a, for 60 images at 1080p.

**When to use it:** for places with repeating patterns, such as a floor of equal tiles, where matching features puts images in the wrong
place. Otherwise COLMAP alone is as exact, without this licence and without a 640 MB model.

**Limits**

- Measured on two GPUs only, the Adreno 825 and the Mali-G710. Other Adreno and Mali GPUs should work, maybe slower. If a GPU can't be
  used, the CPU takes over.
- Tested with up to 60 images on phones. The time grows faster than the number of images. Below about 32 images, refinement got worse
  in our tests.
- Memory on the POCO F7 and the Pixel 7a: 0.5 and 0.7 GB with 50 images. The refinement needs more, up to 2.8 GB.

## Build

**On macOS only**, with JDK 17, Python 3 and the Android SDK (NDK 27.3.13750724, CMake 3.31.6, build-tools 35.0.0, platform 35):

```bash
tools/fetch.sh && ./build_android.sh
```

The first script downloads the sources in `deps.lock` and checks them; the second works offline and writes `out/loopmap-android.aar`.

## Get the model

1. Ask for access on [Meta's page at Hugging Face](https://huggingface.co/facebook/loopmap) and download `model.safetensors`.
2. Convert it on the computer, after the build. The result has 640 MB, and the licence of the original.

```bash
export PATH="$HOME/Library/Android/sdk/cmake/3.31.6/bin:$PATH"
tools/build_jpeg.sh Darwin
cmake -S native -B build/host -G Ninja && cmake --build build/host
tools/convert.sh model.safetensors models q4_0
```

## Use it in an app

Add `loopmap-android.aar`, bring the model to the phone, and on a worker thread:

```kotlin
val job = LoopMapNative.create()
val code = LoopMapNative.run(job, "image_dir=$images\noutput_dir=$out\nmodel=$model\ngpu=1\ngpu_cache=$cache") { stage, fraction -> }
if (code != LoopMapNative.OK) Log.e(TAG, LoopMapNative.lastError(job))
LoopMapNative.destroy(job)
```

- **Input:** a folder of undistorted JPEGs.
- **Output:** `images.txt` in COLMAP's text format (world-to-camera, OpenCV axes) and `report.json`. The scale is not metric.
- [docs/integration.md](docs/integration.md): what the app must do so that the GPU is used. All options: `native/include/loopmap_api.h`.

## Read more

- [docs/architecture.md](docs/architecture.md): the network, tensor by tensor
- [docs/adreno_fast.md](docs/adreno_fast.md) and [docs/mali_fast.md](docs/mali_fast.md): what makes it fast on each GPU
- [docs/mali.md](docs/mali.md) and [docs/vulkan.md](docs/vulkan.md): ggml's own OpenCL and Vulkan code on a Mali GPU

## Status

A research project, made for calibrating drone cameras. Bug reports are welcome, but there is no guaranteed support.

## Licence and citation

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
