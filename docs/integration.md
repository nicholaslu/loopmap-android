# Using the library in an app

Kotlin and the options: `LoopMapNative.kt` and `native/include/loopmap_api.h`. This page: what the app must do so that the GPU is used, and used well.

    val options = "image_dir=$images\noutput_dir=$out\nmodel=$model\ngpu=1\ngpu_cache=${context.codeCacheDir}/loopmap"
    val rc = LoopMapNative.run(handle, options, listener)      // on a worker thread

`gpu=1` is enough. The library chooses the fast forms by itself: on Mali those in `docs/mali_fast.md`, on Adreno those in `docs/adreno_fast.md`, or ggml's where the GPU
lacks something for them (no `"adreno"` entry in `report.json`). If the GPU cannot be used or fails, the
run goes on on the CPU, and `report.json` says so (`backend`, `note`).

## 1. Getting at the phone's OpenCL
Since Android 12 an app that targets API 31 or higher sees a vendor library only if two things hold:
| What | Who does it |
|---|---|
| The phone lists the library in `/vendor/etc/public.libraries.txt` | the phone's maker. The Pixel 7a lists `libOpenCL.so` and `libOpenCL-pixel.so` |
| The app names it in its manifest, `<uses-native-library>` inside `<application>` | **our AAR**. Its manifest has both names with `required="false"`, so the app can still be installed on phones without them |

**The app need not add anything if it uses the AAR.** Tested: an app with target 35 and only our AAR gets both lines in its merged manifest (Android Gradle plugin 8.7.3).
If it takes only the `.so`, or removes entries with `tools:node="remove"`, it must add them itself:

    <application>
        <uses-native-library android:name="libOpenCL.so" android:required="false" />
        <uses-native-library android:name="libOpenCL-pixel.so" android:required="false" />
    </application>

To check in the finished app: Android Studio, "Merged Manifest", or `aapt2 dump xmltree --file AndroidManifest.xml app.apk`.

The library then tries `libOpenCL.so`, `libOpenCL-pixel.so` and the two usual full paths. The Pixel library hands out its functions itself: `enableOpenCL()` is called once, then
`loadOpenCLPointer(name)` for each function. This is what TensorFlow Lite does, compared with its source.

**Not tested yet:** all runs so far were started from adb shell, which may open any library. Whether it works inside an app process is only known after the first run in the app. How to see it:
`report.json` has `"backend": "OpenCL"`. If not, `note` holds the text of the failed `dlopen`, for example "not accessible for the namespace".

## 2. What else matters
- **`gpu_cache`: always give a folder of the app**, for example below `codeCacheDir`, which Android empties at an app update. Without it the programs are compiled in every run (1 to 2 s; on an Adreno that uses
  ggml's kernels 29 to 51 s). It is safe to delete at any time.
- **Start and check.** On a Mali, and on an Adreno with our kernels, 23 kinds of operation are compared with the CPU before each run, 1 to 2 s. Leave it on: it is what notices a wrong driver.
- **A crash in the driver** ends the process, and so does an internal error of ggml. An own process for the service (`android:process`) protects the app; for such a process the manifest entries hold too.
- **Cancel:** `LoopMapNative.cancel(handle)` from any thread. The GPU finishes what it was given, at most about half a second of work on a Mali-G710, and stops within 0.34 s there (measured
  twice). On the Adreno 825 it stopped within 0.25 s. During the start, while a program is compiled, it can take longer. After a cancelled run the same process can start the next one.
- **Memory:** 740 MB at 50 images on the Pixel 7a, 485 MB on the POCO F7. A long run belongs in a foreground service, or Android may stop it or slow it down.
- **The screen:** the GPU also draws the user interface. A single launch takes at most about 40 ms on the G710, so animations may stutter. Not tested.
- **The CPU** prepares work for the GPU only 1 to 2 s in all, so which cores the app gets matters little with the GPU, but very much without.

## Sources
- [`<uses-native-library>`](https://developer.android.com/guide/topics/manifest/uses-native-library-element): when it is needed, `required`
- [Namespaces for native libraries](https://source.android.com/docs/core/permissions/namespaces_libraries): `public.libraries.txt`
- [TensorFlow Lite, opencl_wrapper.cc](https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/delegates/gpu/cl/opencl_wrapper.cc): order of the names, `enableOpenCL`, `loadOpenCLPointer` (read, nothing taken over)
