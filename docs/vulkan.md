# Vulkan

ggml 1.3.0's Vulkan backend, next to OpenCL. Chosen with `gpu=vulkan`, or `gpu=auto` (OpenCL first). `gpu=1` is still OpenCL.
**Not recommended on Mali:** on the Pixel 7a 50 images took 1,119 s, on the CPU 266 s, with OpenCL about 98 s. ggml's general shaders are used; none were written for Mali.

## Build
- Offline, from five archives in `build/downloads/vulkan/`, hashes and licences in `deps.lock`, licence texts in
  `THIRD_PARTY_NOTICES.txt`: Shaderc 2026.4, glslang, SPIRV-Tools, SPIRV-Headers (the commits in ggml's `sources.json`) and
  Vulkan-Headers 1.4.370.0. `VULKAN=OFF ./build_android.sh` leaves all of it out.
- The library does not need `libvulkan.so`: `src/vulkan_shim.cc` opens the phone's own when Vulkan is asked for.
- ggml compiles its shaders from source text on the device, so the shader compiler is part of our library: 7.36 -> 15.94 MB
  (AAR: 5.2 MB compressed). Compiling our shaders on the Mac and embedding the result would remove most of that.
  Not done: which shaders are needed depends on the GPU, so first see what the phones use.

## What we changed in ggml (`patches/ggml-1.3.0-vulkan.patch`)
- **Shaders and pipelines on disk**, in the caller's `gpu_cache` folder: one file per compiled shader, and the driver's own
  pipeline cache, one file per GPU and driver version. Both with checksums; damaged, cut or foreign files are compiled again.
- 19 aborts became exceptions, so the job goes on on the CPU. ggml's assertions still end the process.
- No wait is endless: 2 minutes, then it is an error. ggml waited in a busy loop; now the thread sleeps.
- If the GPU was lost, the clean-up may fail too: then its objects are left alone and the process goes on.
- Two switches for tests: `GGML_VK_FA_NO_SUBGROUPS=1` and `GGML_VK_FA_ROWS=<n>`, other forms of the attention.

## Arithmetic
By default everything is float32 (keys and values in fp16, as on OpenCL and the CPU). ggml would use fp16 matmuls and
activations rounded to 8 bits where the GPU can; `engine.cc` turns that off. `vk_fast=1` allows it. The check refuses it
(9.8e-3, limit 1e-3), so it needs `gpu_check=0`. It is there to be measured, not to be used.

All 22 kinds of operation run on the GPU, nothing is left to the CPU (Mac). On a phone two limits could change that, and the probe
prints both: `max_storage_buffer` (no tensor may be larger) and `storage_alignment`.

## Mali
- ggml has one rule for ARM GPUs (which matmul for few tokens). Apart from that they get the general shaders.
- The attention is built for the subgroup size that the driver reports (16 on a G710, from memory). If the driver does
  not keep to it the result is wrong; the check notices, and the form without subgroups does not depend on it.
- Needs Vulkan 1.2 and 16-bit storage. The probe prints version, driver, extensions and limits.

## Tests on a Mac
No Vulkan is installed on this Mac, but some programs bring their own driver. `native/host/vulkan_host.cc` opens the one named
in `LOOPMAP_VULKAN_LIB`. It can also provoke faults and report a Mali's name and vendor.

    cmake -S native -B build/host-vk -G Ninja -DLOOPMAP_VULKAN=ON && cmake --build build/host-vk --target stage_test loopmap_cli
    export LOOPMAP_VULKAN_LIB=/Applications/Moonlight.app/Contents/Frameworks/libMoltenVK.dylib
    build/host-vk/loopmap_cli probe gpu=vulkan
    tests/vulkan_faults.sh          # 20 s

## Phone
`tools/pack_vulkan_test.sh`, then `DEV=<serial> out/vulkan_test/vulkan_test.sh`: OpenCL, Vulkan and the CPU one after another.
