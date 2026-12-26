# Licences

| Part | Licence |
|---|---|
| This project, except the parts below | [FAIR Noncommercial Research License](LICENSE), as LoopMap |
| Model files made with `tools/convert.sh`, and results calculated with them | the same |
| `patches/`: changes to ggml | [MIT](patches/LICENSE), as ggml |
| `tools/clemu/`: OpenCL emulator for tests | [MIT](tools/clemu/LICENSE) |

**The library as a whole is for noncommercial research only**, because it contains the port of LoopMap.
Whoever passes it on, changed or not, must do so under the FAIR licence and include its text. The licence also
contains an Acceptable Use Policy; read it before you use the library.

## Linked into libloopmap_android.so
Full texts: `THIRD_PARTY_NOTICES.txt`, also in the AAR as `loopmap-android/THIRD_PARTY_NOTICES.txt`. Show them in your app.
Versions and checksums: `deps.lock`.

| Component | Licence |
|---|---|
| ggml 1.3.0, patched | MIT |
| OpenCL-Headers 2026.12.21 | Apache-2.0 |
| libjpeg-turbo 3.1.0 | IJG, BSD-3-Clause, Zlib |
| LLVM libc++, libc++abi, libunwind, compiler-rt (NDK r27d) | Apache-2.0 WITH LLVM-exception |
| With `VULKAN=ON`: Shaderc, glslang, SPIRV-Tools, SPIRV-Headers, Vulkan-Headers | Apache-2.0, BSD, MIT; see the notices |
| The phone's `libOpenCL.so` and `libvulkan.so` | not included, opened at run time |

The weights are not part of this project. Get them from [Meta's page](https://huggingface.co/facebook/loopmap).
