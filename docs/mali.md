# Mali GPUs through OpenCL

ggml 1.3.0's OpenCL backend rejects Mali. `patches/ggml-1.3.0-opencl-mali.patch` adds it, in the same library: the
GPU's name decides at run time. **Measured on one Mali, the G710 of the Pixel 7a**, see [mali_fast.md](mali_fast.md). Most tests run on `tools/clemu`, an emulator written
for this: it compiles ggml's own kernels with clang and runs them on the Mac's CPU, with real barriers, checks of
work-group sizes, alignment and arguments, and an unreadable page behind every buffer. That tests ggml's host code
and the arithmetic, not Mali's compiler, driver, memory ordering or speed. The Mac's own OpenCL cannot run these
kernels (version 1.2, no fp16, no subgroups).

## Which code runs
Eleven of the 297 kernel files: 8 programs at the start instead of about 165, and 3 more for each of the two head
sizes when attention is first used:

| Operation | Kernel |
|---|---|
| matmul `q4_0`, f32 | `mul_mm_q4_0_f32_l4_lm`, `mul_mm_f32_f32_l4_lm`: 64x64 tiles in local memory, groups of 128 |
| attention, keys f32 / fp16 | our own `flash_attn_mali.cl`, see below. ggml's `flash_attn_f32` ended with error -14 on a Mali-G710 |
| norm, gelu, add, mul, copy, concat | the plain kernels (rope is concat, mul and add with our tables; softmax is inside attention) |

`ggml_cl_mali_supports_op()` lists exactly the types and shapes that were read and tested. ggml runs anything else on the
CPU. In our graph that is only attention with a single query, which happens if the last piece of a sequence is one token.

## Assumptions found
| Assumption | Where | What was done |
|---|---|---|
| **Subgroup size 64** | `flash_attn_f32.cl` leaves out a barrier when a work-group of 64 is "one lockstep subgroup". With Mali's 16 the attention is wrong, without any error (74 % on the emulator) | `FA_SG=16` keeps the barrier |
| Subgroup functions | fused norm + scale + bias, attention with one query and with split tiles | not used; no program on Mali contains one, so neither the size nor `cl_khr_subgroups` matters |
| **Reads beyond the buffer** | `flash_attn_kv_pad_f16` copies a row of all heads from each head's start: up to 1,920 bytes past the end of keys and values | copies only what is used. **Adreno has the same bug**; its code was left alone |
| Unknown GPU | `GGML_ASSERT(false)` in the matmul for small batches, norm and others | the tile matmul is used from 1 token on |
| Vendor switch at build time | with the Adreno kernels built in, every other GPU is refused | decided at run time |
| Images, `cl_qcom_*` | Adreno matmuls and attention only | never used on Mali, also no image limits |
| fp16 | weight scales, keys and values | the residual stream stays float32: add, mul, norm, copy are the f32 kernels. A device without `cl_khr_fp16` is refused |
| Work-group size | 128 for the matmul | read from the device and from each compiled kernel; smaller: CPU |
| Local memory | attention with head size 128 and f32 keys would need exactly 32 KB, all a G710 has (from memory) | tiles half as long: at most 16 KB everywhere |
| Largest allocation | weights of a part in one buffer (340 MB) | split if the driver's limit is lower |
| Alignment | sub-buffers at `CL_DEVICE_MEM_BASE_ADDR_ALIGN` | already right |
| Non-uniform work-groups | optional in OpenCL 3.0 | not needed for the listed shapes |
| Errors end the process | `exit(1)`, `GGML_ASSERT(0)` on every OpenCL error | exceptions; see below. Applies to Adreno too, only when an error happens |

Adreno: all 297 kernels, preprocessed as Adreno sees them, are the same code as before. The text of two files changed, so
their programs are compiled once more.

## Attention and matmul
Own kernels, see [mali_fast.md](mali_fast.md). ggml's attention ended with error -14 in the first run on the Pixel and passed when it ran alone; the reason was never found. It is not used on Mali any more, and
its files are as ggml ships them. `GGML_OPENCL_DEBUG_FINISH=1` waits after every kernel and prints its name, sizes, status and the driver's messages (every GPU).
`stage_test diagnose <folder>` runs each operation in its own process.

## When something goes wrong
Any OpenCL error, failed compilation, wrong result or non-finite number: the whole job starts again on the CPU, and `note`
in report.json says why. The GPU is then not tried again in that process. Before the network starts, 23 operations are
compared with exact float32 on the CPU; this happens on every GPU except an Adreno with ggml's kernels (`gpu_check`). `images.txt` and
`report.json` are deleted at the start and appear only when complete. Not covered: a crash inside the driver, or a hang.

`tools/clemu/test_faults.sh` provokes 26 faults on the emulator: 11 with whole runs, which all end with the same poses as a
CPU run, and a small error (1 % of the values 10 % off) in each of the 15 kernels, which the check notices every time. Its first
version missed an error in one kernel; that is why some operations are now tested alone.

## In an app
See [integration.md](integration.md).
