# LoopMap on Mali: what is used, why, and how it was measured (OpenCL)

## What is used by default on a Mali
| Part | Form | Why |
|---|---|---|
| Matmul with q4_0 weights | `i8`: tokens as q8_0, the CPU's scheme, 4 x 4 tiles, `arm_dot_acc`, work-group 2 x 8 (`kernels/mul_mm_mali.cl`) | 53 ms in the bench, 4 x 4 work-group 79, ggml 170; the same error as the CPU's matmul |
| Attention between images | `ii`: scores and values in int8 (`kernels/flash_attn_block.cl`) | 114 ms for 1024 queries x 8050 keys; `pp` (fp16) 177, exact 344, before 406. As good as the CPU on all 12 sets, see below |
| Attention between images, layer 15 | `ff`: float32, the same kernel | its scores are about 435, in all other layers at most 38 |
| Attention within an image, and up to 2048 keys | `ff` | exact, and the fastest there: 11.2 ms, before 22.6 |
| Heads of 128 (4 blocks at the end) | three simple kernels (`kernels/flash_attn_mali.cl`), exact | too little work to matter |
| Small operations | norm with scale and bias, and the rotary position, in one kernel each | with the next line 30.5 -> 25.0 s for 16 images |
| Graphs | up to 8, or about 0.5 s of work, are given to the GPU before one is waited for | the GPU no longer waits for the CPU |

GPUs without an integer dot product use `f32` for the matmul and `pp` for the attention; drivers that allow only small work-groups use the three simple kernels everywhere. Both were
tested on the emulator only. **Other Malis than the G710 have not been tried**: the check before each run protects against wrong results, not against slow ones.
For tests: `mali_mm=i8|f32`, `mali_fa=ii|pp|ff`, `mali_fuse=0|1`, `gpu_ahead=0..64`. **None of this touches Adreno.**

## Time on the Pixel 7a (Mali-G710), 50 images
| | Time | Poses |
|---|---|---|
| CPU | 265.8 s | 57.12 mm, 0.907 deg |
| ggml's matmul, first own attention | 288.6 s | 47.58 mm, 0.923 deg |
| Round 1: int8 matmul | 191.5 s | 57.32 mm, 0.968 deg |
| Round 2, attention `pp` | 116.0 s | 50.77 mm, 0.871 deg |
| **Round 2, attention `ii`** | **98.4 and 98.3 s**; the released version 99.0 and 98.9 s | 48.72 mm, 0.912 deg |

## Is int8 as good? Yes, on all 12 sets
Bundle adjustment with COLMAP, started from LoopMap's poses. 6 rendered sets and 6 of real flights (32 to 50 images each).

| After refinement | CPU, 4 repetitions | `pp`, 2 | `ii`, 2 |
|---|---|---|---|
| room_even50, mm | 0.35 to 0.37; 0.7 | 0.36 to 0.37; 0.7 | 0.37; 0.7 |
| room_p1_50, mm | 0.32 to 0.35; 1.1 to 1.2 | 0.32 to 0.33; 1.1 | 0.32 to 0.36; 1.1 to 1.2 |
| room_p2_50, mm | 0.27 to 0.28; 0.8 | 0.28; 0.8 | 0.27; 0.8 |
| ware_p0_50, mm | 0.39 to 0.41; 1.6 | 0.39 to 0.40; 1.6 to 1.7 | 0.40 to 0.41; 1.6 to 1.7 |
| ware_p1_50, mm | 0.40 to 0.41; 2.1 | 0.41; 2.1 | 0.4; 2.1 to 2.2 |
| ware_p2_50, mm | 0.34 to 0.35; 1.5 | 0.34 to 0.35; 1.5 | 0.35; 1.5 |
| flight_a_near32, cm | 0.5; 0.8; 0/0/0/0 of 20 | 0.4 to 0.5; 0.8 to 0.9; 0/0 of 20 | 0.5 to 0.7; 0.8 to 0.9; 0/0 of 20 |
| flight_a_mid50, cm | 0.9; 4.6; 0/0/0/0 of 38 | 0.9 to 1.0; 4.5 to 4.6; 0/0 of 38 | 0.9; 4.5 to 4.6; 0/0 of 38 |
| flight_a_far50, cm | 2.5 to 3.1; 6.5 to 7.8; 1/1/1/0 of 36 | 2.3 to 2.4; 6.1 to 6.6; 0/1 of 36 | 2.7; 5.3 to 5.5; 0/0 of 36 |
| flight_b_near32, cm | 0.4; 2.5; 0/0/0/0 of 32 | 0.4; 2.5 to 2.6; 0/0 of 32 | 0.4; 0.6; 0/0 of 32 |
| flight_b_mid50, cm | 1.1 to 1.2; 1.5; 0/0/0/0 of 50 | 1.1 to 1.2; 1.5; 0/0 of 50 | 1.2; 1.5; 0/0 of 50 |
| flight_b_far50, cm | 2.4 to 2.7; 3.5 to 3.8; 0/0/0/0 of 50 | 2.8; 3.7 to 3.8; 0/0 of 50 | 2.6 to 2.7; 3.5 to 3.7; 0/0 of 50 |
| **real flights, images over 10 cm** | 1, 1, 1, 0 of 226 | 0, 1 | **0, 0** |

Rendered sets: median; largest error. Real sets: median; 90 %; images over 10 cm in each repetition.

- **int8 is nowhere worse than the CPU or fp16 beyond what two repetitions of the same start differ.** All images over 10 cm are the same kind: at most one, always in flight_a_far50, where the start had none. In 2 of the 12 sets one of the
  two int8 repetitions is at the upper edge (flight_a_near32 0.7 cm and then 0.5, room_p1 0.32 mm and then 0.36), in flight_a_far50 and flight_b_near32 the 90 % value is better.
- Before refinement: medians 0.83 to 1.69 deg with `ii`, 0.84 to 1.56 with `pp`, 0.91 to 1.64 with the CPU; real flights 0 of 226 over 10 cm with all three.
- **The Pixel's own poses**, room_even50, refined twice: `ii` 0.37 and 0.37 mm, `pp` 0.35 and 0.36, CPU 0.35 to 0.37; all at most 0.7 mm.
- Computed on the Mac with `native/host/attention_cpu.cc`: the attention kernel's arithmetic on the CPU, with the CPU's own q4_0 x q8_0 matmul. Shown to be the same with `stage_test equal`: the int8 attention is 2e-6 to 2e-5 apart from
  the (emulated) kernel at an error of 1e-2, the matmul 2.2e-4 at 5.3e-3. **`pp` is only similar, not the same**: the order of fp16 sums is up to the compiler; its error is 0.5 to 0.9 times the kernel's.
- The rest of the network was computed by the CPU, not by the GPU's kernels. Those are exact to 1e-6.

## The score guard
fp16 and int8 are good only while attention scores are small. Largest score between images, by layer, over all 12 sets with `ii` (`pp` the same within 1):

| Layer | 0 | 1 | 3 | 4 | 5 | 7 | 8 | 10 | 11 | 12 | 13 | **15** | 16 | 17 | 18 | 19 | 21 | 22 | 23 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| | 5 | 3 | 10 | 9 | 10 | 8 | 7 | 16 | 27 | 26 | **38** | **438** | 31 | 26 | 11 | 20 | 27 | 7 | 15 |

By set, without layer 15: 36.4 to 37.6 in the six real flights, 36.6 to 37.0 in the rendered sets, always in layer 13. Layer 15: 433 to 438. **No set comes near 64**, and the values hardly depend on the images.

What happens above the limit of 64: **the run goes on.** After each layer whose attention was in int8 or fp16 the largest score is read back. If it is too large, the layer is
computed once more in float32 from a copy of its input, and in the second pass it is exact from the start. That costs about 2 s per layer at 50 images (**estimate** from the bench: 8 x 0.23 s) instead of
minutes on the CPU. The layers are listed in `report.json` (`mali.exact_layers`), with the largest score. Price of the guard: a copy of the tokens per layer (33 MB at 50 images)
and one wait; about 0.6 s per run (measured on the phone).

## Limits of the check before each run
- Exact operations: 1e-3.
- Matmul `i8`: 1.25 times the error of the CPU's own q4_0 x q8_0 matmul on the same numbers (about 6.7e-3).
- Attention `pp`: 3e-3. Attention `ii`: 1.25 times what the same rounding costs on the same numbers, computed on the CPU in float32 (about 2.5e-2 on random numbers, where the values cancel out), **and** the
  result must agree with that rounded result within 3e-3. This shows that the kernel is right. That int8 is good enough for the network is shown by the poses above.

# How it was found
Two rounds of measurements on the phone. Some forms named here lost and are no longer in the code.

## Round 1: what the Pixel 7a said
50 images 288.6 -> **191.5 s** (CPU 265.8). Matmul `i8:4x4:n:4x4` 3 times faster than ggml's; the attention over all images is now most of the time.

| Measured | Value | What follows |
|---|---|---|
| f32, f16 fma; int8 in dot products | 51, 96 and 147 per clock and core | int8 has the highest rate |
| Reading 16 KB, own addresses | 14 bytes per clock and core | **reading into registers is the limit, not arithmetic** |
| Reading beyond 16 KB | 23 GB/s or less for all 7 cores | what several work-items need must be read once |
| Private memory | 0 for 4 x 4 tiles, 600 to 800 bytes for all one-kernel attentions | they spill, as expected |

The kernels fit this. Bytes read into registers per multiplication, counted from the code, against the measured multiplications per clock and core:
| Kernel | Bytes | Rate | Bytes per clock |
|---|---|---|---|
| `i8:4x4` matmul | 0.42 | 35 to 51 | 15 to 21 |
| `f16:4x4` matmul | 1.1 | 14 to 20 | 16 to 22 |
| attention `localarg`, with its spills | about 3.5 | 6.9 | 24 |
So an attention that reads about 1 byte per multiplication should be 2 to 3 times faster. **This is an inference from three kernels, not a measurement.**
`part` reads little per multiplication but moves the scores and re-reads the queries through slow memory: about 7 GB for one operation, about 340 ms at 20 GB/s.

## Round 2: the attention `block` (`kernels/flash_attn_block.cl`)
`block:<queries>:<scores><values>[:l]` (now `ff`, `pp` and `ii` with 64, 64 and 32 queries). A work-group of 128 to 512 work-items takes 32 to 128 queries of a head and goes through the keys, 64 at a time:
each work-item makes a 4 x 4 tile of the scores, then the weights are formed, then each makes a 4 x 4 tile of the result. The scores stay in the
work-group, the sums in registers. `f` float32, `h` fp16, `p` fp16 packed before (one read per tile), `i` int8 packed before (`arm_dot_acc`, a factor per
query, per key, per 64 keys of values). Bytes per multiplication: `ff` 1.5, `pp` 1.0, `ii` 0.5. Values and weights in int8: dot products over 4 keys.

**Scores between images are small, except in one layer.** Measured in every layer, 4 images, both passes: at most 35, but 435 in **layer 15**. There fp16 and
int8 cost ten times more. So the third form in `mali_fa=<long>,<short>,<long with large scores>` is used in layer 15, an exact one. Every run measures the
largest score of the others (`largest_score` in the report); above 64 the layer is computed again exactly. Within an image (encoder: up to 547) only exact scores are allowed.

| Matmul, attention between images; emulated Mali, 4 images | Largest error of a stage |
|---|---|
| exact, `block:64:ff`, fused, 8 graphs ahead | 1.5e-5 |
| exact, `block:64:pp` | 2.3e-3 (fp16 keys alone 1.5e-3) |
| exact, `block:64:ii` | 9.6e-3; 2.7e-2 if layer 15 also used it |
| `i8`, `block:64:ii` | 5.4e-2; the CPU's own arithmetic: 6.7e-2 |

fp16 scores with int8 values (`pi`) just miss the limit of the check (3.06e-3, limit 3e-3) and are not offered to the bench.

**2D work-groups**: the matmul gets eight more shapes, `part` 8x4, 4x8 and 8x8, and in `block` a warp makes 4 x 4 neighbouring tiles (`:l`: tiles in a row).
For the one-kernel forms the second dimension could only be other heads, which share no data, so there I vary the group and tile size.

**`mali_fuse=1`**: norm, scale and bias in one kernel instead of three, the rotary position in one instead of four; the tokens of q and kv are rounded to int8 once, not twice (always).
**`gpu_ahead=<n>`**: n graphs are launched before one is waited for, and launches are handed over at once (`clFlush` after 4). It is safe because there is one
queue that runs in order. Cancelling and errors are noticed up to n graphs later. With 0 everything is as before.

**What the Pixel said** (1024 queries x 8050 keys): `ii` 114 ms, `pp` 177, `ff` 344, the best form before 406; 32, 64 or 128 queries and the order of tiles made no difference. `part` in all its shapes 430 to 570.
Reads that a warp shares are as fast from 64 MB as from 16 KB (46 bytes per clock and core), reads at own addresses fall from 14 to 4 beyond 64 KB. This confirms the reasoning of round 1.

## What the documentation says
| Fact | Source |
|---|---|
| Mali-G710: 128 FP32 or 256 FP16 operations per clock and core (64 or 128 fma), warps of 16, 32 KB load/store cache | Arm GPU datasheet, 2024 edition (documentation-service.arm.com, 649da68638511951cb7998fe) |
| At most 64 registers of 32 bits per thread; 2048 threads up to 32 registers, **1024 above** | the same |
| "Arm GPUs implement shared memory using cached system RAM, so it has the same performance as any other buffer access" | Mali Offline Compiler User Guide 8.6 (101863), 2.7.1 |
| "Stack spills are very expensive"; avoid "dynamically indexing into temporary arrays"; 16-bit types save registers; a vec2 of 16 bits per clock instead of one 32-bit operation | the same |
| `arm_dot_acc(char4, char4, int)`; no form with mixed signs | Khronos registry, cl_arm_integer_dot_product |
| Block sizes on the G710: int8 mostly 4x4 or 6x4, f32 4x4 or 5x4, f16 4x4 or 6x4 (tokens x outputs); the dot product is added straight to an int32 per output; no images for int8, often images for f32 and f16 | Arm Compute Library, ClMatMulNativeDefaultConfigValhall.cpp, mat_mul_quantized.cl (MIT) |

**Not found:** the int8 rate of the G710, the rate of type conversions, the size of the L2 cache, a time limit for one launch, and the text of
the OpenCL Developer Guide (101574): its pages came back empty. The bench measures the rates. No code was taken over from anywhere, only these facts.

## The CPU
**The CPU, which is the one to beat.** It already uses ggml's repacked q4_0 kernels: on the Pixel's `armv8.2+fp16+dotprod` that is `q4_0_4x4_q8_0`, hand-written
assembly for up to 16 rows at a time. KleidiAI (v1.32.0 for this ggml, a download that needs approval) has the same kind of kernel for processors with dotprod but
without i8mm: also 4x4 blocks and 16 rows. The big gains of KleidiAI need i8mm or SME, which the Pixel's cores do not have. **My guess: 0 to 10 % of the matmul time, 0 to 5 %
of the total**, because the attention would stay as it is. Not worth it before the attention on the CPU has been looked at.

## Profile
`GGML_OPENCL_PROFILE=<file>` (every GPU): time per operation with its shape and G mult/s, time per kernel, idle time inside and between graphs, launching, waiting,
uploads. It uses the queue's own time stamps; without it nothing changes.
