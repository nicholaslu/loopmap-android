# LoopMap on Adreno: what is used, why, and how it was measured (OpenCL)

**Measured on one GPU only: the Adreno 825 (POCO F7, driver E031.47.18.56).** Other Adrenos use the same kernels if they have what is needed (below), but nobody has tried it.

## What is used by default
| Part | Form | Why (Adreno 825) |
|---|---|---|
| Matmul with q4_0 weights | `i8`: tokens as q8_0, the CPU's scheme, 8 x 8 tiles from images, work-group 16 x 8, full waves (`kernels/mul_mm_adreno.cl`) | 772 G mult/s in the bench, 830 to 1025 in a run; ggml 533, its int8 form 676 |
| Attention between images | `ii`: int8, 32 queries x 64 keys at a time, from images (`kernels/flash_attn_adreno.cl`) | 37 ms for 1024 queries x 8050 keys; exact 84, ggml 157 |
| Attention between images, layer 15 | `ff`: float32, 16 queries, half waves, the same file | its scores are about 435, in all other layers at most 38 |
| Attention within an image, and up to 2048 keys | `ff` | exact, and a little faster than ggml's (3.3 instead of 3.8 ms) |
| Heads of 128 | Mali's three simple kernels, exact | too little work to matter |
| Small operations, graphs ahead | as on Mali: norm with scale and bias, and the rotary position, in one kernel each; 8 graphs ahead | |
| Upload | the CPU converts the weights | 0.8 s; ggml's way, with GPU programs, took 4.6 s |
| Check before each run, score guard, cancel | as on Mali, same limits (`docs/mali_fast.md`) | the check takes 1.4 to 1.8 s |

**An Adreno gets these kernels if** it has fp16, `cl_khr_integer_dot_product`, subgroups, work-groups of 128, 16 KB of local memory and images over buffers of 16 million texels, **and** its
driver compiles all of them and allows their work-groups (tried at every start; from `gpu_cache` that costs almost nothing). Every other Adreno keeps ggml's kernels, as before.
Then `report.json` has no `"adreno"` entry and there is no check before the run, because ggml's own matmul is not exact enough to pass it (see below).

`adreno=ggml` forces ggml's kernels. `adreno=own` forces ours: a GPU that cannot run them is then an error, and the CPU takes over. For tests: `mali_mm=i8|f32`, `mali_fa=ii|ff`, `mali_fuse`, `gpu_ahead`.

## Time on the POCO F7, 50 images
| | Time | Poses |
|---|---|---|
| ggml's kernels (0.6.0) | 80.7 and 81.1 s | 52.55 mm, 1.810 deg |
| + `gpu_ahead=8` | 77.2 and 77.0 s | the same |
| + ggml's int8 matmul | 73.9 s | 49.19 mm, 0.879 deg |
| **Ours, round 1 (0.8.0)** | **35.45 s, one run** | 52.34 mm, 0.838 deg |
| **Ours, default options (0.9.0)** | **36.2 and 36.3 s** | the same |

Encoder 4.0, trunk 28.3, start with the check 1.4, load 0.8 s. 485 MB. With nothing compiled the start takes about 0.5 s longer; ggml's kernels needed 29 to 51 s.

## Is int8 as good? Yes, by the results for Mali, because the arithmetic is the same
On Mali int8 was refined on all 12 sets, twice, and is nowhere worse than the CPU beyond the noise of a repetition: 0 of 226 images of real flights over 10 cm (`docs/mali_fast.md`).
Those poses were not computed again, for this reason:
- **The int8 attention gives the same bits.** The same inputs through Mali's kernels and through these, both emulated (`stage_test outputs`, `tools/clemu/same_results.py`): 300 x 2254 and 1024 x 8050
  queries x keys are identical in every bit.
- The int8 matmul differs by 1.1e-7 at most, only in how float32 sums are rounded. Rounding to int8 itself costs 5.3e-3, 50,000 times more.
- The exact attention differs by 1.3e-6 at most; all other operations are the same kernels and the same bits.
- **On the phones** the int8 attention agrees with the scheme computed on the CPU equally well: 0.002116 on the Adreno 825, 0.00212 on the Mali-G710. All 23 operations of the check have the same errors.

Tiny differences still change a run a little: int8 rounds a value up or down. So two GPUs do not give the same poses, only equally good ones.

**The POCO's own poses** (round 1, room_even50), refined twice: 0.33 and 0.33 mm, at most 0.7 and 0.6 mm. The CPU's: 0.35 to 0.37 mm, at most 0.7; Mali's `ii`: 0.37 and 0.37.
This is the only set computed on the phone itself.

## The doubled angle error of ggml's kernels
ggml's default matmul on Adreno adds in fp16. On the phone it is off by 8.8e-3 for rows of 4096 and 4.4e-3 for rows of 1024, ours by 5.3e-3 for both. ggml's int8 form and ours, without fp16 sums, both
give about 0.85 deg instead of 1.81. That fits, but the cause was not isolated further.
ggml's attention also reads a little past a buffer (`flash_attn_kv_pad_f16`). Our path does not use it; ggml's path is unchanged.

## The 3 s between graphs (16 images, profile)
The GPU was idle for 3.05 s between graphs. Of this, **about 2.5 s lie before the network starts**: 1.9 s start, nearly all of it the check, whose exact results the CPU computes, and 0.8 s loading the weights.
Encoder, trunk and head together took 8.06 s and the GPU was busy 7.5 s, so at most 0.55 s are lost there. The first part does not grow with the number of images.
Nothing was changed: the only large item is the check, which is there for safety and shared with Mali.

## The A8X question
In ggml, knowing the 825 as A8X only changes things LoopMap does not use (other weight types, mixture of experts, 4 tokens or fewer, attention with a mask). ggml's list was left alone.

# How it was found
24 matmuls and 31 attentions were tried. The forms that lost are no longer in the code. What the numbers say:
- **Images matter for the matmul.** 8 x 8: images 5.6 ms, only the tokens from images 6.4, copied to local memory 7.5, buffers 9.3. Buffers have no level 1 cache, as Qualcomm's guide says (80-NB295-11).
  For the best attentions images are only 1 to 4 % faster than buffers; copying to local memory is much slower.
- **Large tiles are good for the matmul, bad for the attention.** 8 x 8 needs too many registers there: `ff` with 8 x 8 is nearly 4 times slower than with 4 x 4.
- The size of the wave changes little, mostly 0 to 6 %.

## Tests on the emulator (it proves results, not speed)
- Every operation is right, also with other shapes; every wrong kernel is noticed; driver errors and cancelling as on Mali; scores that are too large are computed again exactly.
- An Adreno without integer dot product, or whose driver does not compile our kernels or allows only small work-groups, gets ggml's kernels. **ggml's kernels themselves cannot run on the emulator**; the POCO ran them.
- **Mali does not change:** its kernels are identical after preprocessing to those of 0.7.0.
