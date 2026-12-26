# LoopMap inference, camera poses only

Read from `loopmap/mlx/*.py`, `loopmap/models/*` and `loopmap/inference.py`, and checked by running both
the MLX and the PyTorch code in float32 (`tools/dump_reference.py`). Shapes are in C order (last index
fastest). F = images, H x W = network input, gh = H/16, gw = W/16, P = gh*gw patches, T = 17 + P tokens per
image, C = 1024.

| Case | H x W | P | T | F*T, 50 images | F*T, 100 images |
|---|---|---|---|---|---|
| 256 px, 16:9 | 144 x 256 | 144 | 161 | 8,050 | 16,100 |

## Overview

    images -> preprocess -> encoder (24 blocks, once) -> x0
    pass 1:  z1 = trunk(x0)
    pass k:  zk = trunk(fusion(x0, z(k-1)))      same weights in every pass
    last pass: 17 special tokens of layer 23 -> camera head -> 9 numbers per image -> pose

## 1. Input

1. Decode the JPEG to RGB, apply the EXIF orientation. Sort files by name.
2. Size from the **first** image: `scale = 256 / max(h, w)`, each side `max(16, floor(side*scale/16 + 0.5)*16)`.
   All images use that size. With `strict`, an aspect ratio more than 1 % off the first is an error.
3. Resize with Pillow's `BICUBIC` on 8-bit RGB: a = -0.5, support widened by the downscale factor
   (antialiased), horizontal then vertical pass, 8-bit rounding after each. The port must reproduce this;
   an ordinary bicubic without antialiasing gives different pixels.
4. `/ 255`, then `(x - mean) / std`, mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225).

## 2. Transformer block (all 76 blocks)

    h = LayerNorm(x)                          eps 1e-5, weight and bias
    q, k, v = split(h @ qkv.weight.T [+ bias * bias_mask])   order q, k, v; then 16 heads
    q, k = q_norm(q), k_norm(k)               trunk only: LayerNorm over the 64 numbers of one head
    q, k = RoPE(q, k)                         encoder and frame blocks only, patch tokens only
    a = softmax(q k^T / sqrt(head_dim)) v     no mask
    x = x + ls1 * proj(a)
    x = x + ls2 * fc2(gelu(fc1(LayerNorm(x))))      exact GELU (erf), hidden size 4 x width

| | Blocks | Width | Head size | q/k norm | RoPE | qkv bias used |
|---|---|---|---|---|---|---|
| Encoder | 24 | 1024 | 64 | no | yes | no: mask and bias are all 0 |
| Trunk, frame | 24 | 1024 | 64 | yes | yes | **no: a nonzero bias is stored, its mask is all 0** |
| Trunk, inter-frame | 24 | 1024 | 64 | yes | no | **no**, same |
| Camera head | 4 | 2048 | 128 | no | no | q and v yes, k no (mask 1, 0, 1) |

A converter that copies `qkv.bias` without its mask gives wrong results without any error.

## 3. Position encoding

Precomputed sin and cos, `P x 64`, one table for the encoder, one for the frame blocks (the stored
periods differ slightly: exact powers of 100 in the trunk, rounded in the encoder).

- `yh = 2*(row + 0.5)/max(gh, gw) - 1`, `xw = 2*(col + 0.5)/max(gh, gw) - 1` (both divided by the longer side).
- angles = `2*pi*[yh/periods(16), xw/periods(16)]` = 32 numbers, repeated twice = 64.
- `t' = t*cos + rot(t)*sin`, `rot(t) = [-t[32:64], t[0:32]]`: number i pairs with i + 32.

Plan: use these tables with multiply, concat and add rather than ggml's own `ggml_rope`, whose pairing and
frequencies would have to match exactly. Prefix tokens (5 in the encoder, 17 in the trunk) are not rotated.
Nothing encodes the image index; only the first image is told apart, by its own special tokens.

## 4. Encoder (DINOv3 ViT-L/16), each image on its own

`Conv2d(3, 1024, 16, stride 16)` + bias -> P patches, rows first -> `[cls, 4 storage tokens, patches]`
(149 tokens) -> 24 blocks -> drop the first 5 -> LayerNorm. `mask_token` is unused.

**Value range:** in the fixture the cls/storage tokens reach **113,821** from block 0 on, above the fp16
maximum of 65,504. The residual stream must be float32 (or bf16) on every backend. The values that enter
attention are after the LayerNorm and small (qkv of block 0: up to 25), so fp16 looks possible there.

## 5. Token layout

`x0 = [camera token, 16 register tokens, P patches]`, `F x T x C`. `camera_token` (1,2,1,C) and
`register_token` (1,2,16,C): index 0 for the first image, index 1 for all others.

## 6. Trunk, layers 0 to 23, per pass

1. `frame_blocks[i]` on `F x T x C`: attention inside each image, with RoPE.
2. `inter_frame_blocks[i]`:
   - i in {2, 6, 9, 14, 20}, "register": only the 17 special tokens of all images, one sequence of F*17;
     patch tokens pass unchanged.
   - the other 19, "global": all F*T tokens in one sequence.

There is no norm at the end. The state z is the output of inter-frame block 23, all tokens, float32.
Between passes: `input = x0 @ W[:, :1024].T + z @ W[:, 1024:].T + b` (`token_fusion`, W is 1024 x 2048).
Nothing else carries over. A fixed number of passes means `adaptive_stopping=False`; the default would
stop early once the latent change falls below 0.2.

### `accelerate="auto"` at this size: nothing

It resolves to `balanced`: sparse (k-means) attention in the global blocks only when F*T > **53,248**.
100 images at 144x256 have 16,100 tokens; the limit is passed above 330 images. So attention is dense
and exact, and `sparse_attention.py` is not needed. `memory_efficient="auto"` only splits above 65,536
tokens (no effect here) and turns on 8-bit weights, which `compact.py` changes to 4.

## 7. Camera head

Input, last pass only: special tokens of layer 23, `concat(after frame block 23, after inter-frame block 23)`
= `F x 17 x 2048`. LayerNorm -> 4 blocks on one sequence of F*17 tokens -> take each camera token ->
LayerNorm -> Linear 2048->1024 -> GELU -> Linear 1024->9.

Layers 4, 11 and 17 are kept only for the depth head, which the port drops. In the last pass, block 23
needs queries and the MLP only for the 17 special tokens per image (keys and values for all).

## 8. Pose

`[tx ty tz | qx qy qz qw | fov_h fov_w]`; `fov = max(raw, 0) + 0.01` (field of view, not needed for
poses). R from the quaternion, normalized by `2/|q|^2`. (R, t) is **world-to-camera**, OpenCV axes.
Then camera-to-world, multiplied by the inverse of the first one, so image 1 is the identity.
`images.txt`: the inverse again, `id qw qx qy qz tx ty tz 1 name` and an empty line, 9 decimals. Scale is
arbitrary. On non-finite poses the original raises an error; the port should fail too.

## 9. Tensors

1,413 in the file, 1,146,158,153 values, all float32. `N` = block number.

| Tensor | Shape | Port |
|---|---|---|
| `image_encoder.patch_embed.patch_embed.proj.{weight,bias}` | 1024x3x16x16, 1024 | float |
| `image_encoder.patch_embed.{cls_token,storage_tokens}` | 1x1x1024, 1x4x1024 | float |
| `image_encoder.patch_embed.rope_embed.periods`, `aggregator.rope_embed.periods` | 16 | float32 |
| `image_encoder.patch_embed.norm.{weight,bias}` | 1024 | float |
| `camera_token`, `register_token` | 1x2x1x1024, 1x2x16x1024 | float |
| `token_fusion.{weight,bias}` | 1024x2048, 1024 | float |
| `camera_head.{token_norm,trunk_norm}.{weight,bias}` | 2048 | float |
| `camera_head.camera_branch.0.{weight,bias}` | 1024x2048, 1024 | 4 bit, float |
| `camera_head.camera_branch.2.{weight,bias}` | 9x1024, 9 | float |
| `image_encoder.patch_embed.mask_token`, `dense_head.*` | | not used |

Each block, with width w = 1024 (camera head: 2048). Prefixes: `image_encoder.patch_embed.blocks.N` (24),
`aggregator.frame_blocks.N` (24), `aggregator.inter_frame_blocks.N` (24), `camera_head.trunk.N` (4).

| Tensor | Shape | Port |
|---|---|---|
| `.attn.qkv.weight` | 3w x w | 4 bit |
| `.attn.qkv.bias`, `.attn.qkv.bias_mask` | 3w | camera head: multiply them; else drop both |
| `.attn.{q_norm,k_norm}.{weight,bias}` | 64 | trunk only, float |
| `.attn.proj.{weight,bias}` | w x w, w | 4 bit, float |
| `.mlp.fc1.{weight,bias}` | 4w x w, 4w | 4 bit, float |
| `.mlp.fc2.{weight,bias}` | w x 4w, w | 4 bit, float |
| `.norm1.{weight,bias}`, `.norm2.{weight,bias}` | w | float |
| `.ls1.gamma`, `.ls2.gamma` | w | float |

4-bit candidates: 1,109,393,408 values, 99.6 % of what the port uses.

## 10. Reference noise floor

4 images of `room_even50`, 2 passes, MLX (GPU) against PyTorch (CPU), both float32: largest relative
difference (L2) of any compared stage **3.3e-5**; pose encoding 9.5e-7 relative, at most 3.0e-6 absolute.
In the encoder the relative figure is dominated by the huge tokens above, so also compare `11_x0`
(5.1e-6), which holds only the normed patches and the special tokens.
