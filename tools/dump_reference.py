#!/usr/bin/env python3
"""Reference fixtures for the port: inputs and intermediate results of a small case, float32.

  dump_reference.py dump  <model.safetensors> <image folder> <out dir> [--images 4] [--side 256] [--passes 2]
  dump_reference.py check <model.safetensors> <out dir>      compare with the PyTorch model, on the CPU

`dump` runs LoopMap's MLX code with float32 weights and float32 arithmetic (no quantization) and writes
one .npy per stage (little endian, C order) plus index.json (order, shape, SHA-256). `check` recomputes
the main stages with the independent PyTorch code: the differences are the noise floor of float32.

Needs the Python environment and the source of LoopMap (LOOPMAP_SRC=<folder of its repository>).
The fixtures derive from LoopMap (FAIR Noncommercial Research License); keep them out of git.
"""
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.environ["LOOPMAP_SRC"])


def write_images(path, names, c2w):
    """COLMAP images.txt, world-to-camera, same numbers as bench/poses.py."""
    from scipy.spatial.transform import Rotation
    with open(path, "w") as f:
        for i, (n, c) in enumerate(zip(names, c2w), 1):
            R = c[:3, :3].T
            q, t = Rotation.from_matrix(R).as_quat(), -R @ c[:3, 3]
            f.write(f"{i} {q[3]:.9f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {t[0]:.9f} {t[1]:.9f} {t[2]:.9f} 1 {n}\n\n")


class Store:
    def __init__(self, out):
        self.out, self.stages = Path(out), []
        self.out.mkdir(parents=True, exist_ok=True)

    def __call__(self, name, a, note=""):
        a = np.ascontiguousarray(np.array(a))
        assert name not in [s["name"] for s in self.stages], name
        if a.dtype.kind == "f":
            assert np.isfinite(a).all(), f"{name} is not finite"
        p = self.out / f"{name}.npy"
        np.save(p, a)
        self.stages.append(dict(name=name, shape=list(a.shape), dtype=str(a.dtype), note=note,
                                sha256=hashlib.sha256(p.read_bytes()).hexdigest()))


def dump(args):
    import mlx.core as mx
    from PIL import Image
    import loopmap.mlx.heads as HD
    import loopmap.mlx.layers as LY
    from loopmap.inference import decode_cameras_and_points, load_images
    from loopmap.mlx.inference import MLXLoopMapper
    import torch

    put = Store(args.out)
    files = sorted(Path(args.images_dir).glob("*.jpg"))[: args.images]
    assert len(files) == args.images, f"only {len(files)} images"
    images = load_images(files, long_side=args.side).numpy()
    F, _, H, W = images.shape
    gh, gw = H // 16, W // 16
    put("00_decoded_rgb_first", np.asarray(Image.open(files[0]).convert("RGB")), "H W 3, first image, full size")
    put("01_resized_rgb", np.rint(images * 255).astype(np.uint8).transpose(0, 2, 3, 1), "F H W 3, PIL bicubic")

    weights = {k: v for k, v in mx.load(args.model).items() if not k.startswith("dense_head.proj_conf")}
    m = MLXLoopMapper(weights, memory_efficient=False, compute_dtype=mx.float32)
    del weights
    m.dense_head = None
    assert not m.quantize_weights and F * (17 + gh * gw) <= m.accelerated_inference.dense_token_threshold
    enc = m.image_encoder
    x = (mx.array(images.transpose(0, 2, 3, 1)) - enc.mean) / enc.std
    put("02_normalized", x, "F H W 3")
    put("03_patch_embed", (mx.conv2d(x, enc.proj_w, stride=16) + enc.proj_b).reshape(F, gh * gw, -1), "F P C, rows first")
    for name, periods in (("04_rope_encoder", enc.rope_periods), ("05_rope_aggregator", m.aggregator.rope_periods)):
        put(name, mx.stack(LY.compute_2d_rope(periods, gh, gw)), "2 P 64: sin, cos")

    # Every block goes through run_dense; name it by its place in the model.
    names, prefix = {}, [""]
    for i, b in enumerate(enc.blocks): names[id(b)] = f"10_enc_{i:02d}"
    for i in range(m.depth):
        names[id(m.aggregator.frame_blocks[i])] = f"{i:02d}a_frame"
        names[id(m.aggregator.inter_frame_blocks[i])] = f"{i:02d}b_{m.aggregator.inter_frame_types[i]}"
    detailed = {"10_enc_00", "00a_frame", "00b_global", "02b_register"}
    original = LY.MLXSelfAttentionBlock.run_dense

    def run_dense(self, x, rope=None):
        out = original(self, x, rope=rope)
        n = names[id(self)]
        name = prefix[0] + n
        if n in detailed and prefix[0] in ("", "p1_"):
            b, t, c = x.shape
            h = self.norm1(x)
            q, k, v = self.project_qkv(x, rope=rope)
            a = mx.fast.scaled_dot_product_attention(q, k, v, scale=(c // self.num_heads) ** -0.5)
            a = mx.transpose(a, (0, 2, 1, 3)).reshape(b, t, c)
            r = x + self.proj(a) * self.ls1
            for s, y in (("in", x), ("norm1", h), ("qkv", self.qkv(h)), ("q", q), ("k", k), ("attn", a), ("mid", r)):
                put(f"{name}.{s}", y, "q, k: B heads T 64, after norm and RoPE" if s in "qk" else "")
        put(name, out)
        return out

    LY.MLXSelfAttentionBlock.run_dense = run_dense
    t0 = time.time()
    x0 = m._encode_images(images, None)
    put("11_x0", x0, "1 F T C: camera, 16 registers, normed patches")
    z = None
    for p in range(1, args.passes + 1):
        prefix[0] = f"p{p}_"
        if z is not None: put(f"p{p}_fused", m._fuse_tokens(x0, z), "input of this pass")
        cached, z = m.aggregator(x0 if z is None else m._fuse_tokens(x0, z), (gh, gw), memory_config=None,
                                 accel_config=m.accelerated_inference, retain_dense=p == args.passes,
                                 session=LY.MLXAcceleratedSession())
    head = m.camera_head
    special = cached[m.depth - 1][:, :, :17]
    put("20_head_in", special, "1 F 17 2C: after frame block 23, after inter-frame block 23")
    h = head.token_norm(special).reshape(1, F * 17, -1)
    put("21_head_norm", h)
    for i, b in enumerate(head.trunk):
        h = b(h); put(f"22_head_block_{i}", h)
    h = head.trunk_norm(h.reshape(1, F, 17, -1)[:, :, 0]); put("23_head_trunk_norm", h)
    put("24_head_raw", head.branch_fc2(HD._gelu(head.branch_fc1(h))), "1 F 9 before the activation")
    pose = np.array(head(cached[m.depth - 1], 17)); put("25_pose_encoding", pose, "t(3), q xyzw(4), fov h w(2)")
    c2w = decode_cameras_and_points(torch.from_numpy(pose), torch.ones(1, F, H, W))[0][0].numpy()
    put("26_camera_to_world", c2w, "F 4 4, relative to the first view")
    write_images(put.out / "images.txt", [f.name for f in files], c2w.astype(float))
    json.dump(dict(images=[f.name for f in files], size_hw=[H, W], passes=args.passes, dtype="float32",
                   mlx=mx.__version__, stages=put.stages), open(put.out / "index.json", "w"), indent=1)
    print(f"{len(put.stages)} stages, {time.time() - t0:.1f} s, peak {mx.get_peak_memory() / 2**30:.2f} GiB")


def check(args):
    import torch
    from safetensors import safe_open
    from loopmap.models.loopmap import LoopMap
    out = Path(args.out); index = json.load(open(out / "index.json")); bad = 0
    for s in index["stages"]:
        bad += hashlib.sha256((out / f"{s['name']}.npy").read_bytes()).hexdigest() != s["sha256"]
    print("checksums:", "ok" if not bad else f"{bad} differ")
    with torch.device("meta"): m = LoopMap()
    with safe_open(args.model, "pt") as f:
        state = {k: f.get_tensor(k) for k in f.keys() if not k.startswith("dense_head.")}
    missing = m.load_state_dict(state, strict=False, assign=True)
    assert not missing.unexpected_keys and all(k.startswith("dense_head.") for k in missing.missing_keys), missing
    m.dense_head = None
    m.image_encoder._image_mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 1, 3, 1, 1)
    m.image_encoder._image_std = torch.tensor((0.229, 0.224, 0.225)).view(1, 1, 3, 1, 1)
    m.accelerated_inference = m.memory_efficient_inference = None
    m.eval()
    worst = [0.0]

    def compare(name, t):
        a, b = np.load(out / f"{name}.npy").astype(np.float64), t.detach().numpy().astype(np.float64)
        b = b.reshape(a.shape); d = np.abs(a - b)
        rel = float(np.linalg.norm(d) / np.linalg.norm(a)); worst[0] = max(worst[0], rel)
        print(f"{name:24s} max {d.max():.2e}  rms {np.sqrt((d**2).mean()):.2e}  relative {rel:.2e}")

    images = torch.from_numpy(np.load(out / "01_resized_rgb.npy").transpose(0, 3, 1, 2).astype(np.float32) / 255)[None]
    pfx = [""]; hooks = []
    def hook(name): return lambda mod, i, o: compare(pfx[0] + name, o[0] if isinstance(o, (list, tuple)) else o)
    for i, b in enumerate(m.image_encoder.patch_embed.blocks): hooks.append(b.register_forward_hook(hook(f"10_enc_{i:02d}")))
    types = m.aggregator.inter_frame_attention_types
    for i in range(24):
        m.aggregator.frame_blocks[i].register_forward_hook(hook(f"{i:02d}a_frame"))
        m.aggregator.inter_frame_blocks[i].register_forward_hook(hook(f"{i:02d}b_{types[i]}"))
    for i, b in enumerate(m.camera_head.trunk): b.register_forward_hook(hook(f"22_head_block_{i}"))
    with torch.inference_mode():
        r = m.initialize_latent_state(images); compare("11_x0", r.original_tokens); z = None
        for p in range(1, index["passes"] + 1):
            pfx[0] = f"p{p}_"
            if z is not None: compare(f"p{p}_fused", m._fuse_tokens(r.original_tokens, z))
            outputs, start, z = m.refine_latent_once(images, r, z)
        pfx[0] = ""
        compare("20_head_in", outputs[-1][:, :, :17])
        compare("25_pose_encoding", m.camera_head(outputs, start))
    print(f"largest relative difference {worst[0]:.2e}")
    sys.exit(bool(bad))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = a.add_subparsers(dest="cmd", required=True)
    d = s.add_parser("dump"); d.add_argument("model"); d.add_argument("images_dir"); d.add_argument("out")
    for k, v in (("images", 4), ("side", 256), ("passes", 2)): d.add_argument(f"--{k}", type=int, default=v)
    c = s.add_parser("check"); c.add_argument("model"); c.add_argument("out")
    args = a.parse_args(); globals()[args.cmd](args)
