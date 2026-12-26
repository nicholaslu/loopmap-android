#!/usr/bin/env python3
"""Compare a float GGUF model with the original weights: check_model.py <model.safetensors> <f32 or f16 .gguf>
An independent reader (numpy only for GGUF), so a mistake in the converter shows."""
import struct, sys
import numpy as np
from safetensors import safe_open

src, path = sys.argv[1:3]
f = open(path, "rb"); rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]
string = lambda: f.read(rd("Q")).decode()
assert f.read(4) == b"GGUF" and rd("I") == 3
nt, nkv = rd("Q"), rd("Q")
for _ in range(nkv):
    k, t = string(), rd("I"); v = string() if t == 8 else rd({4: "I", 5: "i", 6: "f"}[t]); print(k, "=", v)
info = {}
for _ in range(nt):
    n = string(); d = [rd("Q") for _ in range(rd("I"))]; t = rd("I"); info[n] = (d[::-1], t, rd("Q"))
base = -(-f.tell() // 32) * 32
data = np.memmap(path, mode="r")
def T(n):
    d, t, o = info[n]; ty = {0: np.float32, 1: np.float16}[t]
    return np.frombuffer(data, ty, int(np.prod(d)), base + o).reshape(d).astype(np.float32), t
P = {f"enc.{i}": f"image_encoder.patch_embed.blocks.{i}" for i in range(24)}
P |= {f"trunk.{i}.{a}": f"aggregator.{b}.{i}" for i in range(24) for a, b in (("frame", "frame_blocks"), ("inter", "inter_frame_blocks"))}
P |= {f"head.{i}": f"camera_head.trunk.{i}" for i in range(4)}
E = "image_encoder.patch_embed."
S = {"enc.patch": E + "patch_embed.proj", "enc.norm": E + "norm", "trunk.fusion": "token_fusion", "head.token_norm": "camera_head.token_norm",
     "head.trunk_norm": "camera_head.trunk_norm", "head.branch1": "camera_head.camera_branch.0", "head.branch2": "camera_head.camera_branch.2"}
R = {"enc.cls": E + "cls_token", "enc.storage": E + "storage_tokens", "enc.periods": E + "rope_embed.periods", "trunk.periods": "aggregator.rope_embed.periods",
     "trunk.camera_token": "camera_token", "trunk.register_token": "register_token"}
worst = 0; seen = set()
with safe_open(src, "np") as st:
    def same(name, want):
        global worst
        got, t = T(name); seen.add(name); want = want.reshape(got.shape)
        if t == 1: want = want.astype(np.float16).astype(np.float32)
        worst = max(worst, float(np.abs(got - want).max()))
    for g, o in P.items():
        for a, b in (("norm1", "norm1"), ("norm2", "norm2"), ("proj", "attn.proj"), ("fc1", "mlp.fc1"), ("fc2", "mlp.fc2"), ("q_norm", "attn.q_norm"), ("k_norm", "attn.k_norm")):
            if "norm" in b and "attn" in b and not g.startswith("trunk"): continue
            for x in ("weight", "bias"): same(f"{g}.{a}.{x}", st.get_tensor(f"{o}.{b}.{x}"))
        w = st.get_tensor(o + ".attn.qkv.weight"); c = w.shape[1]
        same(g + ".q.weight", w[:c]); same(g + ".kv.weight", w[c:])
        b = st.get_tensor(o + ".attn.qkv.bias") * st.get_tensor(o + ".attn.qkv.bias_mask")
        if g.startswith("head"): same(g + ".q.bias", b[:c]); same(g + ".kv.bias", b[c:])
        else: assert not b.any() and g + ".q.bias" not in info
        for l in ("ls1", "ls2"): same(f"{g}.{l}", st.get_tensor(f"{o}.{l}.gamma"))
    for g, o in S.items():
        for x in ("weight", "bias"): same(f"{g}.{x}", st.get_tensor(f"{o}.{x}"))
    for g, o in R.items(): same(g, st.get_tensor(o))
assert seen == set(info), set(info) - seen
print(len(seen), "tensors, largest difference", worst); sys.exit(worst != 0)
