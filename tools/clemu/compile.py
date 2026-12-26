#!/usr/bin/env python3
"""Compile an OpenCL C program for this Mac: compile.py <source.cl> <options> <out.dylib> <clang>. Used by clemu.cc."""
import os, re, subprocess, sys
from pathlib import Path
src, opts, out, clang = sys.argv[1:5]; opts = opts.replace(*os.environ.get("CLEMU_REPLACE", ":").split(":")) if os.environ.get("CLEMU_REPLACE") else opts; here = Path(__file__).resolve().parent
opts = [o for o in opts.replace("-D ", "-D").split() if o]
std = next((o for o in opts if o.startswith("-cl-std=")), "-cl-std=CL3.0"); defs = [o for o in opts if o.startswith("-D")]
flags = [clang, "-x", "cl", std, "-target", "arm64-apple-macos14", "-mcpu=apple-m1", "-Xclang", "-cl-ext=+all", "-Xclang", "-finclude-default-header", "-O2", "-ffast-math", "-w", *defs]
bare = [f for i, f in enumerate(flags) if f != "-finclude-default-header" and flags[i + 1:i + 2] != ["-finclude-default-header"]]
text = subprocess.run([*bare, "-E", "-P", src], capture_output=True, text=True)
if text.returncode: sys.exit(text.stderr[-3000:])
text = re.sub(r"__attribute__\s*\(\((?:[^()]|\([^()]*\))*\)\)", " ", text.stdout); wrap = []
for m in re.finditer(r"\b(?:__)?kernel\s+void\s+(\w+)\s*\(([^)]*)\)\s*\{", text):  # a caller with one ulong per argument, and what each argument is
    kinds, call = "", []
    for i, a in enumerate(x.strip() for x in m[2].split(",")):
        ty = re.sub(r"\b\w+\s*$", "", a).strip() if not a.endswith("*") else a
        if "image1d_buffer_t" in a: kinds += "i"; call.append(f"(image1d_buffer_t)a[{i}]")
        elif "*" in a: kinds += "l" if re.search(r"\b(__)?local\b", a) else "c" if re.search(r"\bconst\b", a) else "g"; call.append(f"({ty})a[{i}]")
        else: kinds += "s"; ty = re.sub(r"\bconst\b", "", ty); call.append(f"*(__private {ty} *)&a[{i}]")
    wrap.append(f'__constant char clemu_kinds_{m[1]}[] = "{kinds}"; void clemu_call_{m[1]}(__private ulong * a) {{ {m[1]}({", ".join(call)}); }}')
unit = Path(out).with_suffix(".unit.cl")
unit.write_text(f'#include "{here}/builtins.h"\n' + Path(src).read_text() + "\n" + "\n".join(wrap) + "\n")
r = subprocess.run([*flags, "-shared", "-undefined", "dynamic_lookup", "-Wl,-w", str(unit), "-o", out], capture_output=True, text=True)
sys.exit(r.stderr[-3000:] if r.returncode else 0)
