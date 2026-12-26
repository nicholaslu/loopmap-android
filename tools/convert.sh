#!/usr/bin/env bash
# Convert LoopMap's weights and write checksums: tools/convert.sh <model.safetensors> <out dir> [type ...]
# Types: q4_0 q4_k q4_1 f16 f32. Needs build/host/convert (cmake -S native -B build/host -G Ninja && cmake --build build/host).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC=$1; OUT=$2; shift 2; [ $# -gt 0 ] || set -- q4_0 q4_k
mkdir -p "$OUT"
for t in "$@"; do
  f="loopmap-poses-$t.gguf"
  "$ROOT/build/host/convert" "$SRC" "$OUT/$f.part" "$t"
  mv "$OUT/$f.part" "$OUT/$f"
  (cd "$OUT" && shasum -a 256 "$f" > "$f.sha256" && cat "$f.sha256" && stat -f '%z bytes' "$f")
done
