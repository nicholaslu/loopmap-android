#!/usr/bin/env bash
# Collect what tests/mali_final.sh needs in out/mali_final (not in git): only the programs; model and images come from out/mali_test.
# Needs ./build_android.sh and out/mali_test (tools/pack_mali_test.sh).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; O="$ROOT/out/mali_final"
mkdir -p "$O/bin"
cp "$ROOT/out/arm64-v8a/"{loopmap_cli,stage_test,libloopmap_android.so} "$O/bin/"
cp "$ROOT/tests/mali_final.sh" "$O/"; chmod 755 "$O/mali_final.sh"
(cd "$O" && shasum -a 256 bin/* > SHA256SUMS; du -sh .; stat -f '%z %N' bin/* mali_final.sh)
