#!/usr/bin/env bash
# Collect everything tests/vulkan_test.sh needs in out/vulkan_test (not in git; it holds LoopMap weights: noncommercial
# research only, do not publish). Needs ./build_android.sh, models/loopmap-poses-q4_0.gguf and fixtures/room4_q4_0 (README.md).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; O="$ROOT/out/vulkan_test"; F="$ROOT/fixtures/room4_q4_0"
mkdir -p "$O/bin" "$O/images" "$O/room4_q4_0"
cp "$ROOT/out/arm64-v8a/"{loopmap_cli,stage_test,libloopmap_android.so} "$O/bin/"
cp -c "$ROOT/models/loopmap-poses-q4_0.gguf" "$O/model.gguf"
cp -L "$ROOT/fixtures/ref/sets/room_even50/pinhole/"*.jpg "$O/images/"; cp "$ROOT/fixtures/ref/sets/room_even50/gt_images.txt" "$O/reference.txt"
for s in 00_decoded_rgb_first 01_resized_rgb 03_patch_embed 10_enc_00 10_enc_11 10_enc_23 11_x0 p1_00a_frame p1_00b_global p1_02b_register p1_11b_global p1_23a_frame \
         p2_fused p2_00a_frame p2_11b_global p2_23a_frame 20_head_in 21_head_norm 22_head_block_0 22_head_block_3 23_head_trunk_norm 24_head_raw 26_camera_to_world; do cp "$F/$s.npy" "$O/room4_q4_0/"; done
touch "$O/room4_q4_0/SUBSET"; cp "$ROOT/tests/vulkan_test.sh" "$O/"; chmod 755 "$O/vulkan_test.sh"
(cd "$O" && find bin images room4_q4_0 model.gguf reference.txt -type f | sort | xargs shasum -a 256 > SHA256SUMS; du -sh .; stat -f '%z %N' bin/* model.gguf vulkan_test.sh reference.txt SHA256SUMS; du -sh images room4_q4_0)
