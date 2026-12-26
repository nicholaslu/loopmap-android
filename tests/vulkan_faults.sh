#!/usr/bin/env bash
# Faults of a Vulkan GPU, made on this Mac: each must end with a correct result from the CPU and the reason in report.json.
#   LOOPMAP_VULKAN_LIB=<libMoltenVK.dylib of some installed program> tests/vulkan_faults.sh [<model.gguf>]
# Needs build/host-vk (cmake -S native -B build/host-vk -G Ninja -DLOOPMAP_VULKAN=ON). See native/host/vulkan_host.cc.
set -uo pipefail
cd "$(dirname "$0")/.."; MODEL="${1:-models/loopmap-poses-q4_0.gguf}"; T="$PWD/build/t/vkfaults"; CLI=build/host-vk/loopmap_cli; ST=build/host-vk/stage_test
rm -rf "$T"; mkdir -p "$T/img" "$T/r"; for f in $(ls fixtures/ref/sets/room_even50/pinhole | head -2); do cp "fixtures/ref/sets/room_even50/pinhole/$f" "$T/img/"; done
run() { local n=$1; shift; mkdir -p "$T/$n"; "$CLI" image_dir="$T/img" output_dir="$T/$n" model="$MODEL" passes=1 threads=2 "$@" > "$T/$n.out" 2> "$T/$n.err"; }
run cpu gpu=0 || { echo "the CPU run failed"; exit 1; }
run gpu gpu=vulkan gpu_check=1 gpu_cache="$T/c"
judge() { # judge <name> <exit code> <CPU|Vulkan> <text wanted in the note>
  local s; s=$(grep -o '"backend": "[^"]*", \|"note": "[^"]*"' "$T/$1/report.json" 2>/dev/null | tr -d '\n')
  local how=ok; [ "$2" = 0 ] && [[ "$s" == *"\"backend\": \"$3\""* ]] && [[ "$s" == *"$4"* ]] || how=FAIL
  if [ "$3" = CPU ]; then cmp -s "$T/$1/images.txt" "$T/cpu/images.txt" || how="FAIL other poses"; else  # other programs round differently: the poses must agree to 1e-4
    python3 - "$T/$1/images.txt" "$T/gpu/images.txt" <<'P' || how="FAIL other poses"
import sys
a, b = ([x for l in open(f) if ".jpg" in l for x in l.split()[1:8]] for f in sys.argv[1:])
sys.exit(not (a and len(a) == len(b) and max(abs(float(x) - float(y)) for x, y in zip(a, b)) < 1e-4))
P
  fi
  echo "$how $1: exit $2, ${s:0:330}" > "$T/r/$1"
}
fault() { # fault <name> <wanted> <VAR=value> [options]
  local n=$1 w=$2 e=$3; shift 3
  (export "$e"; run "$n" gpu=vulkan "$@"); judge "$n" $? CPU "$w"
}
judge gpu 0 Vulkan ""
{ fault no_library "no Vulkan library" LOOPMAP_VULKAN_LIB=/nowhere.dylib
  fault no_gpu "ran on the CPU" VKT_NO_GPU=1
  fault no_device "ran on the CPU" VKT_NO_FEATURES=1
  fault pipeline "ran on the CPU" VKT_PIPELINE=5
  fault wrong "wrong results" VKT_SKIP=1 gpu_check=1; } &
{ fault lost_in_check "ran on the CPU" VKT_LOST=4 gpu_check=1
  fault lost_early "ran on the CPU" VKT_LOST=30
  fault lost_late "ran on the CPU" VKT_LOST=300
  fault hang "ran on the CPU" VKT_HANG=200
  fault memory_at_start "ran on the CPU" VKT_MEMORY=1; } &
{ fault memory_later "ran on the CPU" VKT_MEMORY=6
  fault fast_refused "wrong results" A=1 vk_fast=1 gpu_check=1
} &
{ run auto gpu=auto; judge auto $? Vulkan "without opencl"
  run opencl gpu=opencl; judge opencl $? CPU "built without opencl"
  cp -R "$T/c" "$T/cut"; for f in $(find "$T/cut" -type f); do head -c 700 "$f" > "$f.x"; mv "$f.x" "$f"; done
  run cache_cut gpu=vulkan gpu_cache="$T/cut"; judge cache_cut $? Vulkan ""
  cp -R "$T/c" "$T/bad"; for f in $(find "$T/bad" -type f); do printf 'x' | dd of="$f" bs=1 seek=600 conv=notrunc 2>/dev/null; done
  run cache_bad gpu=vulkan gpu_cache="$T/bad"; judge cache_bad $? Vulkan ""
  run cache_ro gpu=vulkan gpu_cache=/dev/null/x; judge cache_ro $? Vulkan ""
  (export VKT_MALI=1; run mali gpu=vulkan gpu_check=1 gpu_cache="$T/mali_c"); judge mali $? Vulkan ""
  # programs for subgroups of 16 on a GPU with 32: noticed, and the attention without subgroups does not mind
  fault subgroups "wrong results" VKT_MALI=2 gpu_check=1
  (export VKT_MALI=2 GGML_VK_FA_NO_SUBGROUPS=1; run no_subgroups gpu=vulkan gpu_check=1); judge no_subgroups $? Vulkan ""; } &
wait
# every operation of the check must notice that the GPU did nothing
n=$(LOOPMAP_BACKEND=vulkan "$CLI" probe gpu=vulkan 2>/dev/null | grep -o '"operation"' | wc -l | tr -d ' ')
seq 0 $((n - 1)) | xargs -P 6 -I{} sh -c 'LOOPMAP_BACKEND=vulkan VKT_SKIP_ALL=1 '"$ST"' op {} "" 2>/dev/null | grep -q "RESULT ok" && echo "FAIL operation {}: a GPU that does nothing was not noticed"' > "$T/r/zz_skipped"
echo "ok $n operations tried with a GPU that does nothing" >> "$T/r/zz_skipped"
cat "$T"/r/*; bad=$(cat "$T"/r/* | grep -c "^FAIL"); echo "$bad failed"; exit $((bad > 0))
