#!/usr/bin/env bash
# Faults on the emulated GPU: each must end with a correct result from the CPU and the reason in report.json.
#   tools/clemu/test_faults.sh [<model.gguf> [mali|adreno]]     the two parts can run side by side; needs build/host-cl (cmake -DLOOPMAP_CLEMU=ON)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"; source tools/clemu/env.sh
MODEL="${1:-models/loopmap-poses-q4_0.gguf}"; PART="${2:-all}"; T="$ROOT/build/t/faults_$PART"; CLI=build/host-cl/loopmap_cli; bad=0
rm -rf "$T"; mkdir -p "$T/img"; for f in $(ls fixtures/ref/sets/room_even50/pinhole | head -2); do cp "fixtures/ref/sets/room_even50/pinhole/$f" "$T/img/"; done
run() { "$CLI" image_dir="$T/img" output_dir="$T/$1" model="$MODEL" passes=1 "${@:2}" > "$T/$1.out" 2> "$T/$1.err"; echo $?; }
echo "cpu: exit $(run cpu)"
case_() { # case_ <name> <text wanted in the note> [VAR=value ...] -- [key=value ...]
  local name=$1 want=$2 e=() o=(); shift 2
  while [ $# -gt 0 ] && [ "$1" != -- ]; do e+=("$1"); shift; done; [ $# -gt 0 ] && shift; o=("$@")
  mkdir -p "$T/$name"; echo old > "$T/$name/images.txt"
  local rc; rc=$(env "${e[@]}" bash -c "$(declare -f run); CLI='$CLI'; T='$T'; MODEL='$MODEL'; run $name gpu=1 ${o[*]:-}")
  local r; r=$(python3 - "$T/$name" "$T/cpu" "$want" <<'P'
import json, sys
d, c, want = sys.argv[1:]
j = json.load(open(d + "/report.json")); same = open(d + "/images.txt").read() == open(c + "/images.txt").read()
print(("ok   " if want in j["note"] and j["device"] == "CPU" and same else "FAIL ") + ("same poses as the CPU; " if same else "OTHER POSES; ") + j["device"] + "; " + j["note"][:230])
P
) || r="FAIL no report"
  case $r in ok*) ;; *) bad=$((bad + 1)) ;; esac; echo "$name: exit $rc, $r"
}
passes() { # passes <name> <text wanted in what is printed> [VAR=value ...]
  local n=$1 w=$2; shift 2
  env "$@" CLEMU_STATS=1 "$CLI" probe > "$T/$n.out" 2> "$T/$n.err"; local rc=$?
  if [ $rc = 0 ] && grep -q '"passed": true' "$T/$n.out" && cat "$T/$n.out" "$T/$n.err" | grep -q "$w"; then echo "$n: ok"; else echo "$n: FAIL"; bad=$((bad + 1)); fi
}
if [ "$PART" != adreno ]; then  # ---- Mali, and in general
case_ unknown_gpu "unsupported GPU" CLEMU_NAME="PowerVR (clemu)"
case_ no_fp16 "does not support FP16" CLEMU_NO_FP16=1
case_ matmul_does_not_compile "fails on request" CLEMU_FAIL_BUILD=mm_mali_q8
case_ attention_does_not_compile "fails on request" CLEMU_FAIL_BUILD=fa_mali_block -- gpu_check=0
case_ driver_error_early "clEnqueueNDRangeKernel" CLEMU_FAIL_ENQUEUE=3
case_ driver_error_in_encoder "clEnqueueNDRangeKernel" CLEMU_FAIL_ENQUEUE=300 -- gpu_check=0
case_ driver_error_in_trunk "clEnqueueNDRangeKernel" CLEMU_FAIL_ENQUEUE=1500 -- gpu_check=0
case_ driver_error_no_graph_ahead "clEnqueueNDRangeKernel" CLEMU_FAIL_ENQUEUE=1000 -- gpu_check=0 gpu_ahead=0
case_ aborted_like_on_the_pixel "attention, 161 tokens, f32: OpenCL error -14" CLEMU_ABORT=fa_mali_block
case_ aborted_later "OpenCL error -14" CLEMU_ABORT=mali_rope -- gpu_check=0
for k in mm_mali mm_mali_q8 fa_mali_block fa_pack_k8 fa_pack_v8 mali_norm mali_rope kernel_norm; do case_ wrong_$k "wrong results" CLEMU_WRONG=$k; done
case_ wrong_mm_mali_f32 "wrong results" CLEMU_WRONG=mm_mali -- mali_mm=f32
case_ wrong_block_fp16 "wrong results" CLEMU_WRONG=fa_mali_block -- mali_fa=pp
case_ wrong_packing_fp16 "wrong results" CLEMU_WRONG=fa_pack_k -- mali_fa=pp
case_ wrong_split "wrong results" CLEMU_WRONG=fa_mali_values
# one wrong number in the result of any kernel must be noticed by the check
for k in $(CLEMU_STATS=1 "$CLI" probe 2>&1 >/dev/null | sed -n 's/^clemu: \([a-z0-9_]*\) .*launches.*/\1/p'); do
  CLEMU_WRONG=$k "$CLI" probe > "$T/w.out" 2>/dev/null && { echo "wrong $k: FAIL not noticed"; bad=$((bad + 1)); } || echo "wrong $k: ok, noticed: $(grep -o '"operation": "[^"]*", "on_gpu": true, "relative": [^,]*, "largest": [^,]*, "ok": false' "$T/w.out" | head -1 | cut -d'"' -f4)"
done
# other forms where a driver allows only work-groups of 32, or has no integer dot product: still right
passes small_work_groups "fa_mali_scores .* launches" CLEMU_KERNEL_WG=32
passes no_integer_dot_product "fa_pack_k .* launches" CLEMU_NO_DOT=1
# scores that are too large: the run goes on, the layers are computed again exactly
mkdir -p "$T/again"; GGML_OPENCL_MALI_FA_SHORT=100 LOOPMAP_LARGEST_SCORE=1 run again gpu=1 > /dev/null; r=$(grep -o '"backend.*"weights' "$T/again/report.json")
case $r in *'"OpenCL"'*'"note": ""'*'"exact_layers": "0 1 '*) echo "large_scores: ok, $r" ;; *) echo "large_scores: FAIL $r"; bad=$((bad + 1)) ;; esac
# cancelled in the check and later (first a long run: the emulator starts slowly): the next run in the same process must use the GPU again
if GGML_OPENCL_MALI_FA_SHORT=100 build/host-cl/stage_test cancel "$T/img" "$MODEL" "$T/cancel_cache" 8 0.5 1.5 3 6 > "$T/cancel.out" 2> "$T/cancel.err" && ! grep -q "(CPU)" "$T/cancel.out"; then echo "cancel: ok"; else echo "cancel: FAIL"; bad=$((bad + 1)); fi; cat "$T/cancel.out"
fi; if [ "$PART" != mali ]; then  # ---- Adreno
# Our kernels by default, in groups of the size that was the fastest on the 825
A=(CLEMU_NAME="QUALCOMM Adreno(TM) 825")
passes adreno_own "fa_adreno .* launches" "${A[@]}"; passes adreno_own_matmul "mm_adreno .* launches" "${A[@]}"
passes adreno_exact "fa_adreno .* launches" "${A[@]}" GGML_OPENCL_MALI_FA=ff GGML_OPENCL_MALI_MM=f32
for k in mm_adreno mm_mali_q8 fa_adreno fa_pack_q8 fa_pack_k8 fa_pack_v8 fa_pack_f fa_pack_kv mali_norm mali_rope; do
  env "${A[@]}" CLEMU_WRONG=$k "$CLI" probe > "$T/w.out" 2>/dev/null && { echo "adreno, wrong $k: FAIL not noticed"; bad=$((bad + 1)); } || echo "adreno, wrong $k: ok, noticed"
done
case_ adreno_error_in_trunk "clEnqueueNDRangeKernel" "${A[@]}" CLEMU_FAIL_ENQUEUE=1500 -- gpu_check=0
case_ adreno_strict_compile "mm_adreno does not compile" "${A[@]}" CLEMU_FAIL_BUILD=mm_adreno -- adreno=own
case_ adreno_strict_groups "work-groups of 64 needed, 32 allowed" "${A[@]}" CLEMU_KERNEL_WG=32 -- adreno=own
case_ adreno_strict_no_dot "has not what our kernels need" "${A[@]}" CLEMU_NO_DOT=1 -- adreno=own
# an Adreno that cannot run ours gets ggml's kernels, all of which are compiled at the start (the emulator cannot run them, a phone can)
ggmls() { local n=$1 w=$2; shift 2; env "$@" "$CLI" probe > "$T/$n.out" 2> "$T/$n.err"
  if grep -q "$w" "$T/$n.err" && grep -q "vstore_half_rte" "$T/$n.err" && ! grep -q '"passed": true' "$T/$n.out"; then echo "$n: ok, ggml's kernels"; else echo "$n: FAIL"; bad=$((bad + 1)); fi; }
ggmls adreno_ggml_no_dot "loading OpenCL kernels" "${A[@]}" CLEMU_NO_DOT=1
ggmls adreno_ggml_compile "mm_adreno does not compile" "${A[@]}" CLEMU_FAIL_BUILD=mm_adreno
ggmls adreno_ggml_groups "work-groups of 64 needed" "${A[@]}" CLEMU_KERNEL_WG=32
if CLEMU_NAME="QUALCOMM Adreno(TM) 825" GGML_OPENCL_MALI_FA_SHORT=100 build/host-cl/stage_test cancel "$T/img" "$MODEL" "$T/cancel_cache_a" 8 0.5 3 > "$T/cancel.out" 2>&1 && ! grep -q "(CPU)" "$T/cancel.out"; then echo "adreno_cancel: ok"; else echo "adreno_cancel: FAIL"; bad=$((bad + 1)); fi; grep after "$T/cancel.out"
mkdir -p "$T/again_a"; CLEMU_NAME="QUALCOMM Adreno(TM) 825" GGML_OPENCL_MALI_FA_SHORT=100 LOOPMAP_LARGEST_SCORE=1 run again_a gpu=1 > /dev/null; r=$(grep -o '"backend.*"weights' "$T/again_a/report.json")
case $r in *'"OpenCL"'*'"note": ""'*'"exact_layers": "0 1 '*) echo "adreno_large_scores: ok" ;; *) echo "adreno_large_scores: FAIL $r"; bad=$((bad + 1)) ;; esac
fi
echo "$bad failed"; exit $((bad > 0))
