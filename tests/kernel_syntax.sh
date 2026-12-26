#!/usr/bin/env bash
# Every variant of the Mali kernels as OpenCL C 1.2 (what the Pixel's driver reports) with only fp16 allowed. The emulator compiles them
# as 3.0 with all extensions and so misses a lacking pragma. Needs clang with the OpenCL headers (CLEMU_CLANG).
set -uo pipefail
cd "$(dirname "$0")/.."; source tools/clemu/env.sh; K=build/src/ggml-1.3.0/src/ggml-opencl/kernels; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; n=0; bad=0
printf '#define cl_arm_integer_dot_product_accumulate_int8 1\nint __attribute__((overloadable)) arm_dot_acc(char4, char4, int);\n' > "$T/arm.h"
t() { n=$((n + 1)); "$CLEMU_CLANG" -x cl -cl-std=CL1.2 -target spir64 -Xclang -cl-ext=-all,+cl_khr_fp16 -Xclang -finclude-default-header -fsyntax-only -Wno-ignored-pragmas "$@" > "$T/out" 2>&1 || { bad=$((bad + 1)); echo "BAD $*"; }; [ ! -s "$T/out" ] || head -4 "$T/out"; }
t $K/mul_mm_mali.cl; t -DINT8 $K/mul_mm_mali.cl; t -include "$T/arm.h" -DINT8 $K/mul_mm_mali.cl; t $K/mali_fuse.cl
for h in -DKV_FLOAT -DKV_HALF; do
  for dk in 64 128; do t -DDK=$dk -DDV=$dk $h $K/flash_attn_mali.cl; done
  for m in 0 1 2; do for q in 32 64; do t $h -DGQ=$q -DMODE=$m $K/flash_attn_block.cl; t -include "$T/arm.h" $h -DGQ=$q -DMODE=$m $K/flash_attn_block.cl; done; done
done
# Adreno (OpenCL C 3.0, images, Qualcomm's attributes)
cat > "$T/qcom.h" <<'H'
#define cl_khr_integer_dot_product 1
int __attribute__((overloadable)) dot_acc_sat_4x8packed_ss_int(uint, uint, int);
H
a() { t -cl-std=CL3.0 -Xclang -cl-ext=+cl_khr_fp16,+__opencl_c_images -include "$T/qcom.h" -Wno-unknown-attributes "$@"; }
a -DINT8 -DPACK_ONLY $K/mul_mm_mali.cl; a -DTOKENS $K/mali_fuse.cl
a $K/mul_mm_adreno.cl
for h in -DKV_FLOAT -DKV_HALF; do a $h -DPACK_ONLY $K/flash_attn_block.cl; a $h -DMODE=0 -DGQ=16 $K/flash_attn_adreno.cl; a $h -DMODE=2 -DGQ=32 $K/flash_attn_adreno.cl; done
echo "$n compiled, $bad bad"; exit $((bad > 0))
