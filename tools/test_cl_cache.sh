#!/usr/bin/env bash
# Test the patched OpenCL program cache of ggml on this Mac (needs build_android.sh deps first).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; S="$ROOT/build/src"; mkdir -p "$ROOT/build/t"
clang++ -std=c++17 -w -DGGML_OPENCL_TARGET_VERSION=120 -DCL_TARGET_OPENCL_VERSION=120 -DCL_SILENCE_DEPRECATION -I"$S/OpenCL-Headers-2026.12.21" \
  -I"$S/ggml-1.3.0/include" -I"$S/ggml-1.3.0/src" -I"$S/ggml-1.3.0/src/ggml-opencl" \
  "$ROOT/native/host/cl_cache_test.cc" "$S/ggml-1.3.0/src/ggml-opencl/cl-program-cache.cpp" -framework OpenCL -o "$ROOT/build/t/cl_cache_test"
"$ROOT/build/t/cl_cache_test" "$ROOT/build/t/clcache"
