#!/usr/bin/env bash
# Write patches/ggml-1.3.0-opencl-mali.patch from the OpenCL sources as they are now in build/src/ggml-1.3.0.
set -euo pipefail
W="$(cd "$(dirname "$0")/.." && pwd)"; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; mkdir "$T/a"; S=$W/build/src/ggml-1.3.0
tar xzf "$W/build/downloads/ggml-1.3.0.tar.gz" -C "$T/a" --strip-components=1; (cd "$T/a" && patch -s -p1 < "$W/patches/ggml-1.3.0-opencl-cache.patch"); cp -cR "$T/a" "$T/b"
rm -rf "$T/b/src/ggml-opencl"; cp -R "$S/src/ggml-opencl" "$T/b/src/"; cp "$S/include/ggml-opencl.h" "$T/b/include/"
(cd "$T" && { diff -ruN a b || true; } | sed 's/^diff --color /diff /' > "$W/patches/ggml-1.3.0-opencl-mali.patch")
for p in opencl-mali vulkan; do (cd "$T/a" && patch -s -p1 < "$W/patches/ggml-1.3.0-$p.patch"); done
diff -rq "$T/a" "$S" | grep -v patch_sha256 && { echo "the patches do not give the same sources"; exit 1; }; wc -l "$W/patches/ggml-1.3.0-opencl-mali.patch"
