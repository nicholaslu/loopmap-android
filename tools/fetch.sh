#!/usr/bin/env bash
# Download the sources listed in deps.lock to build/downloads, where build_android.sh looks for them, and check their SHA-256.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; D="$ROOT/build/downloads"; mkdir -p "$D/vulkan"
get() { # get <name in deps.lock> <file>
  local url sha; IFS='|' read -r _ _ url sha _ < <(grep "^$1|" "$ROOT/deps.lock")
  if [ ! -f "$D/$2" ]; then echo "$1"; curl -fL --retry 3 -sS -o "$D/$2.part" "$url"; else cp "$D/$2" "$D/$2.part"; fi
  echo "$sha  $D/$2.part" | shasum -a 256 -c - > /dev/null || { echo "SHA-256 mismatch: $2"; exit 1; }
  mv "$D/$2.part" "$D/$2"
}
get ggml ggml-1.3.0.tar.gz
get opencl-headers OpenCL-Headers-2026.12.21.tar.gz
get libjpeg-turbo libjpeg-turbo-3.1.0.tar.gz
get gradle gradle-8.9-bin.zip
if [ "${VULKAN:-ON}" = ON ]; then
  for n in shaderc glslang spirv-tools spirv-headers; do get $n vulkan/$n.tar.gz; done
  get vulkan-headers vulkan/vulkan-headers-1.4.370.0.tar.gz
fi
echo "all archives are in build/downloads"
