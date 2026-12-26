#!/usr/bin/env bash
# Build LoopMap's camera pose inference for Android.
#
#   ./build_android.sh           # everything: deps, native, check, aar
#   ./build_android.sh deps      # verify and unpack the sources, libjpeg-turbo, ggml's CPU code three times
#   ./build_android.sh native    # libloopmap_android.so and loopmap_cli, then the checks
#   ./build_android.sh check     # only the checks
#   ./build_android.sh notices   # rewrite THIRD_PARTY_NOTICES.txt
#   ./build_android.sh aar       # the AAR (Gradle, offline)
#
# Downloads nothing: run tools/fetch.sh first. It puts the archives of deps.lock into build/downloads.
# Outputs: out/arm64-v8a/{libloopmap_android.so,loopmap_cli,checks.txt}, out/loopmap-android.aar
# Requirements: NDK 27.3.13750724, CMake 3.31.6, build-tools 35.0.0, platform 35, JDK 17, Python 3.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
LIB=libloopmap_android.so
SDK="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
NDK="${ANDROID_NDK_HOME:-$SDK/ndk/27.3.13750724}"
CMAKE="$SDK/cmake/3.31.6/bin/cmake"; NINJA="$SDK/cmake/3.31.6/bin/ninja"
B="$ROOT/build"; OUT="$ROOT/out/arm64-v8a"
GPU="${GPU:-ON}"         # OFF leaves the OpenCL part out
VULKAN="${VULKAN:-ON}"   # OFF leaves the Vulkan part and its shader compiler out
export PATH="$SDK/cmake/3.31.6/bin:$PATH"   # ggml builds a program for this Mac with ninja
grep -q "Pkg.Revision = 27.3.13750724" "$NDK/source.properties" || { echo "need NDK 27.3.13750724"; exit 1; }
TC="$NDK/toolchains/llvm/prebuilt/$(ls "$NDK/toolchains/llvm/prebuilt" | head -1)/bin"
FLAGS="-O3 -DNDEBUG -g0 -fPIC -ffunction-sections -fdata-sections -fvisibility=hidden -ffile-prefix-map=$ROOT=/loopmap -ffile-prefix-map=$NDK=/ndk"
ARGS=(-G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake"
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 -DANDROID_STL=c++_static -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS_RELEASE="$FLAGS" -DCMAKE_CXX_FLAGS_RELEASE="$FLAGS -fvisibility-inlines-hidden"
  -DBUILD_SHARED_LIBS=OFF -DFETCHCONTENT_FULLY_DISCONNECTED=ON)
log() { printf '\n=== %s\n' "$*"; }
quiet() { "$@" > "$B/last.log" 2>&1 || { grep -E "error|Error" "$B/last.log" | head -30; tail -15 "$B/last.log"; exit 1; }; }

unpack() { # unpack <name in deps.lock> <folder> [<archive>]: verifies the archive, unpacks once
  local sha f="$B/downloads/${3:-$2}.tar.gz"; sha=$(grep "^$1|" "$ROOT/deps.lock" | cut -d'|' -f4)
  [ -f "$f" ] || { echo "missing $f; run tools/fetch.sh"; exit 1; }
  echo "$sha  $f" | shasum -a 256 -c - > /dev/null || { echo "SHA-256 mismatch: $f"; exit 1; }
  [ -d "$B/src/$2" ] || { mkdir -p "$B/src/$2.part"; tar xzf "$f" -C "$B/src/$2.part" --strip-components=1; mv "$B/src/$2.part" "$B/src/$2"; }
}

deps() {
  log "sources"
  unpack ggml ggml-1.3.0; unpack opencl-headers OpenCL-Headers-2026.12.21; unpack libjpeg-turbo libjpeg-turbo-3.1.0
  if [ "$VULKAN" = ON ]; then  # laid out as ggml's GGML_VULKAN_SHADERC_SOURCE_DIR wants it
    unpack shaderc shaderc vulkan/shaderc; local t
    for t in glslang spirv-tools spirv-headers; do unpack $t shaderc/third_party/$t vulkan/$t; done
    unpack vulkan-headers Vulkan-Headers-1.4.370.0 vulkan/vulkan-headers-1.4.370.0
  fi
  # Our patches of ggml. OpenCL: all programs through the cache, with checksums and timing (cache); Mali GPUs, errors as
  # exceptions (mali). Vulkan: errors as exceptions, time limits, shaders and pipelines kept on disk. When one changes, ggml is unpacked again.
  local g="$B/src/ggml-1.3.0" p h; h=$(cat "$ROOT"/patches/ggml-1.3.0-{opencl-cache,opencl-mali,vulkan}.patch | shasum -a 256 | cut -c1-64)
  if [ "$(cat "$g/.patch_sha256" 2>/dev/null)" != "$h" ]; then
    rm -rf "$g"; unpack ggml ggml-1.3.0
    for p in opencl-cache opencl-mali vulkan; do (cd "$g" && patch -s -p1 < "$ROOT/patches/ggml-1.3.0-$p.patch"); done
    echo "$h" > "$g/.patch_sha256"
  fi
  log "libjpeg-turbo"
  quiet "$ROOT/tools/build_jpeg.sh" Android
  mkdir -p "$B/variants"
  local v arch
  for v in v80:armv8-a v82:armv8.2-a+fp16+dotprod v86:armv8.2-a+fp16+dotprod+i8mm; do
    arch=${v#*:}; v=${v%%:*}
    log "ggml CPU code $v ($arch)"
    quiet "$CMAKE" -S "$B/src/ggml-1.3.0" -B "$B/ggml-$v" "${ARGS[@]}" -DGGML_CPU_ARM_ARCH="$arch" -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF \
      -DGGML_LLAMAFILE=OFF -DGGML_CPU_KLEIDIAI=OFF -DGGML_CCACHE=OFF -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF
    quiet "$CMAKE" --build "$B/ggml-$v" --target ggml-cpu
    # Give every symbol this archive defines the prefix, also templates: no copy can stand in for another.
    "$TC/llvm-nm" --defined-only --extern-only -j "$B/ggml-$v/src/libggml-cpu.a" 2>/dev/null | grep -vE '^$|:$' | sort -u | awk -v p="$v" '{print $1, p "_" $1}' > "$B/variants/$v.syms"
    "$TC/llvm-objcopy" --redefine-syms="$B/variants/$v.syms" "$B/ggml-$v/src/libggml-cpu.a" "$B/variants/libggml-cpu-$v.a"
    # Code that runs when the library is loaded would crash older processors in the newer variants.
    [ "$v" = v80 ] || ! "$TC/llvm-readelf" -SW "$B/variants/libggml-cpu-$v.a" | grep -q "init_array" || { echo "FAIL: $v has static constructors"; exit 1; }
  done
}

native() {
  log "native"
  mkdir -p "$OUT"
  quiet "$CMAKE" -S "$ROOT/native" -B "$B/android" "${ARGS[@]}" -DLOOPMAP_GPU="$GPU" -DLOOPMAP_VULKAN="$VULKAN" -DCPU_VARIANTS="$B/variants" -DOUT_DIR="$OUT"
  quiet "$CMAKE" --build "$B/android" --target loopmap_android loopmap_cli stage_test
  check
}

check() {
  log "checks"
  local f a bad
  { echo "# exported"; "$TC/llvm-nm" -D --defined-only "$OUT/$LIB"; echo "# needed"; "$TC/llvm-readelf" -d "$OUT/$LIB" | grep NEEDED
    echo "# LOAD segments"; "$TC/llvm-readelf" -lW "$OUT/$LIB" | grep LOAD; echo "# sizes"; (cd "$OUT" && stat -f '%z %N' "$LIB" loopmap_cli); } > "$OUT/checks.txt"
  bad=$("$TC/llvm-nm" -D --defined-only "$OUT/$LIB" | awk '{print $3}' | grep -vE '^(loopmap_[a-z_]+|Java_loopmap_engine_LoopMapNative_[a-zA-Z]+|JNI_OnLoad)$' || true)
  [ -z "$bad" ] || { echo "FAIL: unexpected exports: $bad"; exit 1; }
  bad=$("$TC/llvm-readelf" -d "$OUT/$LIB" | sed -n 's/.*NEEDED.*\[\(.*\)\]/\1/p' | grep -vE '^lib(c|m|dl|log)\.so$' || true)
  [ -z "$bad" ] || { echo "FAIL: needs $bad"; exit 1; }
  for f in "$OUT/$LIB" "$OUT/loopmap_cli"; do
    for a in $("$TC/llvm-readelf" -lW "$f" | awk '$1=="LOAD"{print $NF}'); do [ $((a)) -ge 16384 ] || { echo "FAIL: $f is not 16 KB aligned"; exit 1; }; done
  done
  ! grep -aq "$HOME" "$OUT/$LIB" || { echo "FAIL: a local path is in the library"; exit 1; }
  cat "$OUT/checks.txt"
  echo "checks passed: exports, needed libraries, 16 KB alignment, no local paths"
}

notices() {
  local f="$ROOT/THIRD_PARTY_NOTICES.txt" s="$B/src"
  n() { printf '\n%s\n%s\n%s\n\n' "$(printf '=%.0s' {1..80})" "$1" "$(printf '=%.0s' {1..80})"; shift; cat "$@"; }
  { echo "loopmap-android: licences of the code in $LIB"
    echo "The network and its weights are LoopMap, FAIR Noncommercial Research License: noncommercial research use only."
    echo "This software is based in part on the work of the Independent JPEG Group."
    n "LoopMap" "$ROOT/LICENSE"
    n "ggml 1.3.0" "$s/ggml-1.3.0/LICENSE"
    n "OpenCL-Headers 2026.12.21" "$s/OpenCL-Headers-2026.12.21/LICENSE"
    if [ "$VULKAN" = ON ]; then
      n "Shaderc 2026.4" "$s/shaderc/LICENSE"
      n "glslang" "$s/shaderc/third_party/glslang/LICENSE.txt"
      n "SPIRV-Tools" "$s/shaderc/third_party/spirv-tools/LICENSE"
      n "SPIRV-Headers" "$s/shaderc/third_party/spirv-headers/LICENSE"
      n "Vulkan-Headers 1.4.370.0" "$s/Vulkan-Headers-1.4.370.0/LICENSE.md" "$s/Vulkan-Headers-1.4.370.0/LICENSES/Apache-2.0.txt"
    fi
    n "libjpeg-turbo 3.1.0" "$s/libjpeg-turbo-3.1.0/LICENSE.md" "$s/libjpeg-turbo-3.1.0/README.ijg"
    n "LLVM: libc++, libc++abi, libunwind, compiler-rt (NDK r27d)" "$TC/../NOTICE"; } > "$f.part"
  mv "$f.part" "$f"
}

aar() {
  log "AAR (Gradle, offline)"
  local m="$ROOT/android/loopmap/src/main" g="$B/gradle-8.9/bin/gradle" jh
  echo "$(grep '^gradle|' "$ROOT/deps.lock" | cut -d'|' -f4)  $B/downloads/gradle-8.9-bin.zip" | shasum -a 256 -c - > /dev/null || { echo "SHA-256 mismatch: gradle"; exit 1; }
  [ -x "$g" ] || unzip -q "$B/downloads/gradle-8.9-bin.zip" -d "$B"
  jh="${JAVA_HOME_17:-$(/usr/libexec/java_home -v 17)}"
  mkdir -p "$m/jniLibs/arm64-v8a" "$m/assets/loopmap-android"
  cp "$OUT/$LIB" "$m/jniLibs/arm64-v8a/"; cp "$ROOT/THIRD_PARTY_NOTICES.txt" "$m/assets/loopmap-android/"
  echo "sdk.dir=$SDK" > "$ROOT/android/local.properties"
  # Offline; its own Gradle home, and the user's Gradle cache is only read.
  JAVA_HOME="$jh" GRADLE_USER_HOME="$B/gradle-home" GRADLE_RO_DEP_CACHE="${GRADLE_RO_DEP_CACHE:-$HOME/.gradle/caches}" ANDROID_USER_HOME="$B/android-home" "$g" --offline --no-daemon -q -p "$ROOT/android" :loopmap:assembleRelease
  cp "$ROOT/android/loopmap/build/outputs/aar/loopmap-release.aar" "$ROOT/out/loopmap-android.aar"
  [ "$(unzip -p "$ROOT/out/loopmap-android.aar" "jni/arm64-v8a/$LIB" | shasum -a 256)" = "$(shasum -a 256 < "$OUT/$LIB")" ] || { echo "FAIL: the library in the AAR differs"; exit 1; }
  unzip -l "$ROOT/out/loopmap-android.aar"
}
[ $# -gt 0 ] || set -- deps native notices aar
for s in "$@"; do case $s in deps|native|check|notices|aar) "$s" ;; *) echo "unknown step $s"; exit 1 ;; esac; done
