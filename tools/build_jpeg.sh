#!/usr/bin/env bash
# Build static libjpeg-turbo for this Mac (Darwin) or the phone (Android): tools/build_jpeg.sh <Darwin|Android>
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; SYS=$1
SDK="${ANDROID_HOME:-$HOME/Library/Android/sdk}"; NDK="${ANDROID_NDK_HOME:-$SDK/ndk/27.3.13750724}"
A=(); [ "$SYS" = Android ] && A=(-DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=26)
cmake -S "$ROOT/build/src/libjpeg-turbo-3.1.0" -B "$ROOT/build/jpeg-build-$SYS" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$ROOT/build/jpeg-$SYS" -DCMAKE_INSTALL_LIBDIR=lib -DENABLE_SHARED=OFF -DWITH_TURBOJPEG=OFF \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_C_VISIBILITY_PRESET=hidden "-DCMAKE_C_FLAGS=-ffunction-sections -fdata-sections -ffile-prefix-map=$ROOT=." ${A[@]+"${A[@]}"}
cmake --build "$ROOT/build/jpeg-build-$SYS" --target install
