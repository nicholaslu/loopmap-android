# source tools/clemu/env.sh: what the emulator needs (any recent clang with the OpenCL headers)
_r="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)"
export CLEMU_CLANG="${CLEMU_CLANG:-/opt/homebrew/opt/llvm/bin/clang}" CLEMU_COMPILE="$_r/tools/clemu/compile.py" CLEMU_CACHE="$_r/build/clemu"
mkdir -p "$CLEMU_CACHE"
