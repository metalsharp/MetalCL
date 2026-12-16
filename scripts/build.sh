#!/bin/sh
# Builds libMetalCL.dylib and libMetalCLCompiler.dylib for arm64 and x86_64, and joins them.
#   scripts/build.sh TOOLCHAIN [OUT]
# TOOLCHAIN holds llvm-arm64 and llvm-x86_64, from build-toolchain.sh or fetch-toolchain.sh.
# Results in OUT (default build): arm64/lib, x86_64/lib and universal/.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LLVM=$(cd "${1:?usage: build.sh TOOLCHAIN [OUT]}" && pwd)
OUT=${2:-$ROOT/build}
case $(uname -m) in arm64) host=arm64 ;; *) host=x86_64 ;; esac
for arch in arm64 x86_64; do
    cmake -G Ninja -S "$ROOT" -B "$OUT/$arch" -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=$arch \
        -DMETALCL_LLVM="$LLVM/llvm-$arch" -DMETALCL_LLVM_TOOLS="$LLVM/llvm-$host"
    cmake --build "$OUT/$arch"
done
mkdir -p "$OUT/universal"
for lib in libMetalCL.dylib libMetalCLCompiler.dylib; do
    lipo -create "$OUT/arm64/lib/$lib" "$OUT/x86_64/lib/$lib" -output "$OUT/universal/$lib"
done
rm -rf "$OUT/universal/OpenCL.framework"
cp -R "$OUT/arm64/lib/OpenCL.framework" "$OUT/universal/"
bin=OpenCL.framework/Versions/A/OpenCL
lipo -create "$OUT/arm64/lib/$bin" "$OUT/x86_64/lib/$bin" -output "$OUT/universal/$bin"
echo "Built $OUT/universal"
