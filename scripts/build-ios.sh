#!/bin/sh
# Builds the iOS core: MetalCL.framework and MetalCLCompiler.framework for arm64 iOS devices.
#   scripts/build-ios.sh LLVM_IOS LLVM_HOST [OUT]
# LLVM_IOS holds LLVM, Clang and SPIRV-LLVM-Translator 23 built for iOS (docs/ios.md says how), LLVM_HOST the
# same for this Mac (llvm-arm64 or llvm-x86_64 of the toolchain), which builds the kernel library.
# Results in OUT (default build/ios): lib/MetalCL.framework and lib/MetalCLCompiler.framework.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
IOS=$(cd "${1:?usage: build-ios.sh LLVM_IOS LLVM_HOST [OUT]}" && pwd)
HOST=$(cd "${2:?usage: build-ios.sh LLVM_IOS LLVM_HOST [OUT]}" && pwd)
OUT=${3:-$ROOT/build/ios}
cmake -G Ninja -S "$ROOT" -B "$OUT" -DCMAKE_BUILD_TYPE=Release -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos \
    -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET="${IPHONEOS_DEPLOYMENT_TARGET:-17.0}" \
    -DMETALCL_LLVM="$IOS" -DMETALCL_LLVM_TOOLS="$HOST"
cmake --build "$OUT"
echo "Built $OUT/lib/MetalCL.framework and $OUT/lib/MetalCLCompiler.framework"
