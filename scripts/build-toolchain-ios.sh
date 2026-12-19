#!/bin/sh
# Builds what the iOS core links: static LLVM and Clang with SPIRV-LLVM-Translator for arm64 iOS devices. Only the
# libraries MetalCL links are built, so it takes a fraction of build-toolchain.sh's time, and about 1 GB.
#   scripts/build-toolchain-ios.sh WORKDIR
# WORKDIR is build-toolchain.sh's, already built for this Mac: its sources and its table generators are used.
# Result: WORKDIR/build/llvm-ios-arm64, for build-ios.sh.
set -eu
W=$(cd "${1:?usage: build-toolchain-ios.sh WORKDIR}" && pwd)
case $(uname -m) in arm64) host=arm64 ;; *) host=x86_64 ;; esac
native=$W/build/llvm-$host/bin
test -x "$native/clang-tblgen" || { echo "Run build-toolchain.sh $W first: $native/clang-tblgen is missing" >&2; exit 1; }
min=${IPHONEOS_DEPLOYMENT_TARGET:-17.0}
build=$W/build/llvm-ios-arm64
ios="-DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=$min"
# shellcheck disable=SC2086
cmake -G Ninja -S "$W/src/llvm/llvm" -B "$build" -DCMAKE_BUILD_TYPE=Release $ios \
    -DLLVM_HOST_TRIPLE=arm64-apple-ios$min -DLLVM_DEFAULT_TARGET_TRIPLE=arm64-apple-ios$min \
    -DLLVM_ENABLE_PROJECTS=clang -DLLVM_TARGETS_TO_BUILD="" -DLLVM_ENABLE_PIC=ON \
    -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_LIBXML2=OFF -DLLVM_ENABLE_LIBEDIT=OFF -DLLVM_ENABLE_LIBPFM=OFF \
    -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_INCLUDE_DOCS=OFF \
    -DLLVM_ENABLE_BINDINGS=OFF -DLLVM_BUILD_TOOLS=OFF -DLLVM_BUILD_UTILS=OFF -DCLANG_BUILD_TOOLS=OFF \
    -DCLANG_INCLUDE_TESTS=OFF -DCLANG_INCLUDE_DOCS=OFF -DCLANG_ENABLE_STATIC_ANALYZER=OFF \
    -DCLANG_ENABLE_OBJC_REWRITER=OFF -DCLANG_PLUGIN_SUPPORT=OFF -DCMAKE_CXX_VISIBILITY_PRESET=hidden \
    -DCMAKE_VISIBILITY_INLINES_HIDDEN=ON \
    -DLLVM_NATIVE_TOOL_DIR="$native" -DLLVM_TABLEGEN="$native/llvm-tblgen" -DCLANG_TABLEGEN="$native/clang-tblgen"
# The libraries CMakeLists.txt names, and Clang's own headers (opencl-c-base.h is built into MetalCL).
ninja -C "$build" clangCodeGen clangFrontend clangBasic clang-resource-headers LLVMPasses LLVMLinker LLVMBitReader \
    LLVMBitWriter LLVMIRReader LLVMCore LLVMSupport LLVMipo LLVMInstCombine LLVMScalarOpts LLVMTransformUtils \
    LLVMAnalysis LLVMDemangle >/dev/null
# shellcheck disable=SC2086
cmake -G Ninja -S "$W/src/spvtr" -B "$W/build/spvtr-ios-arm64" -DCMAKE_BUILD_TYPE=Release $ios \
    -DLLVM_DIR="$build/lib/cmake/llvm" -DLLVM_EXTERNAL_SPIRV_HEADERS_SOURCE_DIR="$W/src/spvh" \
    -DLLVM_SPIRV_INCLUDE_TESTS=OFF -DLLVM_SPIRV_BUILD_EXTERNAL=ON -DCMAKE_MACOSX_BUNDLE=OFF \
    -DCMAKE_CXX_VISIBILITY_PRESET=hidden -DCMAKE_VISIBILITY_INLINES_HIDDEN=ON
ninja -C "$W/build/spvtr-ios-arm64" LLVMSPIRVLib >/dev/null
# Where an installed toolchain has them.
cp "$W/build/spvtr-ios-arm64/lib/SPIRV/libLLVMSPIRVLib.a" "$build/lib/"
mkdir -p "$build/include/LLVMSPIRVLib"
for h in LLVMSPIRVLib.h LLVMSPIRVOpts.h LLVMSPIRVExtensions.inc; do cp "$W/src/spvtr/include/$h" "$build/include/LLVMSPIRVLib/"; done
echo "Built $build"
