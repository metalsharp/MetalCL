#!/bin/sh
# Builds what MetalCL links: static LLVM and Clang with SPIRV-LLVM-Translator, for arm64 and
# x86_64. Takes about an hour on a 12-core Mac, and 25 GB.
#   scripts/build-toolchain.sh WORKDIR
# Results: WORKDIR/install/llvm-arm64 and WORKDIR/install/llvm-x86_64, for build.sh, and
# WORKDIR/dist/*.tar.xz, the files of the toolchain release that CI uses.
set -eu
W=${1:?usage: build-toolchain.sh WORKDIR}
mkdir -p "$W/src" "$W/dist"
W=$(cd "$W" && pwd)
. "$(dirname "$0")/versions.sh"

fetch() { # directory, repository, commit or tag
    test -d "$W/src/$1/.git" && return
    git init -q "$W/src/$1"
    git -C "$W/src/$1" fetch -q --depth 1 "https://github.com/$2" "$3"
    git -C "$W/src/$1" checkout -q FETCH_HEAD
}
fetch llvm llvm/llvm-project "refs/tags/$LLVM_TAG"
fetch spvtr KhronosGroup/SPIRV-LLVM-Translator "$TRANSLATOR_COMMIT"
fetch spvh KhronosGroup/SPIRV-Headers "$SPIRV_HEADERS_COMMIT"

# arm64 first: its table generators build the x86_64 one.
for arch in arm64 x86_64; do
    build=$W/build/llvm-$arch prefix=$W/install/llvm-$arch tools=
    if test $arch = x86_64; then
        native=$W/build/llvm-arm64/bin
        tools="-DLLVM_NATIVE_TOOL_DIR=$native -DLLVM_TABLEGEN=$native/llvm-tblgen -DCLANG_TABLEGEN=$native/clang-tblgen"
    fi
    # shellcheck disable=SC2086
    cmake -G Ninja -S "$W/src/llvm/llvm" -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
        -DCMAKE_OSX_ARCHITECTURES=$arch -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 \
        -DLLVM_HOST_TRIPLE=$arch-apple-darwin -DLLVM_DEFAULT_TARGET_TRIPLE=$arch-apple-darwin \
        -DLLVM_ENABLE_PROJECTS=clang -DLLVM_TARGETS_TO_BUILD="" -DLLVM_ENABLE_PIC=ON \
        -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_LIBXML2=OFF -DLLVM_ENABLE_LIBEDIT=OFF -DLLVM_ENABLE_LIBPFM=OFF \
        -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_INCLUDE_DOCS=OFF \
        -DLLVM_ENABLE_BINDINGS=OFF -DCLANG_INCLUDE_TESTS=OFF -DCLANG_INCLUDE_DOCS=OFF -DCLANG_ENABLE_STATIC_ANALYZER=OFF \
        -DCLANG_ENABLE_OBJC_REWRITER=OFF -DCLANG_PLUGIN_SUPPORT=OFF -DCMAKE_CXX_VISIBILITY_PRESET=hidden \
        -DCMAKE_VISIBILITY_INLINES_HIDDEN=ON -DLLVM_PARALLEL_LINK_JOBS=2 $tools
    ninja -C "$build" install >/dev/null
    cmake -G Ninja -S "$W/src/spvtr" -B "$W/build/spvtr-$arch" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
        -DCMAKE_OSX_ARCHITECTURES=$arch -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 -DLLVM_DIR="$prefix/lib/cmake/llvm" \
        -DLLVM_EXTERNAL_SPIRV_HEADERS_SOURCE_DIR="$W/src/spvh" -DLLVM_SPIRV_INCLUDE_TESTS=OFF -DLLVM_SPIRV_BUILD_EXTERNAL=ON \
        -DCMAKE_CXX_VISIBILITY_PRESET=hidden -DCMAKE_VISIBILITY_INLINES_HIDDEN=ON
    ninja -C "$W/build/spvtr-$arch" install >/dev/null
done

# The libraries and headers, and the few tools that build the kernel library.
for arch in arm64 x86_64; do
    cd "$W/install"
    set -- llvm-$arch/include llvm-$arch/lib llvm-$arch/bin/clang llvm-$arch/bin/clang-23
    for t in llvm-as llvm-nm llvm-split opt; do set -- "$@" llvm-$arch/bin/$t; done
    tar -cJf "$W/dist/llvm-$arch.tar.xz" "$@"
done
(cd "$W/dist" && shasum -a 256 llvm-*.tar.xz > SHA256SUMS.txt)
echo "Built $W/install and $W/dist"
