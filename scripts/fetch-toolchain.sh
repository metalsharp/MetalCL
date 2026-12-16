#!/bin/sh
# Downloads the LLVM that MetalCL links, built by build-toolchain.sh:  fetch-toolchain.sh DIR
set -eu
. "$(dirname "$0")/versions.sh"
DIR=${1:?usage: fetch-toolchain.sh DIR}
mkdir -p "$DIR" && cd "$DIR"
url=https://github.com/metalsharp/MetalCL/releases/download/$TOOLCHAIN
for f in SHA256SUMS.txt llvm-arm64.tar.xz llvm-x86_64.tar.xz; do curl -fsSLO "$url/$f"; done
shasum -a 256 -c SHA256SUMS.txt
for f in llvm-*.tar.xz; do tar -xJf "$f" && rm "$f"; done
# LLVM's CMake files check that every tool they know is there. Only those we use are.
for d in llvm-arm64 llvm-x86_64; do
    grep -ho '/bin/[A-Za-z0-9_+.-]*' $d/lib/cmake/llvm/LLVMExports-release.cmake $d/lib/cmake/clang/ClangTargets-release.cmake | sort -u |
        while read -r tool; do test -e "$d$tool" || touch "$d$tool"; done
done
