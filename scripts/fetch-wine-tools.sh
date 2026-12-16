#!/bin/sh
# Downloads what build-wine-module.sh needs: llvm-mingw, and Wine's headers.
#   fetch-wine-tools.sh DIR      then: DIR/llvm-mingw/bin on PATH, and DIR/wine as WINE
set -eu
. "$(dirname "$0")/versions.sh"
DIR=${1:?usage: fetch-wine-tools.sh DIR}
mkdir -p "$DIR" && cd "$DIR"
name=llvm-mingw-$LLVM_MINGW-ucrt-macos-universal
curl -fsSL -o llvm-mingw.tar.xz "https://github.com/mstorsjo/llvm-mingw/releases/download/$LLVM_MINGW/$name.tar.xz"
curl -fsSL -o wine.tar.xz "https://dl.winehq.org/wine/source/${WINE_VERSION%%.*}.0/wine-$WINE_VERSION.tar.xz"
printf '%s  llvm-mingw.tar.xz\n%s  wine.tar.xz\n' "$LLVM_MINGW_SHA256" "$WINE_SHA256" | shasum -a 256 -c -
tar -xJf llvm-mingw.tar.xz && rm -rf llvm-mingw && mv "$name" llvm-mingw
tar -xJf wine.tar.xz "wine-$WINE_VERSION/include" && rm -rf wine && mv "wine-$WINE_VERSION" wine
rm llvm-mingw.tar.xz wine.tar.xz
