#!/bin/sh
# Builds everything and makes the release's packages.
#   scripts/package.sh TOOLCHAIN WINE OUT      with llvm-mingw's clangs on PATH
# In OUT: metalcl-VERSION-macos.tar.gz, -wine-x86_64.tar.gz, -wine-arm64.tar.gz and
# SHA256SUMS.txt. METALCL_SIGN_IDENTITY (a Developer ID Application identity) signs them for
# notarization; without it they are signed ad hoc.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
USAGE="usage: package.sh TOOLCHAIN WINE OUT"
TOOLCHAIN=${1:?$USAGE} WINE=${2:?$USAGE}
mkdir -p "${3:?$USAGE}"
OUT=$(cd "$3" && pwd)
VERSION=$(sed -n 's/^project(MetalCL VERSION \([0-9.]*\).*/\1/p' "$ROOT/CMakeLists.txt")
test -n "$VERSION"
BUILD=${BUILD:-$ROOT/build}
"$ROOT/scripts/build.sh" "$TOOLCHAIN" "$BUILD"

sign() { # [-i IDENTIFIER] FILE
    if test -n "${METALCL_SIGN_IDENTITY:-}"; then
        codesign -f --options runtime --timestamp -s "$METALCL_SIGN_IDENTITY" ${METALCL_SIGN_KEYCHAIN:+--keychain "$METALCL_SIGN_KEYCHAIN"} "$@"
    else codesign -f -s - "$@"; fi
}
common() { # directory
    cp "$ROOT/LICENSE" "$1/"
    cp -R "$ROOT/LICENSES" "$1/"
    cp "$ROOT/vendor/README.md" "$1/LICENSES/THIRD-PARTY.md"
    printf 'MetalCL %s, commit %s\n' "$VERSION" "$(git -C "$ROOT" rev-parse HEAD)" > "$1/VERSION"
}
rm -rf "$OUT/stage" && mkdir "$OUT/stage"

n=$OUT/stage/metalcl-$VERSION-macos
mkdir -p "$n/lib" "$n/bin" "$n/include" "$n/Frameworks"
cp "$BUILD/universal/"*.dylib "$n/lib/"
cp -R "$BUILD/universal/OpenCL.framework" "$n/Frameworks/"
cp -R "$ROOT/vendor/opencl-headers/CL" "$ROOT/include/metalcl" "$n/include/"
cp "$ROOT/scripts/metalcl-run" "$n/bin/"
cp "$ROOT/docs/using-native.md" "$n/README.md"
common "$n"
for f in "$n"/lib/*.dylib; do strip -x "$f" 2>/dev/null; sign "$f"; done
sign "$n/Frameworks/OpenCL.framework"

for arch in x86_64 arm64; do
    w=$OUT/stage/metalcl-$VERSION-wine-$arch
    "$ROOT/scripts/build-wine-module.sh" $arch "$WINE" "$BUILD/$arch/lib" "$BUILD/wine-$arch"
    mkdir -p "$w/wine-$arch"
    for d in "$BUILD/wine-$arch"/*-windows "$BUILD/wine-$arch"/*-unix; do cp -R "$d" "$w/wine-$arch/"; done
    cp "$ROOT/scripts/install-wine.sh" "$w/"
    cp "$ROOT/docs/using-wine.md" "$w/README.md"
    common "$w"
    # Their own identifier gives the Wine copies code hashes of their own. Otherwise each is the same code as one
    # architecture of the macOS package's universal library, and Apple's notarization then issues a ticket for each
    # architecture on its own, which Gatekeeper does not accept for the universal file once it is downloaded.
    for f in "$w/wine-$arch"/*-unix/*; do
        strip -x "$f" 2>/dev/null
        b=${f##*/}
        sign -i "com.metalsharp.metalcl.wine-$arch.${b%.*}" "$f"
    done
done

cd "$OUT/stage"
for p in *; do tar -czf "$OUT/$p.tar.gz" "$p"; done
cd "$OUT"
shasum -a 256 metalcl-"$VERSION"-*.tar.gz > SHA256SUMS.txt
cat SHA256SUMS.txt
