#!/bin/sh
# Builds the Wine module (src/wine): metalcl.dll and opencl.dll for Windows programs, and
# metalcl.so, the unix library behind them.
#
#   scripts/build-wine-module.sh x86_64|arm64 WINE CORE OUT
#
# x86_64: for an x86_64 Wine; PE files for x86_64 and i386 programs.
# arm64:  for a native arm64 Wine; ARM64X PE files (native ARM64 and, as ARM64EC, x86_64
#         programs) and i386 ones.
# WINE is a Wine 11 installation or source tree, for its headers. CORE is the directory of
# libMetalCL.dylib and libMetalCLCompiler.dylib for that architecture. Needs llvm-mingw's
# clangs on PATH.
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
USAGE="usage: build-wine-module.sh x86_64|arm64 WINE CORE OUT"
ARCH=${1:?$USAGE} WINE=${2:?$USAGE} CORE=${3:?$USAGE} OUT=${4:?$USAGE}
GEN=$OUT/gen OBJ=$OUT/obj
case $ARCH in
x86_64) PES="x86_64 i386" UNIX=x86_64-unix ;;
arm64) PES="aarch64 i386" UNIX=aarch64-unix ;;
*) echo "$USAGE" >&2; exit 1 ;;
esac
mkdir -p "$GEN" "$OBJ" "$OUT/$UNIX"

python3 "$ROOT/tools/gen/gen_wine.py" --xml "$ROOT/tools/gen/cl.xml" --icd "$ROOT/vendor/opencl-headers/CL/cl_icd.h" \
    --out "$GEN" "$ROOT"/src/core/runtime/*.mm >/dev/null

for pe in $PES; do
    case $pe in
    x86_64) cc=x86_64-w64-mingw32-clang rc=x86_64-w64-mingw32-windres ;;
    i386) cc=i686-w64-mingw32-clang rc=i686-w64-mingw32-windres ;;
    aarch64) cc="arm64ec-w64-mingw32-clang -marm64x" rc=arm64ec-w64-mingw32-windres ;;
    esac
    # ARM64EC code needs the toolchain's runtime helpers, so no -nostdlib there.
    kill_at='' entry=DllMain nostdlib=-nostdlib
    if test $pe = i386; then kill_at=-Wl,--kill-at entry=DllMain@12; fi
    if test $pe = aarch64; then nostdlib=''; fi
    mkdir -p "$OUT/$pe-windows" "$OBJ/$pe"
    $cc -shared -O2 -Wall -Wno-nullability-completeness -I"$ROOT/vendor/opencl-headers" -I"$ROOT/include" -I"$GEN" -I"$ROOT/src/wine/pe" \
        -o "$OUT/$pe-windows/metalcl.dll" "$ROOT/src/wine/pe/metalcl.c" "$ROOT/src/wine/pe/direct3d.c" "$GEN/pe.gen.c" "$GEN/metalcl.def" -lntdll $kill_at
    printf 'int __stdcall DllMain(void *i, unsigned int r, void *p) { return 1; }\n' > "$OBJ/$pe/opencl.c"
    $rc -O res "$ROOT/src/wine/rc/opencl.rc" -o "$OBJ/$pe/opencl.res"
    # shellcheck disable=SC2086
    $cc -shared -O2 $nostdlib -o "$OUT/$pe-windows/opencl.dll" "$OBJ/$pe/opencl.c" \
        "$OBJ/$pe/opencl.res" "$GEN/opencl.def" -Wl,--entry,$entry -lkernel32
    # Wine loads a unix library only for a module with its builtin signature.
    python3 - "$OUT/$pe-windows/metalcl.dll" <<'PY'
import struct, sys
with open(sys.argv[1], "r+b") as f:
    header = f.read(64)
    assert header[:2] == b"MZ" and struct.unpack_from("<I", header, 60)[0] >= 96, "no room for the signature"
    f.seek(64)
    f.write(b"Wine builtin DLL".ljust(32, b"\0"))
PY
done

if test -d "$WINE/include/wine/windows"; then WINEINC="-I$WINE/include/wine/windows -I$WINE/include"
elif test -f "$WINE/include/windef.h"; then WINEINC="-I$WINE/include"
else echo "no Wine headers in $WINE" >&2; exit 1; fi
# shellcheck disable=SC2086
/usr/bin/clang -arch "$ARCH" -mmacosx-version-min=15.0 -O2 -fPIC -Wall -Wno-deprecated-declarations -DWINE_UNIX_LIB -D__WINESRC__ -D_WIN64 \
    -I"$ROOT/vendor/opencl-headers" -I"$ROOT/include" -I"$GEN" -I"$ROOT/src/wine/unix" $WINEINC \
    -shared -o "$OUT/$UNIX/metalcl.so" "$ROOT/src/wine/unix/metalcl.c" "$GEN/unix.gen.c" \
    -install_name @rpath/metalcl.so -L"$CORE" -lMetalCL -Wl,-rpath,@loader_path -Wl,-undefined,dynamic_lookup
cp "$CORE/libMetalCL.dylib" "$CORE/libMetalCLCompiler.dylib" "$OUT/$UNIX/"
echo "Built $OUT"
