#!/bin/sh
# Import libraries for opencl.dll, to link Windows tests with:  implib.sh MODULE_GEN x86_64|i686|aarch64|arm64ec OUT.a
set -eu
gen=$1 t=$2 out=$3 root=$(cd "$(dirname "$0")/../.." && pwd)
{
    printf 'LIBRARY OpenCL.dll\nEXPORTS\n'
    if test "$t" = i686; then # stdcall names: link to clFlush@4, import clFlush
        i686-w64-mingw32-clang -c -O1 -w -I"$root/vendor/opencl-headers" -I"$gen" -I"$root/src/wine/pe" "$gen/pe.gen.c" -o "$out.o"
        i686-w64-mingw32-clang -c -O1 -w -I"$root/vendor/opencl-headers" -I"$gen" -I"$root/src/wine/pe" "$root/src/wine/pe/metalcl.c" -o "$out.2.o"
        llvm-nm "$out.o" "$out.2.o" | sed -n 's/^.* T _\(cl[A-Za-z0-9]*@[0-9]*\)$/\1/p' | sort -u
        rm "$out.o" "$out.2.o"
    else
        sed 1,2d "$gen/metalcl.def"
    fi
} > "$out.def"
"$t-w64-mingw32-dlltool" -k -d "$out.def" -l "$out"
