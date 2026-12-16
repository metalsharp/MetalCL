#!/bin/sh
# Makes a prefix that uses a module built here, without changing the Wine installation.
#   tests/wine/setup.sh WINE_BIN MODULE PREFIX
# Run programs with WINEDLLPATH=MODULE WINEPREFIX=PREFIX.
set -eu
WINE=$1 MODULE=$2 PREFIX=$3
export WINEPREFIX="$PREFIX" WINEDEBUG=${WINEDEBUG:--all} WINEDLLPATH="$MODULE"
test -d "$PREFIX/drive_c" || WINEDLLOVERRIDES="mscoree,mshtml=" "$WINE" wineboot -i
main=$(ls -d "$MODULE"/x86_64-windows "$MODULE"/aarch64-windows 2>/dev/null | head -1)
cp "$main/opencl.dll" "$main/metalcl.dll" "$PREFIX/drive_c/windows/system32/"
cp "$MODULE/i386-windows/opencl.dll" "$MODULE/i386-windows/metalcl.dll" "$PREFIX/drive_c/windows/syswow64/"
"$WINE" reg add 'HKCU\Software\Wine\DllOverrides' /v opencl /d native /f
for view in 64 32; do "$WINE" reg add 'HKLM\SOFTWARE\Khronos\OpenCL\Vendors' /v metalcl.dll /t REG_DWORD /d 0 /f /reg:$view; done
