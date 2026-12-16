#!/bin/sh
# Makes MetalCL the OpenCL of a Wine prefix or a CrossOver bottle.
#
#   install-wine.sh WINE PREFIX                  WINE: a Wine app, or the directory of bin/wine
#   install-wine.sh --bottle BOTTLE [CROSSOVER]  BOTTLE: its name, or its directory
#   install-wine.sh --remove ...                 takes it out of the prefix or bottle again
#
# MODULE (default: wine-x86_64 or wine-arm64 next to this script, as in a release package)
# names the module to install, made by build-wine-module.sh for the same kind of Wine.
#
# What it changes:
#   the prefix    opencl.dll and metalcl.dll in system32 and syswow64, the DLL override
#                 opencl=native, and metalcl.dll as an OpenCL driver (HKLM\SOFTWARE\Khronos)
#   the Wine      lib/wine gets metalcl.dll, metalcl.so and MetalCL's two libraries. No file of
#                 Wine's is replaced.
#   CrossOver     nothing. The module goes into ~/Library/Application Support/MetalCL (or
#                 METALCL_HOME), which the bottle's cxbottle.conf gets as a DLL directory.
set -eu

die() { echo "$*" >&2; exit 1; }
usage() { sed -n '4,6s/^#   //p' "$0" >&2; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
REMOVE='' BOTTLE='' CX=''
if test "${1:-}" = --remove; then REMOVE=1; shift; fi
if test "${1:-}" = --bottle; then
    BOTTLE=${2:-}
    CX=${3:-/Applications/CrossOver.app}
    test -n "$BOTTLE" || usage
    if test -d "$CX/Contents/SharedSupport/CrossOver"; then CX=$CX/Contents/SharedSupport/CrossOver; fi
    test -x "$CX/bin/cxbottle" || die "not CrossOver: $CX"
    case $BOTTLE in */*) ;; *) BOTTLE="$HOME/Library/Application Support/CrossOver/Bottles/$BOTTLE" ;; esac
    test -f "$BOTTLE/cxbottle.conf" || die "not a CrossOver bottle: $BOTTLE"
    PREFIX=$(cd "$BOTTLE" && pwd) LIB=$CX/lib/wine
    wine() { "$CX/bin/wine" --bottle "$PREFIX" --wait-children "$@"; }
else
    WINE=${1:-} PREFIX=${2:-}
    test -n "$WINE" && test -n "$PREFIX" || usage
    BIN=''
    for d in "$WINE/Contents/Resources/wine" "$WINE" "$WINE/Contents" "$WINE/Contents/Resources/MetalSharp-Wine.app/Contents"; do
        for b in bin MacOS; do test -x "$d/$b/wine" && test -d "$d/lib/wine" && BIN=$d/$b/wine LIB=$d/lib/wine && break 2; done
    done
    test -n "$BIN" || die "not a Wine: $WINE"
    case $WINE in *CrossOver.app*) die "for CrossOver: install-wine.sh --bottle BOTTLE" ;; esac
    wine() { WINEPREFIX=$PREFIX WINEDEBUG=${WINEDEBUG:--all} "$BIN" "$@"; }
    if test -z "$REMOVE" && ! test -d "$PREFIX/drive_c/windows"; then
        echo "Creating the prefix $PREFIX"
        wine wineboot -i >/dev/null 2>&1 || die "wineboot failed"
        PREFIX=$(cd "$PREFIX" && pwd)
    fi
fi
WINDOWS=$PREFIX/drive_c/windows
test -d "$WINDOWS/system32" || die "not a Wine prefix: $PREFIX"

machine() { od -An -tx2 -j$(($(od -An -tu4 -j60 -N4 "$1") + 4)) -N2 "$1" | tr -d ' '; } # of a PE file
WIN32=''
case $(machine "$WINDOWS/system32/ntdll.dll") in
aa64) ARCH=arm64 PE=aarch64-windows UNIX=aarch64-unix ;;
8664) ARCH=x86_64 PE=x86_64-windows UNIX=x86_64-unix ;;
014c)
    WIN32=1 PE=i386-windows
    if test -e "$LIB/x86_64-unix/ntdll.so"; then ARCH=x86_64 UNIX=x86_64-unix; else ARCH=arm64 UNIX=aarch64-unix; fi ;;
*) die "cannot tell what kind of Wine made $PREFIX" ;;
esac
test -e "$LIB/$UNIX/ntdll.so" || die "$PREFIX needs an $ARCH Wine, which $LIB is not"

reg_set() { wine reg add "$@" /f >/dev/null 2>&1 || die "cannot change the registry of $PREFIX"; }
VENDORS='HKLM\SOFTWARE\Khronos\OpenCL\Vendors'
VIEWS="64 32"
if test -n "$WIN32"; then VIEWS=32; fi

if test -n "$REMOVE"; then
    wine reg delete 'HKCU\Software\Wine\DllOverrides' /v opencl /f >/dev/null 2>&1 || :
    for v in $VIEWS; do wine reg delete "$VENDORS" /v metalcl.dll /f /reg:"$v" >/dev/null 2>&1 || :; done
    for d in system32 syswow64; do
        test -d "$WINDOWS/$d" || continue
        rm -f "$WINDOWS/$d/metalcl.dll" "$WINDOWS/$d/opencl.dll"
        own=$PE; if test $d = syswow64; then own=i386-windows; fi
        if test -f "$LIB/$own/opencl.dll"; then cp "$LIB/$own/opencl.dll" "$WINDOWS/$d/"; fi
    done
    echo "$PREFIX uses its Wine's own OpenCL again."
    exit 0
fi

MODULE=${MODULE:-$HERE/wine-$ARCH}
FILES="$PE/metalcl.dll $PE/opencl.dll i386-windows/metalcl.dll i386-windows/opencl.dll
       $UNIX/metalcl.so $UNIX/libMetalCL.dylib $UNIX/libMetalCLCompiler.dylib"
for f in $FILES; do test -f "$MODULE/$f" || die "missing: $MODULE/$f (this Wine needs the $ARCH package)"; done

# Renamed into place, so that a running program keeps the file it has loaded.
replace() {
    if ! out=$( (cp "$1" "$2.new" && mv -f "$2.new" "$2") 2>&1); then
        rm -f "$2.new" 2>/dev/null || :
        echo "$out" >&2
        die "If macOS protects this app, allow the terminal in System Settings > Privacy & Security > App Management."
    fi
}
DEST=$LIB
if test -n "$BOTTLE"; then DEST=${METALCL_HOME:-$HOME/Library/Application Support/MetalCL}/lib/wine; fi
for f in $FILES; do
    case $f in */opencl.dll) continue ;; esac
    if test -z "$BOTTLE" && ! test -d "$DEST/${f%/*}"; then continue; fi # a Wine without 32-bit support
    mkdir -p "$DEST/${f%/*}"
    replace "$MODULE/$f" "$DEST/$f"
done

if test -n "$BOTTLE"; then
    # CrossOver's own default, then ours: without the default, its DLLs would not be found.
    # shellcheck disable=SC2016
    default='${CX_ROOT}/lib/wine/'$PE':${CX_ROOT}/lib/wine/i386-windows:${CX_ROOT}/lib/wine'
    # shellcheck disable=SC2016
    if test -n "$WIN32"; then default='${CX_ROOT}/lib/wine/i386-windows:${CX_ROOT}/lib/wine'; fi
    conf=$PREFIX/cxbottle.conf
    awk -v entry="$DEST" -v default="$default" '
        function add() { if (!done) print "\"DllPath\" = \"" default ":" entry "\""; done = 1 }
        /^\[/ { if (section) add(); section = $0 == "[Wine]"; found = found || section }
        section && /^"DllPath"[ \t]*=/ {
            if (!index($0, ":" entry)) sub(/"[ \t]*$/, ":" entry "\"")
            done = 1
        }
        { print }
        END { if (!found) { print ""; print "[Wine]" } if (section || !found) add() }' "$conf" > "$conf.new"
    mv "$conf.new" "$conf"
fi

# In the prefix too: the loader takes a builtin DLL only for one that it finds there.
replace "$MODULE/$PE/opencl.dll" "$WINDOWS/system32/opencl.dll"
replace "$MODULE/$PE/metalcl.dll" "$WINDOWS/system32/metalcl.dll"
if test -d "$WINDOWS/syswow64" && test -z "$WIN32"; then
    replace "$MODULE/i386-windows/opencl.dll" "$WINDOWS/syswow64/opencl.dll"
    replace "$MODULE/i386-windows/metalcl.dll" "$WINDOWS/syswow64/metalcl.dll"
fi
reg_set 'HKCU\Software\Wine\DllOverrides' /v opencl /d native
for v in $VIEWS; do reg_set "$VENDORS" /v metalcl.dll /t REG_DWORD /d 0 /reg:"$v"; done
echo "Installed MetalCL into $PREFIX ($ARCH Wine)"
