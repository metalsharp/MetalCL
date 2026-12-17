#!/usr/bin/env python3
"""Builds the kernel library: the OpenCL C built-in functions as LLVM bitcode, in indexed pieces.

  build_kernellib.py --llvm LLVM_PREFIX --out kernellib.bc [--work DIR]

It compiles libclc's generic sources (vendor/libclc) and MetalCL's own
(src/core/kernellib). A file of ours replaces the libclc file of the same name; EXCLUDE
names the libclc files that ours replace under another name. Only compiles what changed.
"""
import argparse
import re, concurrent.futures, hashlib, os, struct, subprocess, sys

import gen_kernellib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CLC = os.path.join(ROOT, "vendor", "libclc")
OURS = os.path.join(ROOT, "src", "core", "kernellib")

FLAGS = ["-x", "cl", "-emit-llvm", "-c", "--target=spir64-unknown-unknown", "-nostdlib", "-cl-no-stdinc",
         "-cl-std=CL3.1", "-Xclang", "-cl-ext=-all,+cl_clang_storage_class_specifiers,+__cl_clang_function_pointers,+__cl_clang_function_scope_local_variables,+cl_khr_fp16,"
         "+cl_khr_global_int32_base_atomics,+cl_khr_global_int32_extended_atomics,+cl_khr_local_int32_base_atomics,"
         "+cl_khr_local_int32_extended_atomics,+cl_khr_int64_base_atomics,+cl_khr_int64_extended_atomics,+cl_khr_fp64,+__opencl_c_fp64,"
         "+cl_khr_3d_image_writes,+cl_khr_depth_images,+cl_khr_mipmap_image,+cl_khr_mipmap_image_writes,+cl_khr_subgroups,+cl_khr_subgroup_extended_types,"
         "+cl_khr_subgroup_non_uniform_vote,+cl_khr_subgroup_ballot,+cl_khr_subgroup_non_uniform_arithmetic,"
         "+cl_khr_subgroup_shuffle,+cl_khr_subgroup_shuffle_relative,+cl_khr_subgroup_clustered_reduce,"
         "+cl_khr_subgroup_rotate,+cl_khr_integer_dot_product,+cl_khr_extended_bit_ops,"
         "+__opencl_c_int64,+__opencl_c_images,+__opencl_c_3d_image_writes,+__opencl_c_read_write_images,"
         "+__opencl_c_atomic_order_acq_rel,+__opencl_c_atomic_order_seq_cst,+__opencl_c_atomic_scope_device,"
         "+__opencl_c_subgroups",
         "-include", "opencl-c-base.h", "-O2", "-fno-slp-vectorize", "-fno-vectorize", "-fno-unroll-loops",
         "-ffp-contract=off", "-fdiscard-value-names", "-Wno-unknown-assumption", "-Wno-everything",
         "-D__CLC_PRIVATE_ADDRSPACE_VAL=0", "-D__CLC_GENERIC_ADDRSPACE_VAL=4", "-DFP_FAST_FMAF=1", "-DFP_FAST_FMA_HALF=1",
         "-I", os.path.join(CLC, "clc", "include"), "-I", os.path.join(CLC, "opencl", "include"), "-I", OURS]

# Our files that need more of OpenCL C than the rest.
FILE_FLAGS = {"pipe.cl": ["-Xclang", "-cl-ext=+__opencl_c_generic_address_space,+__opencl_c_pipes"],
              "enqueue.cl": ["-Xclang", "-cl-ext=+__opencl_c_generic_address_space,+__opencl_c_device_enqueue,+__opencl_c_program_scope_global_variables"]}

# A job's mark: keep only the functions on doubles.
DOUBLE_ONLY = "--double-only"


def on_doubles(name):
    """Whether a mangled name has a double among its parameters: 'd' is double alone there."""
    m = re.match(r"_Z(\d+)", name)
    return bool(m) and "d" in name[m.end() + int(m.group(1)):]


# Symbols in a piece of the library, roughly. A build loads only the pieces that it needs.
PIECE = 48

# libclc files (by directory or path under lib/generic) whose functions MetalCL defines itself.
EXCLUDE = {line.split("#")[0].strip() for line in open(os.path.join(OURS, "exclude.txt"))} - {""}


def walk(base):
    for d, _, files in os.walk(base):
        for f in files:
            yield os.path.join(d, f)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--llvm", required=True), p.add_argument("--out", required=True), p.add_argument("--work")
    a = p.parse_args()
    work = a.work or a.out + ".d"
    os.makedirs(work, exist_ok=True)
    tool = lambda t: os.path.join(a.llvm, "bin", t)

    gen = os.path.join(work, "gen")
    os.makedirs(gen, exist_ok=True)
    for name, make in gen_kernellib.FILES.items():
        open(os.path.join(gen, name), "w").write(make())
    ours = sorted(f for f in [*walk(OURS), *(os.path.join(gen, n) for n in gen_kernellib.FILES)] if f.endswith((".cl", ".ll")))
    names = {os.path.basename(f) for f in ours}
    jobs = [(f, []) for f in ours]
    for part, extra in (("clc", []), ("opencl", ["-Xclang", "-fdeclare-opencl-builtins"])):
        base = os.path.join(CLC, part, "lib", "generic")
        for f in sorted(walk(base)):
            rel = os.path.relpath(f, base)
            if not f.endswith(".cl"):
                continue
            if os.path.basename(f) not in names and not ({rel, f"{part}/{rel}", rel.split("/")[0]} & EXCLUDE):
                jobs.append((f, extra))
            elif rel.startswith("math/"):
                # Ours replaces it for float and half, from Metal's functions; libclc's still does double.
                jobs.append((f, [*extra, DOUBLE_ONLY]))

    # Any header change rebuilds everything; a source only itself.
    common = hashlib.sha256(" ".join(FLAGS).encode())
    for f in sorted(list(walk(CLC)) + list(walk(OURS))):
        if f.endswith((".h", ".inc")):
            common.update(open(f, "rb").read())
    common = common.digest()

    def compile(job):
        f, extra = job
        double_only = DOUBLE_ONLY in extra
        extra = [e for e in extra if e != DOUBLE_ONLY]
        key = hashlib.sha256(common + " ".join(extra).encode() + f.encode() + open(f, "rb").read()).hexdigest()[:24]
        out = os.path.join(work, key + ".bc")
        if not os.path.exists(out):
            if f.endswith(".ll"):
                cmd = [tool("llvm-as"), f, "-o", out + ".tmp"]
            else:
                if f.startswith((OURS, gen)):
                    extra = ["-Xclang", "-fdeclare-opencl-builtins", *FILE_FLAGS.get(os.path.basename(f), [])]
                cmd = [tool("clang"), *FLAGS, *extra, "-I", os.path.dirname(f), f, "-o", out + ".tmp"]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode:
                return f, None, r.stderr
            if double_only:
                names = subprocess.run([tool("llvm-nm"), "--defined-only", "--extern-only", "--format=just-symbols", out + ".tmp"],
                                       capture_output=True, text=True, check=True).stdout.split()
                drop = [n for n in names if n.startswith("_Z") and not on_doubles(n)]
                if drop:
                    # The toolchain has no llvm-extract: what is kept stays public, the rest becomes
                    # internal and goes as dead code. Kept functions may not call what is dropped.
                    keep = out + ".keep"
                    with open(keep, "w") as k:
                        k.write("\n".join(n for n in names if n not in drop) + "\n")
                    r = subprocess.run([tool("opt"), "-passes=internalize,globaldce,strip-dead-prototypes",
                                        f"-internalize-public-api-file={keep}", out + ".tmp", "-o", out + ".x"],
                                       capture_output=True, text=True)
                    os.unlink(keep)
                    if r.returncode:
                        return f, None, r.stderr
                    os.replace(out + ".x", out + ".tmp")
                    left = set(subprocess.run([tool("llvm-nm"), "--defined-only", "--format=just-symbols", out + ".tmp"],
                                              capture_output=True, text=True, check=True).stdout.split()) & set(drop)
                    if left:
                        return f, None, "double-only module still needs: " + " ".join(sorted(left))
            os.rename(out + ".tmp", out)
        return f, out, ""

    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        done = list(pool.map(compile, jobs))
    bad = [d for d in done if d[1] is None]
    for f, _, err in bad:
        print(f"== {os.path.relpath(f, ROOT)}\n{err[:1500]}", file=sys.stderr)
    if bad:
        sys.exit(f"{len(bad)} of {len(done)} files failed")
    pack(a.out, pieces([d[1] for d in done], tool))


def pieces(files, tool):
    """The modules, with large ones split, and the symbols that each defines."""
    def split(f):
        def defined(g):
            out = subprocess.run([tool("llvm-nm"), "--defined-only", "--extern-only", "--format=just-symbols", g],
                                 capture_output=True, text=True, check=True).stdout
            return [l for l in out.splitlines() if l]
        names = defined(f)
        if len(names) <= 2 * PIECE:
            return [(f, names)]
        n = len(names) // PIECE
        if not os.path.exists(f"{f}.{n}.done"):
            subprocess.run([tool("llvm-split"), f"-j{n}", "--preserve-locals", "-o", f + ".part", f], check=True)
            for i in range(n): # each still declares all that the others define
                g = f"{f}.part{i}"
                subprocess.run([tool("opt"), "-passes=strip-dead-prototypes", g, "-o", g + ".tmp"], check=True)
                os.rename(g + ".tmp", g)
            open(f"{f}.{n}.done", "w").close()
        return [(g, defined(g)) for g in (f"{f}.part{i}" for i in range(n))]
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        return [p for group in pool.map(split, files) for p in group if p[1]]


def pack(path, parts):
    """The format that findInLibrary (compiler.cc) reads: counts, module ranges, sorted symbols, names, modules."""
    symbols = {}
    for i, (_, names) in enumerate(parts):
        for n in names:
            symbols.setdefault(n.encode(), i)
    order = sorted(symbols)
    blobs = [open(f, "rb").read() for f, _ in parts]
    names, at = b"", 8 + 8 * len(blobs) + 8 * len(order)
    table = b""
    for n in order:
        table += struct.pack("<II", at + len(names), symbols[n])
        names += n + b"\0"
    names += b"\0" * (-(at + len(names)) % 8)
    at += len(names)
    ranges = b""
    for b in blobs:
        ranges += struct.pack("<II", at, len(b))
        at += len(b)
    with open(path + ".tmp", "wb") as f:
        f.write(struct.pack("<II", len(blobs), len(order)) + ranges + table + names + b"".join(blobs))
    os.rename(path + ".tmp", path)


main()
