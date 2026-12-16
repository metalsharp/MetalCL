#!/usr/bin/env python3
"""Builds the kernel library: the OpenCL C built-in functions as one LLVM bitcode file.

  build_kernellib.py --llvm LLVM_PREFIX --out kernellib.bc [--work DIR]

It compiles libclc's generic sources (vendor/libclc) and MetalCL's own
(src/core/kernellib). A file of ours replaces the libclc file of the same name; EXCLUDE
names the libclc files that ours replace under another name. Only compiles what changed.
"""
import argparse, concurrent.futures, hashlib, os, subprocess, sys

import gen_kernellib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CLC = os.path.join(ROOT, "vendor", "libclc")
OURS = os.path.join(ROOT, "src", "core", "kernellib")

FLAGS = ["-x", "cl", "-emit-llvm", "-c", "--target=spir64-unknown-unknown", "-nostdlib", "-cl-no-stdinc",
         "-cl-std=CL3.1", "-Xclang", "-cl-ext=-all,+cl_clang_storage_class_specifiers,+__cl_clang_function_pointers,+cl_khr_fp16,"
         "+cl_khr_global_int32_base_atomics,+cl_khr_global_int32_extended_atomics,+cl_khr_local_int32_base_atomics,"
         "+cl_khr_local_int32_extended_atomics,"
         "+cl_khr_3d_image_writes,+cl_khr_depth_images,+cl_khr_subgroups,+cl_khr_subgroup_extended_types,"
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
            if f.endswith(".cl") and os.path.basename(f) not in names and not ({rel, f"{part}/{rel}", rel.split("/")[0]} & EXCLUDE):
                jobs.append((f, extra))

    # Any header change rebuilds everything; a source only itself.
    common = hashlib.sha256(" ".join(FLAGS).encode())
    for f in sorted(list(walk(CLC)) + list(walk(OURS))):
        if f.endswith((".h", ".inc")):
            common.update(open(f, "rb").read())
    common = common.digest()

    def compile(job):
        f, extra = job
        key = hashlib.sha256(common + " ".join(extra).encode() + f.encode() + open(f, "rb").read()).hexdigest()[:24]
        out = os.path.join(work, key + ".bc")
        if not os.path.exists(out):
            if f.endswith(".ll"):
                cmd = [tool("llvm-as"), f, "-o", out + ".tmp"]
            else:
                if f.startswith((OURS, gen)):
                    extra = ["-Xclang", "-fdeclare-opencl-builtins"]
                cmd = [tool("clang"), *FLAGS, *extra, "-I", os.path.dirname(f), f, "-o", out + ".tmp"]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode:
                return f, None, r.stderr
            os.rename(out + ".tmp", out)
        return f, out, ""

    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        done = list(pool.map(compile, jobs))
    bad = [d for d in done if d[1] is None]
    for f, _, err in bad:
        print(f"== {os.path.relpath(f, ROOT)}\n{err[:1500]}", file=sys.stderr)
    if bad:
        sys.exit(f"{len(bad)} of {len(done)} files failed")
    files = os.path.join(work, "files.rsp")
    open(files, "w").write("\n".join(d[1] for d in done))
    subprocess.run([tool("llvm-link"), "@" + files, "-o", a.out + ".tmp"], check=True)
    os.rename(a.out + ".tmp", a.out)
    print(f"{a.out}: {len(done)} files, {os.path.getsize(a.out) // 1024} KB")


main()
