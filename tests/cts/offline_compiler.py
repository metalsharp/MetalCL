#!/usr/bin/env python3
"""The CTS's offline compiler: OpenCL C to SPIR-V with stock Clang and SPIRV-LLVM-Translator.

Used by run.py --spirv. METALCL_LLVM_BIN is the directory of clang and llvm-spirv. Nothing
of MetalCL's own compiler is involved, so that the SPIR-V is what other programs would bring.
"""
import os, re, shlex, subprocess, sys

split = sys.argv.index("--") if "--" in sys.argv else len(sys.argv)
opt = dict(a[2:].split("=", 1) for a in sys.argv[1:split] if "=" in a)
build = sys.argv[split + 1:]
info = dict(l.strip().split("=", 1) for l in open(opt["cl-device-info"]) if "=" in l)
exts = [e for e in info.get("CL_DEVICE_EXTENSIONS", "").strip('"').split() if e.startswith("cl_")]

if not any(b.startswith("-cl-std") for b in build):
    build.append("-cl-std=CL1.2")
cl3 = any(b.startswith(("-cl-std=CL3", "-cl-std=CL2")) for b in build)  # MetalCL's features, as frontend.cc has them
features = ["3d_image_writes", "atomic_order_acq_rel", "atomic_order_seq_cst", "atomic_scope_device", "images", "int64",
            "read_write_images", "subgroups", "integer_dot_product_input_4x8bit",
            "integer_dot_product_input_4x8bit_packed", "ext_fp32_global_atomic_add", "ext_fp32_global_atomic_min_max",
            "ext_fp32_local_atomic_add", "ext_fp32_local_atomic_min_max", "work_group_collective_functions",
            "program_scope_global_variables", "generic_address_space", "pipes", "device_enqueue"] if cl3 else []
if cl3 and "cl_khr_fp64" in exts: features.append("fp64")  # Clang wants the two together
names = exts + [f"__opencl_c_{f}" for f in features]
defines = [f"-D{e}=1" for e in names if "dot_product" in e or "ext_" in e or "int64" in e]
# Options that tell the driver how to compile, which SPIR-V has no place for, are Clang's too.
build = [b for b in build if not b.startswith("-cl-kernel-arg-info")]
bits = info.get("CL_DEVICE_ADDRESS_BITS", "64")
tool = lambda t: os.path.join(os.environ["METALCL_LLVM_BIN"], t)
out, tmp = opt["output"], f"{opt['output']}.{os.getpid()}"
steps = [
    [tool("clang"), "-cc1", "-triple", f"spir{bits if bits == '64' else ''}-unknown-unknown", "-x", "cl", "-emit-llvm-bc",
     "-O1", "-disable-llvm-passes", "-finclude-default-header", "-fdeclare-opencl-builtins", "-cl-ext=-all," +
     ",".join("+" + n for n in names), *defines, "-cl-kernel-arg-info", "-Wno-everything",
     "-internal-isystem", os.path.join(os.environ["METALCL_LLVM_BIN"], "../lib/clang/23/include"),
     *build, "-o", tmp + ".bc", opt["source"]],
    [tool("llvm-spirv"), "--spirv-max-version=1.6", "--spirv-ext=+SPV_KHR_bit_instructions,+SPV_KHR_integer_dot_product,+SPV_EXT_shader_atomic_float_add,"
     "+SPV_EXT_shader_atomic_float_min_max,+SPV_KHR_no_integer_wrap_decoration,+SPV_KHR_expect_assume,+SPV_KHR_subgroup_rotate",
     tmp + ".bc", "-o", tmp],
]
for s in steps:
    if subprocess.run(s).returncode:
        print("failed:", shlex.join(s), file=sys.stderr)
        sys.exit(1)
os.unlink(tmp + ".bc")
os.replace(tmp, out)
