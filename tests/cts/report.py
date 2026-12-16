#!/usr/bin/env python3
"""Writes docs/conformance.md from results of run.py.

  report.py --commit HASH --system TEXT --cts HASH "Title=results/a/summary.json" ... > docs/conformance.md

Every test that did not pass needs a reason below. Without one, nothing is written.
"""
import argparse, json, re, sys

# suite, test, whether it may fail, reason, and optionally the runs it applies to (a pattern for
# their titles; without one, all). The first match counts.
WHY = [
    (r"printf", r"int", True, "Windows only. The test expects `%06.5i` to pad with spaces, as C says, and compares with what the C library prints. Wine's pads with zeros. MetalCL's output is right.", r".*Wine.*"),
    (r"conversions|math_brute_force", r"conversions|tgamma", True, "arm64 Wine, 32-bit only. The test computes its reference results on the CPU, and in MetalSharp's arm64 Wine 32-bit x86 code runs under FEX, which by default calculates with less precision than real x87, for speed. Here the reference results are wrong: `tgamma` of about 781 gives NaN instead of infinity. MetalCL's results are the same as in the other runs, where they pass. With `FEX_X87REDUCEDPRECISION=0` these two tests pass, but then FEX's x87 remainder gives `fmod` references that cannot be right, such as a remainder larger than the divisor.", r"arm64 Wine, 32-bit"),
    (r"images/(clCopyImage|clReadWriteImage|kernel_read_write)#4", r".*", False, "Mipmapped images (`cl_khr_mipmap_image`)"),
    (r"images/.*", r".*_CL_(UNORM_SHORT_5[56]5|UNORM_SHORT_555|UNORM_INT_?(2_)?101010.*|UN\w+_INT1[024]X\d_EXT|UNORM_INT24)", False, "Optional pixel formats: 565, 555, 101010, 10X6, 12X4, 14X2 and INT24"),
    (r"images/kernel_read_write.*", r"(cl_image_requirements|clGetImageReq|image2d_from|memInfo_image_from|imageInfo_image_from|image_from|cl_ext_image).*", False, "`cl_ext_image_requirements_info`, `cl_ext_image_from_buffer`, `cl_ext_image_raw10_raw12`"),
    (r".*", r".*immutable.*|negative_imagearraycopy(3d)?", False, "Immutable memory objects (`cl_ext_immutable_memory_objects`)"),
    (r"device_execution", r".*", False, "Enqueuing from kernels"),
    (r"api", r"(set_default_device_command_queue|negative_invalid_arg_queue|negative_set_command_queue_property)", False, "Enqueuing from kernels"),
    (r"generic_address_space", r".*", False, "Generic address space"),
    (r"pipes", r".*", False, "Pipes"),
    (r"api", r"pipe_properties_queries", False, "Pipes"),
    (r"workgroups", r".*", False, "Work-group collective functions"),
    (r"SVM", r".*", False, "Shared virtual memory: 32-bit programs"),
    (r"api", r"clone_kernel_with_(exec_info|svm_ptrs)", False, "Shared virtual memory: 32-bit programs"),
    (r"basic", r"progvar_.*", False, "Program-scope variables"),
    (r"printf", r"double.*", False, "Double precision (`cl_khr_fp64`)"),
    (r"spirv_new", r".*(fp64|double).*", False, "Double precision (`cl_khr_fp64`)"),
    (r"spirv_new", r"op_(expect|assume)", False, "`cl_khr_expect_assume`"),
    (r"spirv_new", r"(function_control_optnone|linkage_linkonce_odr)", False, "SPIR-V extensions `SPV_EXT_optnone` and `SPV_KHR_linkonce_odr`"),
    (r"subgroups", r".*(_ext|ifp_core)", False, "`cl_khr_subgroups`, which adds independent forward progress to the sub-groups of OpenCL 3.1. Apple's GPUs do not promise it."),
    (r"computeinfo", r"pci_bus_info", False, "There is no PCI bus"),
    (r".*", r".*(mult_devices|create_sub_devices|msaa|missing_compiler|missing_linker)", False, "Needs several devices, multi-sampled images shared with OpenGL, or a missing compiler"),
    (r"api", r"negative_enqueue_map_image", False, "Needs several devices, multi-sampled images shared with OpenGL, or a missing compiler"),
    (r"extensions/.*", r".*", False, "Extensions that are not supported"),
    (r".*", r".*(svm|SVM).*", False, "Shared virtual memory: 32-bit programs"),
    (r"api|basic|compiler", r".*", False, "Tests that need OpenCL C source, which the test suite skips when it gives programs as SPIR-V. They run, and pass, in the macOS run.", r".*SPIR-V.*"),
]
WHY = [(re.compile(w[0]), re.compile(w[1]), w[2], w[3], re.compile(w[4] if len(w) > 4 else ".*")) for w in WHY]


def reason(title, suite, test, result):
    for s, t, may_fail, text, runs in WHY:
        if runs.fullmatch(title) and s.fullmatch(suite) and t.fullmatch(test) and may_fail == (result != "skip"):
            return text


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--commit", required=True), p.add_argument("--system", required=True), p.add_argument("--cts", required=True)
    p.add_argument("--check", action="store_true", help="only say what has no reason")
    p.add_argument("runs", nargs="+")
    a = p.parse_args()
    runs = [(r.split("=", 1)[0], json.load(open(r.split("=", 1)[1]))["suites"]) for r in a.runs]
    unexplained, why, totals, table = [], {}, [], {}
    for i, (title, suites) in enumerate(runs):
        t = {"pass": 0, "fail": 0, "skip": 0}
        for suite, r in suites.items():
            row = table.setdefault(re.sub(r"#\d+$", "", suite), {}).setdefault(i, {"pass": 0, "fail": 0, "skip": 0})
            if not r["results"] and r["exit"] != 0:
                unexplained.append(f"{title}: {suite}: no results, exit {r['exit']}")
            for test, v in r["results"].items():
                k = v if v in t else "fail"
                t[k] += 1
                row[k] += 1
                if v == "pass":
                    continue
                w = reason(title, suite, test, v)
                if not w:
                    unexplained.append(f"{title}: {suite} {test}: {v}")
                else:
                    why.setdefault((k, w), {}).setdefault(i, 0)
                    why[k, w][i] += 1
        totals.append(t)
    if unexplained or a.check:
        print("\n".join(unexplained) or "everything has a reason", file=sys.stderr)
        sys.exit(bool(unexplained))

    line = lambda cells: "| " + " | ".join(str(c) for c in cells) + " |"
    head = lambda first: [line([first] + [t for t, _ in runs]), line(["---"] + ["---:"] * len(runs))]
    out = ["# Conformance test results", "",
           "Results of the [OpenCL Conformance Tests](https://github.com/KhronosGroup/OpenCL-CTS) of the Khronos Group, all suites in full,",
           f"at their commit `{a.cts}`, with MetalCL commit `{a.commit}` on {a.system}.", "",
           "Khronos has not reviewed these results, and MetalCL is not a certified conformant implementation.", "",
           "Generated by [tests/cts/report.py](../tests/cts/report.py). Do not edit.", "", *head("")]
    for k, name in (("pass", "Passed"), ("fail", "Failed"), ("skip", "Skipped: optional feature that is not supported")):
        out.append(line([name] + [f"{t[k]:,}" for t in totals]))
    for k, title in (("fail", "Failures"), ("skip", "Why tests were skipped")):
        rows = {w: n for (kk, w), n in why.items() if kk == k}
        if rows:
            out += ["", f"## {title}", "", *head("Reason")]
            out += [line([w] + [f"{n.get(i, 0):,}" for i in range(len(runs))]) for w, n in sorted(rows.items(), key=lambda x: -sum(x[1].values()))]
    out += ["", "## By suite", "", "Passed, and failed if any. A suite without numbers tests only what is not supported.", "", *head("Suite")]
    for s in sorted(table, key=str.lower):
        cell = lambda c: "" if not c or not (c["pass"] or c["fail"]) else f"{c['pass']:,}" + (f", {c['fail']} failed" if c["fail"] else "")
        out.append(line([f"`{s}`"] + [cell(table[s].get(i)) for i in range(len(runs))]))
    print("\n".join(out))


main()
