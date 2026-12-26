#!/usr/bin/env python3
"""Compares the double precision of two builds of MetalCL: how fast it is, and that the results are the same.

  doubles.py BENCH BEFORE AFTER [--runs 5] [--filter NAME] [--json out.json]
  doubles.py --markdown out.json     # the same as a table for a pull request

BENCH is tests/bench/doubles.c, built. BEFORE and AFTER are two libMetalCL.dylib, each beside its own
libMetalCLCompiler.dylib, which holds the difference. To compare a branch with main:

  git worktree add ../before main
  cmake -G Ninja -S ../before -B ../before/build -DMETALCL_LLVM=$PWD/toolchain/llvm-arm64 && cmake --build ../before/build
  cmake -G Ninja -B build/arm64 -DMETALCL_LLVM=$PWD/toolchain/llvm-arm64 && cmake --build build/arm64
  clang -O2 -I vendor/opencl-headers tests/bench/doubles.c -o doubles
  tests/bench/doubles.py ./doubles ../before/build/lib/libMetalCL.dylib build/arm64/lib/libMetalCL.dylib

The two run in turns, the first one changing, so that a Mac that gets warm slows both. "speedup" is of the best
runs; "low" and "high" are the smallest and largest of the single rounds. control.float has no doubles: what it
differs from 1 is noise. Leaves with an error if a checksum differs, between the builds or
between two runs, or if AFTER cannot make a kernel.
"""
import argparse, json, os, subprocess, sys

WHAT = {"op.add": "`a + b`", "op.mul": "`a * b`", "op.fma": "`fma(a, b, c)`", "op.div": "`a / b`", "op.sqrt": "`sqrt(a)`",
        "op.float": "To `float` and back", "op.compare": "`a < b`", "math.exp": "`exp`", "math.log": "`log`", "math.sin": "`sin`", "math.pow": "`pow`",
        "app.nbody": "N-body", "app.constraints": "Constraints of water molecules (SHAKE)", "app.integrate": "Integration of velocities and positions",
        "app.mandelbrot": "Mandelbrot set", "control.float": "Control: `float` only", "build.program": "Build the program of these kernels"}


def number(v):
    return f"{v:,.0f}" if v >= 100 else f"{v:.3g}"


def markdown(path):
    d = json.load(open(path))
    print(f"{d['device']}, best of {d['runs']} runs\n\n| Test | Before | After | Unit | Speedup | Single rounds |\n| --- | ---: | ---: | --- | ---: | --- |")
    for r in d["tests"]:
        print(f"| {WHAT.get(r['name'], r['name'])} | {number(r['before'])} | {number(r['after'])} | {r['unit']} | {r['speedup']:.2f}x | {r['low']:.2f} to {r['high']:.2f} |")


def run(bench, library, name):
    """{test: (value, unit, checksum)} and the line that names the device"""
    # A setting left in the shell would change what is measured.
    env = {k: v for k, v in os.environ.items() if k not in ("METALCL_CALLS", "METALCL_DUMP")}
    p = subprocess.run([bench, library] + ([name] if name else []), stdout=subprocess.PIPE, text=True, env=env)
    if p.returncode:
        sys.exit(f"{library}: the benchmark failed")
    lines = p.stdout.splitlines()
    return {n: (float(v), u, c) for n, v, u, c in (l.split() for l in lines[1:])}, lines[0].lstrip("# ")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--markdown":
        return markdown(sys.argv[2])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bench"), p.add_argument("before"), p.add_argument("after")
    p.add_argument("--runs", type=int, default=5), p.add_argument("--filter"), p.add_argument("--json")
    a = p.parse_args()
    if a.runs < 1:
        p.error("--runs has to be 1 or more")
    bench, libraries = os.path.abspath(a.bench), [os.path.abspath(a.before), os.path.abspath(a.after)]
    if os.path.realpath(libraries[0]) == os.path.realpath(libraries[1]):
        p.error("BEFORE and AFTER are the same file")
    rounds = []
    for i in range(a.runs):
        got = [None, None]
        for which in (0, 1) if i % 2 == 0 else (1, 0):
            got[which], device = run(bench, libraries[which], a.filter)
        rounds.append(got)
        print(f"round {i + 1} of {a.runs} done", file=sys.stderr)
    if not rounds[0][0]:
        sys.exit("no test has such a name")
    rows, unlike, failed = [], [], []
    print(f"{device}\n{'':18}{'before':>10} {'after':>10} {'unit':10}{'speedup':>8} {'low':>7} {'high':>7}  results")
    for name, (_, unit, checksum) in rounds[0][0].items():
        if any(r[k][name][2] == "failed" for r in rounds for k in (0, 1)):
            which = [w for k, w in enumerate(("before", "after")) if any(r[k][name][2] == "failed" for r in rounds)]
            print(f"{name:18}no kernel: {' and '.join(which)}")
            if "after" in which:
                failed.append(name)
            continue
        less = unit == "ms" # is better
        pairs = [(r[0][name][0], r[1][name][0]) for r in rounds]
        ratio = lambda x, y: x / y if less else y / x
        before, after = ((min if less else max)(v) for v in zip(*pairs))
        single = [ratio(*v) for v in pairs]
        same = all(r[k][name][2] == checksum for r in rounds for k in (0, 1))
        if not same:
            unlike.append(name)
        rows.append({"name": name, "unit": unit, "before": before, "after": after, "speedup": ratio(before, after), "low": min(single), "high": max(single), "same": same})
        r = rows[-1]
        print(f"{name:18}{before:10.4g} {after:10.4g} {unit:10}{r['speedup']:7.2f}x {r['low']:6.2f}x {r['high']:6.2f}x  {'-' if checksum == '-' else 'same' if same else 'DIFFERENT'}")
    if a.json:
        json.dump({"device": device, "runs": a.runs, "tests": rows}, open(a.json, "w"), indent=1)
    if unlike or failed:
        sys.exit("; ".join(f"{what}: {', '.join(names)}" for what, names in (("different results", unlike), ("no kernel after", failed)) if names))


main()
