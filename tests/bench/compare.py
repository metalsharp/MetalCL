#!/usr/bin/env python3
"""Runs bench with Apple's OpenCL and with MetalCL, in turns, and compares the best results.

  compare.py BENCH LIBMETALCL [--runs 3] [--json out.json] [--filter NAME]
  compare.py --markdown out.json     # the table in docs/performance.md
"""
import argparse, json, subprocess, sys

WHAT = {
    "build.first": "Build a program of 22 kernels for the first time", "build.again": "Build it again, in the same process", "build.small": "Build a program of one small kernel",
    "dispatch.roundtrip": "Enqueue an empty kernel and wait for it", "dispatch.batched": "Each of many small kernels enqueued together",
    "transfer.write": "Write a large buffer", "transfer.read": "Read it", "transfer.copy": "Copy it on the GPU", "transfer.fill": "Fill it", "transfer.read64": "Read 64 bytes",
    "transfer.map": "Map and unmap it", "alu.float": "Multiply-add, `float`", "alu.float.fast": "The same with `-cl-fast-relaxed-math`", "alu.float4": "Multiply-add, `float4`",
    "alu.int": "Multiply-add, `int`", "alu.long": "Multiply-add, `long`", "memory.read": "Read global memory", "memory.triad": "`a = b + s * c`", "memory.random": "Random reads",
    "memory.local": "Local memory", "math.precise": "`sin cos exp sqrt log pow`", "math.fast": "The same with `-cl-fast-relaxed-math`", "math.native": "The same functions as `native_`",
    "math.divide": "Division", "app.nbody": "N-body", "app.nbody.fast": "N-body, fast maths", "app.matmul": "Matrix multiplication", "app.reduce": "Sum of a buffer",
    "app.stencil": "Stencil", "app.mandelbrot": "Mandelbrot set", "app.sha256": "SHA-256", "app.histogram": "Histogram with atomics", "app.blur": "Image blur"}
if len(sys.argv) == 3 and sys.argv[1] == "--markdown":
    print("| Test | Apple | MetalCL | Unit | MetalCL's speed |\n| --- | ---: | ---: | --- | ---: |")
    for r in json.load(open(sys.argv[2])):
        f = lambda v: f"{v:,.0f}" if v >= 100 else f"{v:.3g}"
        print(f"| {WHAT.get(r['name'], r['name'])} | {f(r['apple'])} | {f(r['metalcl'])} | {r['unit'].replace('us', 'µs')} | {r['speed']:.2f}x |" if r["speed"] < 100
              else f"| {WHAT.get(r['name'], r['name'])} | {f(r['apple'])} | {f(r['metalcl'])} | {r['unit'].replace('us', 'µs')} | {r['speed']:.0f}x |")
    sys.exit()
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("bench"), p.add_argument("library"), p.add_argument("--runs", type=int, default=3), p.add_argument("--json")
p.add_argument("--filter")
a = p.parse_args()
APPLE = "/System/Library/Frameworks/OpenCL.framework/OpenCL"
best, units = {}, {}
for _ in range(a.runs):
    for lib in (APPLE, a.library):
        out = subprocess.run([a.bench, lib] + ([a.filter] if a.filter else []), capture_output=True, text=True, check=True).stdout
        for line in out.splitlines():
            name, value, unit = line.split()
            units[name], value = unit, float(value)
            old = best.setdefault(name, {}).get(lib)
            pick = min if unit in ("ms", "us") else max
            best[name][lib] = value if old is None else pick(old, value)
rows = []
for name, v in best.items():
    x, y, u = v[APPLE], v[a.library], units[name]
    rows.append({"name": name, "unit": u, "apple": x, "metalcl": y, "speed": x / y if u in ("ms", "us") else y / x})
    print(f"{name:22} {x:10.4g} {y:10.4g} {u:10} {rows[-1]['speed']:6.2f}x")
if a.json:
    json.dump(rows, open(a.json, "w"), indent=1)
