#!/usr/bin/env python3
"""Runs bench with Apple's OpenCL and with MetalCL, in turns, and compares the best results.

  compare.py BENCH LIBMETALCL [--runs 3] [--json out.json] [--filter NAME]
"""
import argparse, json, subprocess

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
