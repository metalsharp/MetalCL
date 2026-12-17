#!/usr/bin/env python3
"""Runs suites of the Khronos OpenCL CTS against a driver and records every subtest's result.

  run.py --cts BUILD/test_conformance --driver libmetalcl.dylib --out results/ [suite ...]
  run.py --cts ... --lib-dir DIR          # a directory holding a libOpenCL.1.dylib, without the ICD loader
  run.py --cts WINDOWS_BUILD/test_conformance --wine WINE_BIN --out results/   # with WINEPREFIX, WINEDLLPATH set
  run.py --cts ... --spirv LLVM/bin       # kernels reach the driver as SPIR-V
  run.py --compare old.json new.json      # what changed between two runs

A suite is a line of opencl_conformance_tests_full.csv, named by its binary (basic, api,
images/kernel_read_write, ...). Without names, all suites that apply to macOS run. Every
suite has a time limit, and one that crashes or hangs is recorded as such, with the
subtests it did not reach.
"""
import argparse, concurrent.futures, csv, json, os, re, signal, subprocess, sys, time

# Nothing to test on macOS, or not a feature MetalCL claims.
SKIP = {"d3d10", "d3d11", "vulkan", "gl", "gles", "spir"}


WINE = []  # the command that runs a Windows build of the tests


def no_vulkan(cts):
    try:
        return "VULKAN_IS_SUPPORTED:BOOL=OFF" in open(os.path.join(cts, "..", "CMakeCache.txt")).read()
    except OSError:
        return False


def suites(cts, source):
    rows, seen = [], {}
    with open(source) as f:
        for row in csv.reader(l for l in f if l.strip() and not l.startswith("#")):
            if row[0].startswith("CL_DEVICE_TYPE"):
                continue  # CPU devices only
            cmd = row[1].split()
            binary = os.path.join(cts, cmd[0]) + (".exe" if WINE else "")
            name = os.path.dirname(cmd[0])
            if name.split("/")[0] in SKIP or not os.path.exists(binary):
                continue
            if name == "extensions/cl_khr_external_semaphore" and no_vulkan(cts):
                continue  # built without Vulkan, all of it fails
            n = seen[name] = seen.get(name, 0) + 1
            rows.append((name if n == 1 else f"{name}#{n}", binary, cmd[1:]))
    return rows


def subtests(binary, env):
    try:
        out = subprocess.run([*WINE, binary, "--help"], env=env, capture_output=True, text=True, timeout=60).stdout
    except subprocess.TimeoutExpired:
        return []
    m = re.search(r"Test names:\n((?:\s+\S+\n)+)", out)
    return m.group(1).split() if m else []


def run(job, env, out, limit):
    name, binary, args = job
    stem = name.replace("/", "_")
    js, log = os.path.join(out, stem + ".json"), os.path.join(out, stem + ".log")
    if os.path.exists(js):
        os.remove(js)
    e = dict(env, CL_CONFORMANCE_RESULTS_FILENAME=("Z:" + js.replace("/", "\\")) if WINE else js)
    t = time.time()
    with open(log, "w") as f:
        p = subprocess.Popen([*WINE, binary, *args], env=e, stdout=f, stderr=subprocess.STDOUT,
                             cwd=os.path.dirname(binary), start_new_session=True)
        # The results are written last. A process that is still there a minute later hangs at
        # its end, which is recorded too.
        while True:
            try:
                code = p.wait(5)
                break
            except subprocess.TimeoutExpired:
                done = os.path.exists(js) and time.time() - os.path.getmtime(js) > 60
                if not done and time.time() - t < limit:
                    continue
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
                code = "hang at exit" if done else "timeout"
                break
    res = {}
    if os.path.exists(js):
        try:
            # On Windows the command line in it has backslashes that are not escaped.
            res = json.loads(re.sub(r'^\s*"(cmd|args)":.*\n', "", open(js).read(), flags=re.M)).get("results", {})
        except ValueError:
            pass
    if not res:  # no summary was written: take it from the log
        text = open(log, errors="replace").read()
        for m in re.finditer(r"^(\S+) (passed|FAILED|skipped)\s*$", text, re.M):
            res[m.group(1)] = {"passed": "pass", "FAILED": "fail", "skipped": "skip"}[m.group(2)]
    if code == "timeout" or (isinstance(code, int) and code < 0):
        for s in subtests(binary, env):
            res.setdefault(s, "not reached")
    return name, {"exit": code, "seconds": round(time.time() - t, 1), "results": res}


def count(r):
    c = {}
    for v in r["results"].values():
        c[v] = c.get(v, 0) + 1
    return c


def compare(a, b):
    a, b = (json.load(open(x))["suites"] for x in (a, b))
    worse = 0
    for s in sorted(set(a) | set(b)):
        ra, rb = a.get(s, {}).get("results", {}), b.get(s, {}).get("results", {})
        for t in sorted(set(ra) | set(rb)):
            if ra.get(t) != rb.get(t) and s in a and s in b:
                worse += ra.get(t) == "pass"
                print(f"{s:34} {t:44} {ra.get(t)} -> {rb.get(t)}")
    return 1 if worse else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cts"), p.add_argument("--driver"), p.add_argument("--lib-dir"), p.add_argument("--out", default="cts-results")
    p.add_argument("--list", help="CSV of suites (default: the full list beside the CTS sources)")
    p.add_argument("--jobs", type=int, default=1), p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--env", action="append", default=[], help="NAME=VALUE for the tests")
    p.add_argument("--extra", default="", help="arguments added to every test, such as '--compilation-mode spir-v'")
    p.add_argument("--spirv", metavar="LLVM_BIN", help="give the driver SPIR-V made by this directory's clang and llvm-spirv")
    p.add_argument("--wine", help="a Wine to run a Windows build of the tests")
    p.add_argument("--compare", nargs=2)
    p.add_argument("suites", nargs="*")
    a = p.parse_args()
    if a.compare:
        sys.exit(compare(*a.compare))
    cts = os.path.abspath(a.cts)
    if a.wine:
        WINE.append(a.wine)
    source = a.list
    if not source:
        cache = open(os.path.join(cts, "..", "CMakeCache.txt")).read()
        home = re.search(r"CMAKE_HOME_DIRECTORY:INTERNAL=(.*)", cache).group(1)
        source = os.path.join(home, "test_conformance", "opencl_conformance_tests_full.csv")
    env = dict(os.environ)
    if a.driver:
        env["OCL_ICD_FILENAMES"] = os.path.abspath(a.driver)
    if a.lib_dir:
        env["DYLD_LIBRARY_PATH"] = os.path.abspath(a.lib_dir)
    env.update(x.split("=", 1) for x in a.env)
    if a.spirv:
        env["METALCL_LLVM_BIN"] = os.path.abspath(a.spirv)
        cache = os.path.join(os.path.abspath(a.out), "spirv")
        os.makedirs(cache, exist_ok=True)
        a.extra += (f" --compilation-mode spir-v --compilation-cache-path {cache} --disable-spirv-validation"
                    f" --compilation-program {os.path.join(os.path.dirname(os.path.abspath(__file__)), 'offline_compiler.py')}")
    jobs = [(n, b, x + a.extra.split()) for n, b, x in suites(cts, source)]
    if a.suites:
        known = {j[0] for j in jobs} | {j[0].split("#")[0] for j in jobs}
        if unknown := [n for n in a.suites if n not in known]:
            p.error("no such suite: " + " ".join(unknown))
        jobs = [j for j in jobs if j[0] in a.suites or j[0].split("#")[0] in a.suites]
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    total, report = {}, {}
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
        for f in concurrent.futures.as_completed([pool.submit(run, j, env, out, a.timeout) for j in jobs]):
            name, r = f.result()
            report[name] = r
            c = count(r)
            for k, v in c.items():
                total[k] = total.get(k, 0) + v
            bad = [t for t, v in r["results"].items() if v not in ("pass", "skip")]
            state = "ok  " if r["exit"] == 0 and not bad else "FAIL"
            print(f"{state} {name:36} {r['seconds']:7}s  {c}  exit={r['exit']}", flush=True)
            for t in bad[:40]:
                print(f"       {r['results'][t]:12} {t}", flush=True)
    path = os.path.join(out, "summary.json")
    old = json.load(open(path))["suites"] if os.path.exists(path) and a.suites else {}
    old.update(report)
    json.dump({"suites": dict(sorted(old.items()))}, open(path, "w"), indent=1)
    print("TOTAL", total)


main()
