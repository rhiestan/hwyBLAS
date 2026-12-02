"""One pass of the full run: every operation on every library over the shapes of the reference page.

Usage: python full.py pass1 [--check]
The operations are the outer loop, so an interrupted pass leaves whole operations complete.
A rerun skips the (library, operation) pairs listed in <results>/done.txt.
--check only verifies that every shape of the grid is registered in every binary.
"""
import ctypes
import json
import os
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "eigen/benchmarks/comparison/run.py"
SHAPES = json.load(open(ROOT / "tools/shapes.json"))
BLAS = ("AXPY", "DOT", "GEMV", "GEMM", "TRSM", "SYRK")
OPS = ("AXPY", "DOT", "GEMV", "TRSM", "SYRK", "POTRF", "GETRF", "GEEV", "SYEV", "GEMM", "GEQRF", "GESDD")
LIBRARIES = ("hwyblas", "openblas", "mkl", "aocl")
REPETITIONS = 5
HIGH_PERFORMANCE = "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c"


def grid_filter(op):
    return "/(?:f32|f64)/(?:" + "|".join(map(re.escape, SHAPES[op])) + ")$"


def pairs():
    return [(library, op) for op in OPS for library in LIBRARIES if library != "aocl" or op in BLAS]


def check():
    profile = tomllib.load(open(ROOT / "profiles/zen3-5950x.toml", "rb"))
    bad = 0
    for library, op in pairs():
        exe = ROOT / f"build/comparison/x86-64-avx2__{library}/comparison/bench_{op.lower()}_compare.exe"
        env = dict(os.environ)
        env["PATH"] = os.pathsep.join([*profile["arms"][library].get("dll_dirs", []), env["PATH"]])
        out = subprocess.run([str(exe), "--benchmark_list_tests=true"], env=env, capture_output=True, text=True)
        names = [n.removesuffix("/real_time") for n in out.stdout.split()]
        found = sum(bool(re.search(grid_filter(op), n)) for n in names)
        expected = 4 * len(SHAPES[op])  # Eigen and the library, f32 and f64
        if found != expected:
            bad += 1
            print(f"{library} {op}: {found} of {expected} cells (exit {out.returncode})")
    print(f"check: {len(pairs())} binaries, {bad} incomplete")
    return bad


def main():
    results = ROOT / "full" / sys.argv[1]
    if "--check" in sys.argv:
        sys.exit(check() != 0)
    plan = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True).stdout.strip()
    print("full:", plan, flush=True)
    if HIGH_PERFORMANCE not in plan:
        sys.exit("full: the active power plan is not High performance; nothing was run")
    results.mkdir(parents=True, exist_ok=True)
    done_file = results / "done.txt"
    done = set(done_file.read_text().split("\n")) if done_file.exists() else set()
    # Keeps the machine from going to sleep while this process lives.
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    failed = []
    for library, op in pairs():
        key = f"{library} {op}"
        if key in done:
            continue
        print(f"full: {time.strftime('%H:%M:%S')} start {key}", flush=True)
        command = [sys.executable, str(RUN), "--machine", "zen3-5950x", "--machines-dir", str(ROOT / "profiles"),
                   "--arms", library, "--ops", op, "--scalars", "f32,f64", "--filter", grid_filter(op),
                   "--no-build", "--build-dir", str(ROOT / "build/comparison"), "--results-dir", str(results),
                   "--repetitions", str(REPETITIONS), "--min-time", "0.2s", "--allow-noisy"]
        with open(results / f"{library}-{op}.log", "w") as log:
            status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"full: {time.strftime('%H:%M:%S')} {key}: exit {status}", flush=True)
        if status == 0:
            with open(done_file, "a") as f:
                f.write(key + "\n")
        else:
            failed.append(key)
    print("full: finished; failed:", failed or "none", flush=True)


main()
