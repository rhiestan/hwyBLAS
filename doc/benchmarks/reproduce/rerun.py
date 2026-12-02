"""Reruns chosen (library, operation) pairs into full/<name>, same settings as full.py.

Usage: python rerun.py <name> "hwyblas AXPY" "mkl GEMV" ...
"""
import ctypes, os, subprocess, sys, time, re
from pathlib import Path
sys.argv, args = sys.argv[:1], sys.argv[1:]
src = (Path(__file__).parent / "full.py").read_text().replace("\nmain()\n", "\n")
ns = {"__file__": str(Path(__file__).parent / "full.py")}
exec(compile(src, "full.py", "exec"), ns)
results = ns["ROOT"] / "full" / args[0]
plan = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True).stdout.strip()
print("rerun:", plan, flush=True)
if ns["HIGH_PERFORMANCE"] not in plan:
    sys.exit("rerun: power plan is not High performance")
results.mkdir(parents=True, exist_ok=True)
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
for pair in args[1:]:
    library, op = pair.split()
    print(f"rerun: {time.strftime('%H:%M:%S')} start {pair}", flush=True)
    command = [sys.executable, str(ns["RUN"]), "--machine", "zen3-5950x", "--machines-dir", str(ns["ROOT"] / "profiles"),
               "--arms", library, "--ops", op, "--scalars", "f32,f64", "--filter", ns["grid_filter"](op),
               "--no-build", "--build-dir", str(ns["ROOT"] / "build/comparison"), "--results-dir", str(results),
               "--repetitions", "5", "--min-time", "0.2s", "--allow-noisy"]
    with open(results / f"{library}-{op}.log", "w") as log:
        status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"rerun: {time.strftime('%H:%M:%S')} {pair}: exit {status}", flush=True)
print("rerun: finished", flush=True)
