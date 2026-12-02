"""Applies the local changes to the comparison harness (run once on a clean checkout)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "eigen" / "benchmarks" / "comparison"


def edit(name, old, new, count=1):
    path = ROOT / name
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == count, (name, old[:80], text.count(old))
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


# --- one more library -------------------------------------------------------
edit("vendors.cmake", """# ---------------------------------------------------------------------------
# Selection
""", """eigen_bench_declare_vendor(hwyblas
  DISPLAY_NAME "hwyBLAS"
  BLA_VENDOR Generic
  INTERFACE_WIDTH lp64
  PROVIDES blas lapack
  NOTES "Single-threaded by design.")

# ---------------------------------------------------------------------------
# Selection
""")

# --- wall time ----------------------------------------------------------------------------
# Google Benchmark's CPU time advances in steps of 16 ms on Windows. With
# UseRealTime it sizes the runs and computes the rates from wall time.
header = ROOT / "bench_compare.h"
text = header.read_text(encoding="utf-8")
lines = text.split("\n")
found = 0
for i, line in enumerate(lines):
    if line.strip().startswith("->Args({__VA_ARGS__});"):
        found += 1
        if line.rstrip().endswith("\\"):  # more of the macro follows
            lines[i] = line.replace("->Args({__VA_ARGS__});", "->Args({__VA_ARGS__})->UseRealTime();")
        else:
            lines[i] = line.replace("->Args({__VA_ARGS__});", "->Args({__VA_ARGS__})->UseRealTime();")
assert found == 3, found
header.write_text("\n".join(lines), encoding="utf-8", newline="\n")


# --- run.py on Windows --------------------------------------------------------
edit("run.py", r'''(?P<dims>(?:/[a-z]+:\d+)+)$")''', r'''(?P<dims>(?:/[a-z]+:\d+)+)(?:/real_time)?$")
WINDOWS = sys.platform == "win32"''')

edit("run.py", '''def cpu_model() -> str:
''', '''def load_average() -> tuple[float, float, float]:
    """os.getloadavg(); on Windows the number of busy logical CPUs over three seconds."""
    if not WINDOWS:
        return os.getloadavg()
    import ctypes
    import time

    def times() -> tuple[int, int]:
        idle, kernel, user = (ctypes.c_uint64() for _ in range(3))
        ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
        return idle.value, kernel.value + user.value  # kernel time includes idle time

    idle0, total0 = times()
    time.sleep(3)
    idle1, total1 = times()
    busy = round((1 - (idle1 - idle0) / max(total1 - total0, 1)) * (os.cpu_count() or 1), 2)
    return (busy, busy, busy)


def set_affinity(cpus: list[int]) -> list[int]:
    """Windows: pins this process, which the benchmarks inherit; returns the old CPUs."""
    import ctypes
    from ctypes import wintypes

    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t),
                                         ctypes.POINTER(ctypes.c_size_t)]
    k.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    old, system = ctypes.c_size_t(), ctypes.c_size_t()
    process = k.GetCurrentProcess()
    k.GetProcessAffinityMask(process, ctypes.byref(old), ctypes.byref(system))
    if not k.SetProcessAffinityMask(process, sum(1 << c for c in cpus)):
        fail("cannot set the CPU affinity", 5)
    return [c for c in range(64) if old.value >> c & 1]


def cpu_model() -> str:
    if WINDOWS:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
''')

edit("run.py", '''        *arm.get("cmake_options", []),
    ]''', '''        *profile.get("build", {}).get("cmake_options", []),
        *arm.get("cmake_options", []),
    ]''')

edit("run.py", '''    for var, value in arm.get("thread_env", {}).items():''', '''    if arm.get("dll_dirs"):
        env["PATH"] = os.pathsep.join([*arm["dll_dirs"], env["PATH"]])
    env.pop("MKL_DEBUG_CPU_TYPE", None)
    for var, value in arm.get("thread_env", {}).items():''')

edit("run.py", '''    return subprocess.run(command, env=env, stdout=subprocess.DEVNULL).returncode''',
     '''    flags = subprocess.HIGH_PRIORITY_CLASS if WINDOWS else 0
    return subprocess.run(command, env=env, stdout=subprocess.DEVNULL, creationflags=flags).returncode''')

edit("run.py", '''        name = row.get("run_name") or row["name"]''',
     '''        name = (row.get("run_name") or row["name"]).removesuffix("/real_time")''')
# The harness carries local changes (see the run notes); Eigen itself must not.
edit("run.py", '''    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))''',
     '''    dirty = bool(git("status", "--porcelain", "--untracked-files=no", "--", "Eigen"))''')
edit("run.py", '''    load = os.getloadavg()[0]''', '''    load = load_average()[0]''')
edit("run.py", '''    pin = ["taskset", "-c", str(cpu_list)] if cpu_list and shutil.which("taskset") else []''',
     '''    pin = ["taskset", "-c", str(cpu_list)] if cpu_list and shutil.which("taskset") else []
    affinity = [int(c) for c in str(cpu_list).split(",")] if cpu_list and WINDOWS else []''')
edit("run.py", '''            binaries = sorted(p for p in (build_dir / "comparison").glob("bench_*_compare") if os.access(p, os.X_OK))''',
     '''            suffix = ".exe" if WINDOWS else ""
            binaries = sorted(p for p in (build_dir / "comparison").glob("bench_*_compare" + suffix)
                              if os.access(p, os.X_OK))''')
edit("run.py", '''            load_before = os.getloadavg()''', '''            load_before = load_average()
            old_affinity = set_affinity(affinity) if affinity else []''')
edit("run.py", '''                op = binary.name[len("bench_"):-len("_compare")].upper()''',
     '''                op = binary.stem[len("bench_"):-len("_compare")].upper()''')
edit("run.py", '''                    names = [n for n in names if re.search(args.filter, n)]''',
     '''                    names = [n for n in names if re.search(args.filter, n.removesuffix("/real_time"))]''')
edit("run.py", '''                    names = [n for n in names if not re.search(args.exclude, n)]''',
     '''                    names = [n for n in names if not re.search(args.exclude, n.removesuffix("/real_time"))]''')
edit("run.py", '''                out_json = build_dir / "comparison" / f"{binary.name}.{isa}.{arm_key}.json"''',
     '''                out_json = build_dir / "comparison" / f"{binary.stem}.{isa}.{arm_key}.json"''')
edit("run.py", '''            if args.dry_run:
                continue
            finished''', '''            if old_affinity:
                set_affinity(old_affinity)
            if args.dry_run:
                continue
            finished''')
edit("run.py", '''                    "pinning": " ".join(pin) or None,''',
     '''                    "pinning": " ".join(pin) or (f"affinity {affinity}, high priority" if affinity else None),''')
edit("run.py", '''"load_avg_after": os.getloadavg(),''', '''"load_avg_after": load_average(),''')
print("patched")
