"""Final charts from the consolidated result set (tools/consolidate.py): the reference page's rate charts plus an overview against hwyBLAS.

Usage: python plot_final.py final <output directory>
"""
import glob
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
PASS, OUT = sys.argv[1], Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
FILES = sorted(glob.glob(str(ROOT / "full" / PASS / "*/*/*.json")))
MACHINE = ("AMD Ryzen 9 5950X (Zen 3), DDR4-2400, Windows 11, Clang 22.1.2, AVX2, 1 thread. "
           "median of 10 or more repetitions")

# The reference page's plotting script (libeigen.gitlab.io), with two libraries added.
spec = importlib.util.spec_from_file_location(
    "plot_comparison", ROOT / "downloads/site/scripts/benchmarks/plot_comparison.py")
page = importlib.util.module_from_spec(spec)
spec.loader.exec_module(page)
style = dict(page.STYLE)
page.STYLE.clear()  # the order of the entries is the drawing order: hwyBLAS goes on top
page.STYLE.update({
    "eigen": style["eigen"],
    "openblas": style["openblas"],
    "mkl": ("oneMKL", *style["mkl"][1:]),
    "aocl": style["aocl"],
    "hwyblas": ("hwyBLAS", "#008a17", "*", "-"),
})
sys.argv = ["plot_comparison.py", "--out-dir", str(OUT / "charts"), "--machine-line", MACHINE,
            "--cache", "L1=32K", "--cache", "L2=512K", "--cache", "L3=32M", *FILES]
page.main()

# --- overview: every library's speed relative to hwyBLAS ----------------------
rates = {}
for f in FILES:
    d = json.load(open(f))
    library = [a["key"] for a in d["arms"] if a["key"] != "eigen"][0]
    for m in d["measurements"]:
        who = "eigen" if m["arm"] == "eigen" else library
        rates.setdefault((who, m["op"], m["scalar"], tuple(m["shape"].values())), []).extend(
            m["samples"]["flop_rate"])
rates = {k: median(v) for k, v in rates.items()}

OPS = ("AXPY", "DOT", "GEMV", "GEMM", "TRSM", "SYRK", "POTRF", "GETRF", "GEQRF", "SYEV", "GESDD", "GEEV")
BANDS = (("≤16", 0, 16), ("17–128", 17, 128), ("129–1024", 129, 1024), (">1024", 1025, 10**9))
OTHERS = ("eigen", "openblas", "mkl", "aocl")
HEAD = ("Eigen", "Open-\nBLAS", "oneMKL", "AOCL-\nBLIS")
# Diverging: blue where hwyBLAS is faster, red where the other library is, gray at parity.
CMAP = LinearSegmentedColormap.from_list("parity", ["#1b64be", "#84b9f3", "#efefef", "#f29a9a", "#c22f30"])
LIMIT = math.log2(3)

rows = []
for op in OPS:
    for band, lo, hi in BANDS:
        base = {k[3]: v for k, v in rates.items() if k[:2] == ("hwyblas", op) and lo <= max(k[3]) <= hi}
        if base:
            rows.append((op, band, lo, hi))

fig, axes = plt.subplots(1, 2, figsize=(10.5, 0.27 * len(rows) + 2.4), dpi=150)
for ax, scalar, title in zip(axes, ("f64", "f32"), ("double", "float")):
    for y, (op, band, lo, hi) in enumerate(rows):
        for x, who in enumerate(OTHERS):
            ratio = [rates[who, op, scalar, k[3]] / v for k, v in rates.items()
                     if k[:3] == ("hwyblas", op, scalar) and lo <= max(k[3]) <= hi
                     and (who, op, scalar, k[3]) in rates]
            if not ratio:
                ax.text(x, y, "–", ha="center", va="center", fontsize=8, color="#666666")
                continue
            g = math.exp(sum(map(math.log, ratio)) / len(ratio))
            shade = max(-1.0, min(1.0, math.log2(g) / LIMIT))
            ax.add_patch(plt.Rectangle((x - 0.48, y - 0.46), 0.96, 0.92, color=CMAP((shade + 1) / 2), lw=0))
            ax.text(x, y, f"{g:.2f}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if abs(shade) > 0.62 else "#191919")
        if y and rows[y - 1][0] != op:
            ax.axhline(y - 0.5, color="#888888", lw=0.8)
    ax.set_xlim(-0.5, len(OTHERS) - 0.5)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xticks(range(len(OTHERS)), HEAD, fontsize=8)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), [f"{op}  {band}" for op, band, _, _ in rows], fontsize=8)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, fontsize=11, pad=34)
fig.suptitle("Speed relative to hwyBLAS, 1 thread: above 1 (red) the other library is faster, below 1 (blue) hwyBLAS is\n"
             f"Geometric mean over the sizes in each band (size = largest dimension). {MACHINE}", fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(OUT / "overview.png", bbox_inches="tight")
fig.savefig(OUT / "overview.svg", bbox_inches="tight")
plt.close(fig)

