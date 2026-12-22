"""Charts and the per-routine table of README.md, from data/results.csv (blas_bench results, GFLOP/s).

Usage: python plot.py        (needs matplotlib; writes charts/ and data/summary.md)
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, NullLocator

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "charts"
OUT.mkdir(exist_ok=True)
MACHINE = "Intel Core i7-14700, Ubuntu 22.04.5, 1 thread"
COMPILERS = (("gcc", "gcc 11.4"), ("clang", "clang 14.0"))
LIBS = (("OpenBLAS", "#2a78d6", "o"), ("MKL", "#e34948", "s"), ("hwyBLAS", "#008a17", "D"))
OTHERS = ("OpenBLAS", "MKL")
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

rows = list(csv.DictReader(open(ROOT / "data" / "results.csv", newline="")))
groups = {}  # group -> routines, in file order
for r in rows:
    names = groups.setdefault(r["group"], [])
    if r["routine"] not in names:
        names.append(r["routine"])
routines = [(g, n) for g, names in groups.items() for n in names]


def gmean(values):
    return math.exp(sum(map(math.log, values)) / len(values))


def size_of(r):
    return int(r["size"].split("x")[0])


def band(r):
    n = size_of(r)
    if r["group"] == "BLAS 1":
        return 0 if n <= 256 else 2 if n > 1_000_000 else 1
    return 0 if n <= 64 else 1 if n <= 512 else 2


def precision(function):
    f = function.rstrip("_")
    special = {"scnrm2": "c", "scasum": "c", "csrot": "c", "dznrm2": "z", "dzasum": "z", "zdrot": "z"}
    if f in special:
        return special[f]
    return f[1] if f.startswith("i") else f[0]


def clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=7.5, length=2)


# --- overview heatmap ---------------------------------------------------------
CMAP = LinearSegmentedColormap.from_list("parity", ["#1b64be", "#84b9f3", "#efefef", "#f29a9a", "#c22f30"])
LIMIT = math.log2(3)
fig, axes = plt.subplots(1, 4, figsize=(15.5, 13.2), dpi=130, sharey=True)
panels = [(c, label, o) for c, label in COMPILERS for o in OTHERS]
for ax, (comp, label, other) in zip(axes, panels):
    for y, (group, name) in enumerate(routines):
        for x in range(3):
            ratio = [float(r[other]) / float(r["hwyBLAS"]) for r in rows
                     if r["compiler"] == comp and r["routine"] == name and band(r) == x and r[other]]
            if not ratio:
                ax.text(x, y, "–", ha="center", va="center", fontsize=8, color=MUTED)
                continue
            g = gmean(ratio)
            shade = max(-1.0, min(1.0, math.log2(g) / LIMIT))
            ax.add_patch(plt.Rectangle((x - 0.48, y - 0.45), 0.96, 0.90, color=CMAP((shade + 1) / 2), lw=0))
            ax.text(x, y, f"{g:.2f}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if abs(shade) > 0.62 else INK)
        if y and routines[y - 1][0] != group:
            ax.axhline(y - 0.5, color="#888888", lw=0.8)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(len(routines) - 0.5, -0.5)
    ax.set_xticks(range(3), ["small", "medium", "large"], fontsize=8)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, labelleft=ax is axes[0])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(f"{other}  ({label})", fontsize=10, pad=26)
axes[0].set_yticks(range(len(routines)), [n.upper() for _, n in routines], fontsize=8)
fig.suptitle("Speed relative to hwyBLAS: above 1 (red) the other library is faster, below 1 (blue) hwyBLAS is faster\n"
             f"Geometric mean over s, d, c, z and the sizes of each band. {MACHINE}", fontsize=10.5, y=0.985)
fig.subplots_adjust(left=0.065, right=0.99, top=0.915, bottom=0.01, wspace=0.08)
fig.savefig(OUT / "overview.png", facecolor="white")
plt.close(fig)

# --- gcc against clang --------------------------------------------------------
index = {(r["compiler"], r["function"], r["size"]): r for r in rows}


def compiler_ratio(name, lib):
    q = [float(index["clang", r["function"], r["size"]][lib]) / float(r[lib]) for r in rows
         if r["compiler"] == "gcc" and r["routine"] == name and r[lib]]
    return gmean(q) if q else None


order = sorted((n for _, n in routines), key=lambda n: compiler_ratio(n, "hwyBLAS"))
fig, ax = plt.subplots(figsize=(8.6, 10.6), dpi=130)
ax.axvline(1, color="#999999", lw=0.9)
for lib, color, marker in LIBS:
    pts = [(compiler_ratio(n, lib), y) for y, n in enumerate(order)]
    pts = [p for p in pts if p[0]]
    main = lib == "hwyBLAS"
    ax.scatter(*zip(*pts), s=42 if main else 24, color=color, marker=marker, zorder=3 if main else 2,
               label=lib if main else f"{lib} (same library in both runs: noise control)",
               alpha=1 if main else 0.65, edgecolors="white", linewidths=0.6)
for y, n in enumerate(order):
    v = compiler_ratio(n, "hwyBLAS")
    if v < 0.9 or v > 1.2:
        ax.annotate(f"{v:.2f}", (v, y), xytext=(8 if v > 1 else -8, 0), textcoords="offset points",
                    ha="left" if v > 1 else "right", va="center", fontsize=7.5, color=INK)
ax.set_xscale("log")
ticks = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
ax.xaxis.set_major_locator(FixedLocator(ticks))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xticklabels([f"{t:.1f}" for t in ticks])
ax.set_xlim(0.68, 1.62)
ax.set_yticks(range(len(order)), [n.upper() for n in order], fontsize=8)
ax.set_ylim(-0.8, len(order) - 0.2)
ax.grid(axis="y", color=GRID, lw=0.6)
ax.set_axisbelow(True)
clean(ax)
ax.set_xlabel("rate with clang 14 ÷ rate with gcc 11   (right of 1: clang is faster)", fontsize=8.5, color=INK)
ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), frameon=False, fontsize=8)
ax.set_title(f"clang 14.0 against gcc 11.4, per routine\nGeometric mean over s, d, c, z and all sizes. {MACHINE}",
             fontsize=10, pad=58)
fig.tight_layout()
fig.savefig(OUT / "gcc-vs-clang.png", facecolor="white")
plt.close(fig)

# --- one figure per routine: compilers x precisions ---------------------------
TYPES = (("s", "float"), ("d", "double"), ("c", "complex float"), ("z", "complex double"))
for group, name in routines:
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.3), dpi=110, sharex=True, sharey="col")
    mine = [r for r in rows if r["routine"] == name]
    sizes = sorted({size_of(r) for r in mine})
    for i, (comp, label) in enumerate(COMPILERS):
        for j, (t, tname) in enumerate(TYPES):
            ax = axes[i][j]
            cells = sorted((r for r in mine if r["compiler"] == comp and precision(r["function"]) == t), key=size_of)
            for lib, color, marker in LIBS:
                pts = [(size_of(r), float(r[lib])) for r in cells if r[lib]]
                if pts:
                    ax.plot(*zip(*pts), color=color, marker=marker, ms=4.5, lw=1.8 if lib == "hwyBLAS" else 1.4,
                            label=lib, zorder=3 if lib == "hwyBLAS" else 2)
            ax.set_xscale("log", base=2)
            ax.xaxis.set_major_locator(FixedLocator(sizes))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xticklabels([f"{s // 1024}K" if 1024 <= s < 2**20 and group == "BLAS 1" else "1M" if s == 2**20 else str(s)
                                for s in sizes], rotation=45)
            ax.grid(axis="y", color=GRID, lw=0.6)
            clean(ax)
            if i == 0:
                ax.set_title(f"{cells[0]['function'].rstrip('_')}  ({tname})", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(f"{label}\nGFLOP/s", fontsize=8.5, color=INK)
            if i == 1:
                ax.set_xlabel("vector length" if group == "BLAS 1" else "n", fontsize=8, color=MUTED)
    for ax in axes.flat:
        ax.set_ylim(bottom=0)
    handles = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), loc="upper right", ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle(f"{name.upper()}  –  {MACHINE}. Higher is better.", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    plt.close(fig)

# --- per-routine table --------------------------------------------------------
lines = ["# hwyBLAS rate relative to OpenBLAS and MKL, per routine", "",
         "Geometric mean of (hwyBLAS rate ÷ other library's rate) over all four precisions and all measured sizes.",
         "**Above 1, hwyBLAS is faster.** (The heatmap on the main page shows the inverse ratio, by size.)",
         "Generated by `plot.py` from `results.csv`.", "",
         "| Routine | vs OpenBLAS, gcc | vs OpenBLAS, clang | vs MKL, gcc | vs MKL, clang | Chart |",
         "|---|---:|---:|---:|---:|---|"]
for group, name in routines:
    cells = []
    for other in OTHERS:
        for comp, _ in COMPILERS:
            q = [float(r["hwyBLAS"]) / float(r[other]) for r in rows
                 if r["compiler"] == comp and r["routine"] == name and r[other]]
            cells.append(f"{gmean(q):.2f}" if q else "–")
    lines.append(f"| {name.upper()} | " + " | ".join(cells) + f" | [{name}](../charts/{name}.png) |")
(ROOT / "data" / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
print(f"{len(routines)} routines, {len(list(OUT.glob('*.png')))} charts")
