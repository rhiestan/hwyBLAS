"""Charts and tables of README.md, from data/results.csv (Eigen comparison harness, GFLOP/s).

Usage: python plot.py        (needs matplotlib; writes charts/ and data/summary.md)

The gcc rows of results.csv contain only the hwyBLAS and Eigen arms; OpenBLAS and MKL values for gcc
comparisons are the ones of the clang run (the libraries are prebuilt, the compiler does not change them).
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "charts"
OUT.mkdir(exist_ok=True)
MACHINE = "Intel Core i7-14700, Ubuntu 22.04.5, 1 thread, Eigen comparison harness"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
OPS = ("AXPY", "DOT", "GEMV", "GEMM", "TRSM", "SYRK", "POTRF", "GETRF", "GEQRF", "SYEV", "GESDD", "GEEV")
BANDS = (("≤16", 0, 16), ("17–128", 17, 128), ("129–1024", 129, 1024), (">1024", 1025, 10**9))
NAMES = {"eigen": "Eigen", "openblas": "OpenBLAS", "mkl": "MKL", "hwyblas": "hwyBLAS"}
STYLE = {"eigen": ("#8a8a8a", "v"), "openblas": ("#2a78d6", "o"), "mkl": ("#e34948", "s"), "hwyblas": ("#008a17", "D")}
SCALARS = (("f64", "double"), ("f32", "float"))

# rate[compiler, op, scalar, shape, library]; shape is a tuple of ints
rate = {}
for r in csv.DictReader(open(ROOT / "data" / "results.csv", newline="")):
    shape = tuple(int(v) for v in r["shape"].split("x"))
    rate[r["compiler"], r["op"], r["scalar"], shape, r["library"]] = float(r["gflops"])
shapes = defaultdict(set)
for (c, op, sc, sh, lib) in rate:
    shapes[op, sc].add(sh)


def get(comp, op, sc, sh, lib):
    """Rate of a library; OpenBLAS and MKL come from the clang run in the gcc view."""
    if comp == "gcc" and lib in ("openblas", "mkl"):
        comp = "clang"
    return rate.get((comp, op, sc, sh, lib))


def gmean(v):
    return math.exp(sum(map(math.log, v)) / len(v))


def size(sh):
    return max(sh)


def is_square(sh):
    return len(set(sh)) == 1


def clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=7.5, length=2)


def ratio(comp, op, sc, lib, lo=0, hi=10**9, square_only=False):
    """geomean of (lib rate / hwyBLAS rate) over the shapes in [lo, hi]"""
    q = []
    for sh in shapes[op, sc]:
        if not (lo <= size(sh) <= hi) or (square_only and not is_square(sh)):
            continue
        a, b = get(comp, op, sc, sh, lib), get(comp, op, sc, sh, "hwyblas")
        if a and b:
            q.append(a / b)
    return gmean(q) if q else None


# --- overview heatmap ---------------------------------------------------------
CMAP = LinearSegmentedColormap.from_list("parity", ["#1b64be", "#84b9f3", "#efefef", "#f29a9a", "#c22f30"])
LIMIT = math.log2(3)
rows = [(op, band, lo, hi) for op in OPS for band, lo, hi in BANDS
        if any(lo <= size(sh) <= hi for sh in shapes[op, "f64"])]
OTHERS = ("eigen", "openblas", "mkl")
panels = [(comp, sc, name) for comp in ("clang", "gcc") for sc, name in SCALARS]
fig, axes = plt.subplots(1, 4, figsize=(13.5, 0.265 * len(rows) + 2.6), dpi=140, sharey=True)
for ax, (comp, sc, sname) in zip(axes, panels):
    for y, (op, band, lo, hi) in enumerate(rows):
        for x, lib in enumerate(OTHERS):
            g = ratio(comp, op, sc, lib, lo, hi)
            if g is None:
                ax.text(x, y, "–", ha="center", va="center", fontsize=8, color=MUTED)
                continue
            shade = max(-1.0, min(1.0, math.log2(g) / LIMIT))
            ax.add_patch(plt.Rectangle((x - 0.48, y - 0.46), 0.96, 0.92, color=CMAP((shade + 1) / 2), lw=0))
            ax.text(x, y, f"{g:.2f}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if abs(shade) > 0.62 else INK)
        if y and rows[y - 1][0] != op:
            ax.axhline(y - 0.5, color="#888888", lw=0.8)
    ax.set_xlim(-0.5, len(OTHERS) - 0.5)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xticks(range(len(OTHERS)), ["Eigen", "OpenBLAS", "MKL"], fontsize=8)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, labelleft=ax is axes[0])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"{sname}, hwyBLAS built with {comp}", fontsize=9.5, pad=26)
axes[0].set_yticks(range(len(rows)), [f"{op}  {band}" for op, band, _, _ in rows], fontsize=8)
fig.suptitle("Speed relative to hwyBLAS: above 1 (red) the other library is faster, below 1 (blue) hwyBLAS is\n"
             "Geometric mean over the sizes of each band (size = largest dimension). "
             f"{MACHINE}.\nIn the gcc panels Eigen is built with gcc; OpenBLAS and MKL are the clang run's values.",
             fontsize=9, y=0.995)
fig.subplots_adjust(left=0.11, right=0.995, top=0.915, bottom=0.01, wspace=0.08)
fig.savefig(OUT / "overview.png", facecolor="white")
plt.close(fig)

# --- gcc against clang --------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.6, 5.4), dpi=130)
ax.axvline(1, color="#999999", lw=0.9)
for y, op in enumerate(OPS):
    for lib, off in (("hwyblas", -0.12), ("eigen", 0.12)):
        for sc, _ in SCALARS:
            q = [rate["gcc", op, sc, sh, lib] / rate["clang", op, sc, sh, lib]
                 for sh in shapes[op, sc] if ("gcc", op, sc, sh, lib) in rate]
            color, marker = STYLE[lib]
            ax.scatter(gmean(q), y + off, s=30, color=color, marker=marker, facecolors=color if sc == "f64" else "white",
                       edgecolors=color, linewidths=1.2, zorder=3)
ax.set_xscale("log")
ticks = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
ax.xaxis.set_major_locator(FixedLocator(ticks))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xticklabels([f"{t:.1f}" for t in ticks])
ax.set_xlim(0.78, 1.45)
ax.set_yticks(range(len(OPS)), OPS, fontsize=8.5)
ax.set_ylim(len(OPS) - 0.4, -0.6)
ax.grid(axis="y", color=GRID, lw=0.6)
ax.set_axisbelow(True)
clean(ax)
ax.set_xlabel("rate with gcc ÷ rate with clang   (right of 1: gcc is faster)", fontsize=8.5, color=INK)
for lib in ("hwyblas", "eigen"):
    ax.scatter([], [], color=STYLE[lib][0], marker=STYLE[lib][1], s=30, label=f"{NAMES[lib]}")
ax.scatter([], [], facecolors="#444444", edgecolors="#444444", s=30, label="double (filled)")
ax.scatter([], [], facecolors="white", edgecolors="#444444", s=30, label="float (open)")
ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), frameon=False, fontsize=8, ncol=2)
ax.set_title("gcc against clang, per operation (geometric mean over all sizes)", fontsize=10, pad=48)
fig.tight_layout()
fig.savefig(OUT / "gcc-vs-clang.png", facecolor="white")
plt.close(fig)

# --- one chart per operation: rate over size for square problems ---------------
for op in OPS:
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), dpi=110, sharex="col", sharey="col")
    for i, comp in enumerate(("clang", "gcc")):
        for j, (sc, sname) in enumerate(SCALARS):
            ax = axes[i][j]
            sq = sorted(sh for sh in shapes[op, sc] if is_square(sh))
            xs = [sh[0] for sh in sq]
            for lib in ("eigen", "openblas", "mkl", "hwyblas"):
                pts = [(sh[0], get(comp, op, sc, sh, lib)) for sh in sq if get(comp, op, sc, sh, lib)]
                color, marker = STYLE[lib]
                dashed = comp == "gcc" and lib in ("openblas", "mkl")
                ax.plot(*zip(*pts), color=color, marker=marker, ms=4, lw=1.8 if lib == "hwyblas" else 1.3,
                        ls="--" if dashed else "-", alpha=0.55 if dashed else 1, label=NAMES[lib],
                        zorder=3 if lib == "hwyblas" else 2)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.xaxis.set_major_locator(FixedLocator([x for x in xs if x in (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 16384, 131072, 1048576, 16777216)]))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xticklabels([f"{x // 1024}K" if 1024 <= x < 2**20 and op in ("AXPY", "DOT") else f"{x // 2**20}M" if x >= 2**20 else str(x)
                                for x in ax.get_xticks()], rotation=45)
            ax.grid(axis="y", color=GRID, lw=0.6)
            clean(ax)
            if i == 0:
                ax.set_title(f"{op}  ({sname})", fontsize=9.5, color=INK)
            if j == 0:
                ax.set_ylabel(f"hwyBLAS built with {comp}\nGFLOP/s" if i == 0 else f"hwyBLAS and Eigen built with gcc\nGFLOP/s (dashed: clang run)",
                              fontsize=8.5, color=INK)
            if i == 1:
                ax.set_xlabel("vector length" if op in ("AXPY", "DOT") else "n", fontsize=8, color=MUTED)
    handles = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle(f"{op}, square problems  –  {MACHINE}. Higher is better.", x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(OUT / f"{op.lower()}.png", facecolor="white")
    plt.close(fig)

# --- non-square shapes: one dot row per shape (clang run, hwyBLAS also with gcc) -
for op in OPS:
    other = sorted({sh for sc, _ in SCALARS for sh in shapes[op, sc] if not is_square(sh)},
                   key=lambda s: (size(s), s))
    if not other:
        continue
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 0.33 * len(other) + 1.7), dpi=110, sharey=True)
    for ax, (sc, sname) in zip(axes, SCALARS):
        for y, sh in enumerate(other):
            for lib in ("eigen", "openblas", "mkl", "hwyblas"):
                v = get("clang", op, sc, sh, lib)
                color, marker = STYLE[lib]
                if v:
                    ax.scatter(v, y, s=26, color=color, marker=marker, zorder=3, edgecolors="white", linewidths=0.4)
            v = get("gcc", op, sc, sh, "hwyblas")
            if v:
                ax.scatter(v, y, s=36, facecolors="none", edgecolors=STYLE["hwyblas"][0], marker="D", linewidths=1.1, zorder=4)
        ax.set_xscale("log")
        for fmt in (ax.xaxis.set_major_formatter, ax.xaxis.set_minor_formatter):
            fmt(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.tick_params(which="both", labelsize=7)
        ax.set_yticks(range(len(other)), ["×".join(map(str, s)) for s in other], fontsize=8)
        ax.set_ylim(len(other) - 0.4, -0.6)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        clean(ax)
        ax.set_title(sname, fontsize=9.5)
        ax.set_xlabel("GFLOP/s (log scale)", fontsize=8, color=MUTED)
    for lib in ("eigen", "openblas", "mkl", "hwyblas"):
        axes[0].scatter([], [], color=STYLE[lib][0], marker=STYLE[lib][1], s=26, label=NAMES[lib] + (" (clang)" if lib == "hwyblas" else ""))
    axes[0].scatter([], [], facecolors="none", edgecolors=STYLE["hwyblas"][0], marker="D", s=36, label="hwyBLAS (gcc)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.suptitle(f"{op}, other shapes  –  {MACHINE}. Higher is better.", x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(OUT / f"{op.lower()}_shapes.png", facecolor="white")
    plt.close(fig)

# --- summary tables -------------------------------------------------------------
lines = ["# hwyBLAS rate relative to the other libraries, per operation", "",
         "Geometric mean of (hwyBLAS rate ÷ other library's rate) over all sizes. **Above 1, hwyBLAS is faster.**",
         "In the gcc columns, hwyBLAS and Eigen are built with gcc; OpenBLAS and MKL are the values of the clang run.",
         "Generated by `plot.py` from `results.csv`.", "",
         "| Operation | Scalar | vs Eigen, clang | vs Eigen, gcc | vs OpenBLAS, clang | vs OpenBLAS, gcc | vs MKL, clang | vs MKL, gcc | gcc ÷ clang (hwyBLAS) |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
for op in OPS:
    for sc, sname in SCALARS:
        cells = []
        for lib in ("eigen", "openblas", "mkl"):
            for comp in ("clang", "gcc"):
                g = ratio(comp, op, sc, lib)
                cells.append(f"{1 / g:.2f}")
        q = [rate["gcc", op, sc, sh, "hwyblas"] / rate["clang", op, sc, sh, "hwyblas"] for sh in shapes[op, sc]]
        lines.append(f"| {op} | {sname} | " + " | ".join(cells) + f" | {gmean(q):.2f} |")
(ROOT / "data" / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
print(len(list(OUT.glob("*.png"))), "charts")
