"""Combines the runs of the full measurement into the one result set the report is drawn from.

Usage: python consolidate.py <output name, e.g. final> [--exclude NAME]
Runs: full/pass1, full/pass2 (every library, every operation), full/rerun2, full/rerun3 (a few
library/operation pairs measured again because cells differed between the passes).

Library cell: every run is a process with 5 repetitions. The runs whose medians lie within 5% of
each other form a group; the largest group (the earliest on a tie) is used and its repetitions
are pooled. If no two runs agree, all repetitions are pooled and the cell is listed as noisy.
Eigen cell: Eigen is measured in every library process; the value is the median of the process
medians of pass 1 and pass 2 (8 or 10 processes), which also discards the one process in
which Eigen ran slow for no known reason.

Writes full/<name>/ in the layout of the harness (one file per library and operation), plus
consolidation.json (the runs and the choice for every cell) and noisy.md.
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "full" / sys.argv[1]
# Libraries left out of the result set altogether (their Eigen measurements too): --exclude NAME[,NAME]
EXCLUDE = set(sys.argv[sys.argv.index("--exclude") + 1].split(",")) if "--exclude" in sys.argv else set()
TOL = 0.05
RUNS = ("pass1", "pass2", "rerun2", "rerun3")

# library cells: key -> [(run, samples)]; Eigen cells: key -> [process median] from the passes
library = defaultdict(list)
eigen = defaultdict(list)
template = {}
for run in RUNS:
    for f in sorted(glob.glob(str(ROOT / "full" / run / "*/*/*.json"))):
        d = json.load(open(f))
        assert not d["run"]["failures"] and not d["run"]["errored_cells"], f
        lib = [a["key"] for a in d["arms"] if a["key"] != "eigen"][0]
        if lib in EXCLUDE:
            continue
        for m in d["measurements"]:
            assert not m["error"] and len(m["samples"]["flop_rate"]) == 5, (f, m["name"])
            cell = (lib, m["op"], m["scalar"], tuple(m["shape"].values()))
            if m["arm"] == "eigen":
                if run in ("pass1", "pass2"):
                    eigen[cell[1:]].append(median(m["samples"]["flop_rate"]))
            else:
                library[cell].append((run, m["samples"]))
        template.setdefault((lib, d["measurements"][0]["op"]), (f, d))


def choose(runs):
    """Indices of the runs used, and whether the cell is noisy."""
    med = [median(s["flop_rate"]) for _, s in runs]
    groups = [[j for j in range(len(runs)) if abs(med[j] / med[i] - 1) <= TOL] for i in range(len(runs))]
    best = max(groups, key=len)  # max keeps the first one on a tie
    if len(runs) > 1 and len(best) == 1:
        return list(range(len(runs))), True
    return best, False


chosen = {}
log = {}
for cell, runs in library.items():
    used, noisy = choose(runs)
    pooled = {k: [x for i in used for x in runs[i][1][k]] for k in ("flop_rate", "real_time_s")}
    chosen[cell] = pooled
    med = [median(s["flop_rate"]) for _, s in runs]
    log["|".join(map(str, (cell[0], cell[1], cell[2], "x".join(map(str, cell[3])))))] = {
        "runs": {r: med[i] for i, (r, _) in enumerate(runs)},
        "used": [runs[i][0] for i in used], "noisy": noisy,
        "spread_of_used": (max(med[i] for i in used) - min(med[i] for i in used)) / median(med[i] for i in used),
    }

by_pair = defaultdict(dict)
for (lib, op, scalar, shape), pooled in chosen.items():
    by_pair[lib, op][scalar, shape] = pooled

for (lib, op), (src, d) in sorted(template.items()):
    d = json.loads(json.dumps(d))
    for m in d["measurements"]:
        cell = (lib, m["op"], m["scalar"], tuple(m["shape"].values()))
        if m["arm"] == "eigen":
            procs = eigen[cell[1:]]
            m["samples"] = {"flop_rate": procs, "real_time_s": []}
            m["iterations"] = []
        else:
            m["samples"] = chosen[cell]
            m["iterations"] = []
    d["run"]["notes"] = "consolidated from " + ", ".join(RUNS) + "; see consolidation.json"
    target = OUT / "zen3-5950x" / "4c724636d" / Path(src).name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(d))

(OUT / "consolidation.json").write_text(json.dumps(log, indent=1))
noisy = sorted(k for k, v in log.items() if v["noisy"])
agree = sum(len(v["used"]) == len(v["runs"]) for v in log.values())
dropped = len(log) - agree - len(noisy)
lines = [f"{len(log)} library cells; all runs agree within {TOL:.0%} in {agree}; a run left out in {dropped}; "
         f"no two runs agree (all pooled) in {len(noisy)}.", ""]
lines += ["| cell | runs, median GFLOP/s |", "|---|---|"]
for k in noisy:
    lines.append(f"| {k} | " + ", ".join(f"{r} {v / 1e9:.2f}" for r, v in log[k]["runs"].items()) + " |")
(OUT / "noisy.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(len(list(OUT.rglob("*.json"))) - 1, "files written to", OUT)
