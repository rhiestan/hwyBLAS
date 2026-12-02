"""Writes the per-cell medians of the consolidated result set to a CSV: python export_csv.py <full/final> <out.csv>"""
import csv, glob, json, sys
from pathlib import Path
from statistics import median
root = Path(sys.argv[1]); log = json.load(open(root / "consolidation.json"))
rows, eig = [], {}
for f in sorted(glob.glob(str(root / "*/*/*.json"))):
    d = json.load(open(f))
    lib = [a["key"] for a in d["arms"] if a["key"] != "eigen"][0]
    for m in d["measurements"]:
        shape = "x".join(map(str, m["shape"].values()))
        g = median(m["samples"]["flop_rate"]) / 1e9
        if m["arm"] == "eigen":
            s = m["samples"]["flop_rate"]
            eig[m["op"], m["scalar"], shape] = (g, min(s) / 1e9, max(s) / 1e9, len(s))
        else:
            e = log[f"{lib}|{m['op']}|{m['scalar']}|{shape}"]
            rows.append([m["op"], m["scalar"], shape, lib, f"{g:.4g}", len(e["used"]), len(e["runs"]), int(e["noisy"])])
with open(sys.argv[2], "w", newline="") as out:
    w = csv.writer(out)
    w.writerow(["op", "scalar", "shape", "library", "gflops", "runs_used", "runs_measured", "noisy"])
    w.writerows(sorted(rows))
    for (op, sc, sh), (g, lo, hi, n) in sorted(eig.items()):
        w.writerow([op, sc, sh, "eigen", f"{g:.4g}", n, n, 0])
print(len(rows), "library rows", len(eig), "eigen rows")
