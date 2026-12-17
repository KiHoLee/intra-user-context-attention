"""Table IV (ablation) rows from data/e8_ablation.csv, pooled over seeds and draws,
and the largest sample standard deviation over the five training seeds.

usage: python code/make_tables.py          prints the LaTeX rows
       python code/make_tables.py --check  checks that the manuscript holds exactly these rows
"""
import os, sys, csv
from collections import defaultdict
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLS = [("woz", 1, -5.0), ("woz", 8, -5.0), ("woz", 8, 0.0), ("woz", 1, 10.0), ("ted", 1, 0.0), ("ted", 8, -5.0)]
ROWS = [("RCA", "Proposed RCA"), ("RCA-NR", "RCA-NR"), ("RCA-L", "RCA-L"), ("RCA-NN", "RCA-NN"),
        ("RCA-MIX", "RCA-MIX"), ("MemF", "Memory fusion"), ("MemF-ZF", "MemF-ZF"),
        ("DF", "Decision feedback"), ("DF-C", "DF-C"), ("PS", "Per-sentence")]


def load():
    acc, per = defaultdict(lambda: [0.0, 0.0]), defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
    with open(os.path.join(ROOT, "data", "e8_ablation.csv")) as f:
        for r in csv.DictReader(f):
            k = (r["corpus"], int(r["L"]), float(r["snr_db"]), "PS" if r["scheme"] == "ML" else r["scheme"])
            acc[k][0] += float(r["errors"]); acc[k][1] += float(r["n"])
            per[k][r["seed"]][0] += float(r["errors"]); per[k][r["seed"]][1] += float(r["n"])
    p = {k: v[0] / v[1] for k, v in acc.items()}
    sd = {k: float(np.std([e / n for e, n in d.values()], ddof=1)) for k, d in per.items() if len(d) > 1}
    return p, sd


def rows():
    p, sd = load()
    out = []
    for key, label in ROWS:
        cells = []
        for c in COLS:
            if c + (key,) not in p:
                cells.append("-"); continue
            v = p[c + (key,)]
            b = min(p[c + (k,)] for k, _ in ROWS if c + (k,) in p)
            cells.append(f"\\textbf{{{v:.3f}}}" if f"{v:.3f}" == f"{b:.3f}" else f"{v:.3f}")
        out.append(label + " & " + " & ".join(cells) + r" \\")
    return out, max(sd.values()) if sd else float("nan")


if __name__ == "__main__":
    lines, msd = rows()
    if "--check" in sys.argv:                   # needs the manuscript source next to code/
        tex = open(os.path.join(ROOT, "Context_Attention_TCOM.tex")).read()
        bad = [l for l in lines if l not in tex]
        print("ablation rows OK" if not bad else "MISMATCH:\n" + "\n".join(bad))
        sys.exit(1 if bad else 0)
    print("\n".join(lines))
    print(f"% largest seed standard deviation: {msd:.4f}")
