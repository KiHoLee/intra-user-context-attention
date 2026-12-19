"""Key numbers quoted in the text, computed from the stored CSV files (no simulation).

Writes data/summary_snr.csv: corpus, L, scheme, target error, SNR (dB) at which the
pooled error rate reaches the target (log-linear interpolation), and SNR gain over the
per-sentence receiver; and data/summary_points.csv: pooled error rate and ratio to the
per-sentence receiver at every grid point, with the seed standard deviation.
usage: python code/summarize.py
"""
import os, csv, math
from collections import defaultdict
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
# dialogues: E15 receivers (RCA = RCA-Q, per-sentence = RCA-Q0; scheme names of the evaluation code)
SPEC = {"woz": ("e15_snr.csv", "RCA-Q0", {1: [0.4, 0.3, 0.2], 8: [0.4, 0.3, 0.2]}),
        "ted": ("e3_ted_snr.csv", "ML", {1: [0.3, 0.1, 0.03, 0.01, 0.003], 8: [0.3, 0.1, 0.03, 0.01]})}


def load(name):
    pooled, seeds = defaultdict(lambda: [0.0, 0.0]), defaultdict(list)
    with open(os.path.join(DATA, name)) as f:
        for r in csv.DictReader(f):
            if r.get("metric", "err") != "err":         # e3 files carry err and cos rows, e15 err only
                continue
            k = (r["scheme"], int(r["L"]), float(r["snr_db"]))
            pooled[k][0] += float(r["value"] if "value" in r else r["errors"]); pooled[k][1] += float(r["n"])
            seeds[k].append(float(r["rate"]))
    # sample standard deviation over the training seeds (ddof = 1)
    return {k: v[0] / v[1] for k, v in pooled.items()}, {k: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
                                                         for k, v in seeds.items()}


def snr_at(pts, target):
    """SNR where the error first reaches the target, log-linear interpolation"""
    pts = sorted(pts)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 >= target > y1 and y1 > 0:
            t = (math.log(y0) - math.log(target)) / (math.log(y0) - math.log(y1))
            return x0 + t * (x1 - x0)
    return float("nan")


srows, prows = [], []
for corpus, (name, ref, targets) in SPEC.items():
    if not os.path.exists(os.path.join(DATA, name)):
        continue
    p, sd = load(name)
    schemes = sorted({k[0] for k in p})
    for L, tl in targets.items():
        for tgt in tl:
            x_ref = snr_at([(k[2], v) for k, v in p.items() if k[0] == ref and k[1] == L], tgt)
            for s in schemes:
                x = snr_at([(k[2], v) for k, v in p.items() if k[0] == s and k[1] == L], tgt)
                srows.append([corpus, L, s, tgt, round(x, 3), round(x_ref - x, 3)])
    for (s, L, snr), v in sorted(p.items()):
        prows.append([corpus, L, snr, s, round(v, 6), round(v / p[(ref, L, snr)], 4) if p[(ref, L, snr)] > 0 else "",
                      round(sd[(s, L, snr)], 6)])

with open(os.path.join(DATA, "summary_snr.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["corpus", "L", "scheme", "target", "snr_db", "gain_db"]); w.writerows(srows)
with open(os.path.join(DATA, "summary_points.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["corpus", "L", "snr_db", "scheme", "err", "ratio_to_ps", "seed_std"]); w.writerows(prows)
for r in srows:
    if r[2] in ("RCA", "DF", "MemF", "HMM", "LinCtx", "Genie", "RCA-Q", "RCA-K", "MemF-Q", "DF-Q"):
        print(*r)
