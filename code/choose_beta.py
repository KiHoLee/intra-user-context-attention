"""Pick the scale of the linear context term (lin) or of the HMM likelihood (hmm)
from the validation runs of exp10_checks.py: the value with the lowest error,
relative to per-sentence reception, averaged over the validation points."""
import os, sys, csv, collections
sys.path.insert(0, os.path.dirname(__file__))
from common import DATA
which = sys.argv[1]
rows = list(csv.DictReader(open(os.path.join(DATA, f"e10_{which}_beta.csv"))))
ref = "ML" if which == "lin" else "PS"
pre = "LinCtx_b" if which == "lin" else "HMM_b"
acc = collections.defaultdict(lambda: [0.0, 0])
for r in rows:
    acc[(r["L"], r["snr_db"], r["scheme"])][0] += float(r["errors"]); acc[(r["L"], r["snr_db"], r["scheme"])][1] += int(r["n"])
pts = sorted({(L, s) for (L, s, k) in acc})
score = collections.defaultdict(list)
for (L, s, k), (e, n) in acc.items():
    if k.startswith(pre):
        e0, n0 = acc[(L, s, ref)]
        score[float(k[len(pre):])].append((e / n) / (e0 / n0))
best = min(score, key=lambda b: sum(score[b]) / len(score[b]))
for b in sorted(score): print(b, round(sum(score[b]) / len(score[b]), 4), file=sys.stderr)
print(best)
