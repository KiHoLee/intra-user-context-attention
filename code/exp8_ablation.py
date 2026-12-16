"""E8: ablation of the proposed tokens at fixed operating points.

Schemes: RCA (soft knowledge-base decisions + reliability), RCA-NR (the same
soft decisions without the reliability vector; networks kbrn / kbn), RCA-L
(LMMSE tokens + reliability), RCA-LN (LMMSE tokens, no reliability), and the
per-sentence receiver and memory fusion for reference. Three training seeds;
the channel draws equal those of E2/E3 at the same point.
Writes data/e8_ablation.csv : corpus, L, snr_db, scheme, seed, errors, rate, n.
"""
import os, sys, csv, torch
sys.path.insert(0, os.path.dirname(__file__))
import receivers as R
from receivers import *

SEEDS = [0, 1, 2]
R.IntentEval.NET = dict(R.IntentEval.NET, **{"RCA-NR": ("kbrn", "kbr")})
R.SentenceEval.NET = dict(R.SentenceEval.NET, **{"RCA-NR": ("kbn", "kb")})
POINTS = {"woz": [(1, -5.0), (1, 0.0), (8, -5.0), (8, 0.0), (8, 10.0)],
          "ted": [(1, -5.0), (1, 0.0), (8, -7.5), (8, -5.0)]}
rows = []
for corpus, pts in POINTS.items():
    tb = TestBed(corpus)
    if corpus == "woz":
        evs = {s: IntentEval(tb, s, keys=("ps", "rca", "norel", "kbr", "kbrn", "zf")) for s in SEEDS}
        sch, draws, mask = ["PS", "MemF", "RCA", "RCA-NR", "RCA-L", "RCA-LN"], [11, 12, 13, 14], None
    else:
        evs = {s: SentenceEval(tb, s, keys=("rca", "norel", "kb", "kbn", "zf")) for s in SEEDS}
        sch, draws, mask = ["ML", "MemF", "RCA", "RCA-NR", "RCA-L", "RCA-LN"], [11, 12], tb.pos >= CFG["Wmax"]
    for L, snr in pts:
        acc = {}
        for dr in draws:
            r, a, v = tb.channel(L, snr, seed=dr + int(10 * snr) * 7 + L * 1000)
            for s in SEEDS:
                res = evs[s].all_schemes(r, a, v, schemes=sch)
                for k in sch:
                    e = res[k] if mask is None else res[k][mask]
                    acc.setdefault((k, s), []).append(e)
        line = f"{corpus} L={L} snr={snr}"
        for (k, s), lst in sorted(acc.items()):
            x = torch.cat(lst)
            rows.append([corpus, L, snr, k, s, x.sum().item(), x.mean().item(), x.numel()])
            if s == 0: line += f" | {k} {x.mean().item():.4f}"
        print(line, flush=True)
with open(os.path.join(DATA, "e8_ablation.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["corpus", "L", "snr_db", "scheme", "seed", "errors", "rate", "n"]); w.writerows(rows)
print("wrote e8_ablation.csv")
