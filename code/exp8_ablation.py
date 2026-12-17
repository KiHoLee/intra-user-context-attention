"""E8: ablations and conventional variants at fixed operating points, on the
channel draws of E2/E3 at the same points (draw seeds as in exp2_snr.py).

Intents : PS, HMM, DF (own decisions), DF-C (clean training), MemF (LMMSE),
          MemF-ZF, RCA, RCA-NR (no reliability), RCA-L (LMMSE tokens + reliability),
          RCA-NN (no null token), RCA-MIX (20% unrelated pasts in training), Genie
Talks   : ML, LinCtx, DF, DF-C, MemF, MemF-ZF, RCA, RCA-NR, RCA-L, Genie
Five training seeds. Writes data/e8_ablation.csv : corpus, L, snr_db, scheme, seed, errors, rate, n.
"""
import os, sys, csv, torch
sys.path.insert(0, os.path.dirname(__file__))
from receivers import *

SEEDS = SEEDS_ALL
POINTS = {"woz": [(1, -5.0), (1, 0.0), (1, 10.0), (8, -5.0), (8, 0.0), (8, 10.0)],
          "ted": [(1, 0.0), (1, 10.0), (8, -7.5), (8, -5.0)]}
NDRAW = {(1, 0.0): 16, (1, 10.0): 128, (8, -5.0): 5}           # as in exp2_snr.py
rows = []
for corpus, pts in POINTS.items():
    tb = TestBed(corpus)
    if corpus == "woz":
        evs = {s: IntentEval(tb, s) for s in SEEDS}
        sch = ["PS", "HMM", "DF", "DF-C", "MemF", "MemF-ZF", "RCA", "RCA-NR", "RCA-L", "RCA-NN", "RCA-MIX", "Genie"]
        mask = None
    else:
        evs = {s: SentenceEval(tb, s) for s in SEEDS}
        sch = ["ML", "LinCtx", "DF", "DF-C", "MemF", "MemF-ZF", "RCA", "RCA-NR", "RCA-L", "Genie"]
        mask = tb.pos >= CFG["Wmax"]
    for L, snr in pts:
        acc = {}
        draws = [11, 12, 13, 14] if corpus == "woz" else list(range(11, 11 + NDRAW.get((L, snr), 2)))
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
        for k in sch:
            line += f" | {k} {sum(torch.cat(acc[(k, s)]).mean().item() for s in SEEDS) / len(SEEDS):.4f}"
        print(line, flush=True)
with open(os.path.join(DATA, "e8_ablation.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["corpus", "L", "snr_db", "scheme", "seed", "errors", "rate", "n"]); w.writerows(rows)
print("wrote e8_ablation.csv")
