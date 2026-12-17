"""E5: interpretation error versus the context window W (number of past
sentences the receiver attends over), eight-tap frequency-selective fading,
independent slots. MultiWOZ at 0 dB (W = 1..8), TED at -5 dB (W = 1..16).
W = 0 is the per-sentence receiver, which every row carries as the reference.
Writes data/e5_window.csv.
"""
import os, sys, csv, torch
sys.path.insert(0, os.path.dirname(__file__))
from receivers import *

SEEDS = SEEDS_ALL
rows = []
L = 8
for corpus, snr, Ws, draws in [("woz", 0.0, [1, 2, 3, 4, 5, 6, 8], [31, 32, 33, 34]),
                               ("ted", -5.0, [1, 2, 4, 6, 8, 12, 16], [31, 32])]:
    tb = TestBed(corpus)
    if corpus == "woz":
        evs = {s: IntentEval(tb, s) for s in SEEDS}; mask = torch.ones(tb.n, dtype=torch.bool, device=DEVICE)
        schemes = ["PS", "HMM", "DF", "MemF", "RCA", "Genie"]
    else:
        evs = {s: SentenceEval(tb, s) for s in SEEDS}; mask = tb.pos >= CFG["Wmax"]
        schemes = ["ML", "LinCtx", "DF", "MemF", "RCA", "Genie"]
    chans = [tb.channel(L, snr, seed=dr) for dr in draws]
    for W in Ws:
        acc = {}
        for (r, a, v) in chans:
            for s in SEEDS:
                for k, e in evs[s].all_schemes(r, a, v, W=W, schemes=schemes).items():
                    if not k.endswith("_cos"):
                        acc.setdefault((k, s), []).append(e[mask])
        line = f"{corpus} W={W}"
        for (k, s), lst in sorted(acc.items()):
            x = torch.cat(lst)
            rows.append([corpus, k, s, snr, W, x.sum().item(), x.mean().item(), x.numel()])
            if s == 0: line += f" | {k} {x.mean().item():.4f}"
        print(line, flush=True)
with open(os.path.join(DATA, "e5_window.csv"), "w", newline="") as fo:
    w = csv.writer(fo); w.writerow(["corpus", "scheme", "seed", "snr_db", "W", "errors", "rate", "n"]); w.writerows(rows)
