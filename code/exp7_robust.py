"""E7: robustness checks.
  (a) channel-estimation quality: pilot gain 0..20 dB (WOZ L=8 at 0 dB,
      TED L=1 at 10 dB)
  (b) context-free control: test streams with the sentence order shuffled
      across the whole test set, so the past carries no information about the
      current sentence (WOZ and TED, flat fading)
Writes data/e7_pilot.csv and data/e7_shuffle.csv.
"""
import os, sys, csv, torch
sys.path.insert(0, os.path.dirname(__file__))
from receivers import *

SEEDS = SEEDS_ALL
prow, srow = [], []
for corpus, L, snr, draws in [("woz", 8, 0.0, [51, 52, 53, 54]), ("ted", 1, 10.0, [51, 52])]:
    tb = TestBed(corpus)
    if corpus == "woz":
        evs = {s: IntentEval(tb, s) for s in SEEDS}; mask = torch.ones(tb.n, dtype=torch.bool, device=DEVICE)
    else:
        evs = {s: SentenceEval(tb, s) for s in SEEDS}; mask = tb.pos >= CFG["Wmax"]
    for gp in [0.0, 3.0, 6.0, 9.0, 12.0, 20.0]:
        acc = {}
        for dr in draws:
            r, a, v = tb.channel(L, snr, Gp_db=gp, seed=dr * 10 + int(gp))
            for s in SEEDS:
                for k, e in evs[s].all_schemes(r, a, v).items():
                    if not k.endswith("_cos"): acc.setdefault((k, s), []).append(e[mask])
        for (k, s), lst in sorted(acc.items()):
            x = torch.cat(lst); prow.append([corpus, k, s, L, snr, gp, x.sum().item(), x.mean().item(), x.numel()])
        print(corpus, "gp", gp, {k: round(torch.cat(l).mean().item(), 4) for (k, s), l in acc.items() if s == 0}, flush=True)
    # shuffled control
    tbs = TestBed(corpus, shuffle=True)
    if corpus == "woz":
        evs = {s: IntentEval(tbs, s, shuffle=True) for s in SEEDS}
        shs = ["PS", "HMM", "DF", "MemF", "RCA", "Genie", "RCA-NR", "RCA-L", "MemF-ZF", "RCA-NN", "RCA-MIX"]
        mask = torch.ones(tbs.n, dtype=torch.bool, device=DEVICE); snrs = [-5.0, 0.0, 10.0]
    else:
        evs = {s: SentenceEval(tbs, s) for s in SEEDS}; mask = tbs.pos >= CFG["Wmax"]; snrs = [5.0, 10.0, 20.0]
        shs = None
    for sn in snrs:
        acc = {}
        for dr in draws:
            r, a, v = tbs.channel(1, sn, seed=dr * 7 + int(sn))
            for s in SEEDS:
                for k, e in evs[s].all_schemes(r, a, v, schemes=shs).items():
                    if not k.endswith("_cos"): acc.setdefault((k, s), []).append(e[mask])
        for (k, s), lst in sorted(acc.items()):
            x = torch.cat(lst); srow.append([corpus, k, s, 1, sn, x.sum().item(), x.mean().item(), x.numel()])
        print(corpus, "shuffled", sn, {k: round(torch.cat(l).mean().item(), 4) for (k, s), l in acc.items() if s == 0}, flush=True)
with open(os.path.join(DATA, "e7_pilot.csv"), "w", newline="") as fo:
    w = csv.writer(fo); w.writerow(["corpus", "scheme", "seed", "L", "snr_db", "Gp_db", "errors", "rate", "n"]); w.writerows(prow)
with open(os.path.join(DATA, "e7_shuffle.csv"), "w", newline="") as fo:
    w = csv.writer(fo); w.writerow(["corpus", "scheme", "seed", "L", "snr_db", "errors", "rate", "n"]); w.writerows(srow)
