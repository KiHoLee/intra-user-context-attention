"""E11: paired confidence intervals and the intent-switch split.

At key operating points, every scheme is evaluated on the same draws (those of
E2/E3) for all five seeds, and the errors are summed per dialogue (MultiWOZ) or
per stream of 32 sentences (TED). A paired bootstrap over dialogues or streams
(2,000 resamples) gives a 95% interval for the relative error reduction of RCA
against every other scheme, 1 - err(RCA) / err(X). For MultiWOZ, the errors are
also split by whether the intent of the turn differs from that of the previous
turn (switch) or not (same), turns with a past only.
Writes data/e11_boot.csv and data/e11_switch.csv.
"""
import os, sys, csv, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from receivers import *

SEEDS = SEEDS_ALL
B = 2000
NDRAW = {(1, 0.0): 16, (1, 10.0): 128, (8, -5.0): 5}
POINTS = {"woz": [(1, -5.0), (1, 0.0), (1, 10.0), (8, -5.0), (8, 0.0), (8, 10.0)],
          "ted": [(1, 0.0), (1, 10.0), (8, -5.0)]}
brows, srows = [], []
rng = np.random.default_rng(11)
for corpus, pts in POINTS.items():
    tb = TestBed(corpus)
    if corpus == "woz":
        evs = {s: IntentEval(tb, s) for s in SEEDS}
        sch = ["PS", "HMM", "DF", "MemF", "RCA", "Genie"]
        mask = torch.ones(tb.n, dtype=torch.bool, device=DEVICE)
        lab = evs[0].lab
        prev = torch.cat([lab[:1], lab[:-1]])
        has = tb.pos >= 1
        groups = {"switch": has & (lab != prev), "same": has & (lab == prev)}
    else:
        evs = {s: SentenceEval(tb, s) for s in SEEDS}
        sch = ["ML", "LinCtx", "DF", "MemF", "RCA", "Genie"]
        mask = tb.pos >= CFG["Wmax"]
        groups = {}
    cl = tb.sid_t                                      # cluster = dialogue or stream
    ncl = int(cl.max()) + 1
    for L, snr in pts:
        E = {k: torch.zeros(ncl, dtype=torch.float64, device=DEVICE) for k in sch}
        N = torch.zeros(ncl, dtype=torch.float64, device=DEVICE)
        G = {(k, g): [0.0, 0] for k in sch for g in groups}
        draws = [11, 12, 13, 14] if corpus == "woz" else list(range(11, 11 + NDRAW.get((L, snr), 2)))
        for dr in draws:
            r, a, v = tb.channel(L, snr, seed=dr + int(10 * snr) * 7 + L * 1000)
            for s in SEEDS:
                res = evs[s].all_schemes(r, a, v, schemes=sch)
                N.index_add_(0, cl[mask], torch.ones(int(mask.sum()), dtype=torch.float64, device=DEVICE))
                for k in sch:
                    e = res[k].double()
                    E[k].index_add_(0, cl[mask], e[mask])
                    for g, gm in groups.items():
                        G[(k, g)][0] += e[gm].sum().item(); G[(k, g)][1] += int(gm.sum())
        Ec = {k: x.cpu().numpy() for k, x in E.items()}
        idx = rng.integers(0, ncl, size=(B, ncl))
        boot = {k: Ec[k][idx].sum(1) for k in sch}
        for k in sch:
            if k == "RCA": continue
            red = 1 - boot["RCA"] / np.maximum(boot[k], 1e-12)
            pt = 1 - Ec["RCA"].sum() / Ec[k].sum()
            lo, hi = np.percentile(red, [2.5, 97.5])
            brows.append([corpus, L, snr, k, Ec["RCA"].sum() / N.sum().item(), Ec[k].sum() / N.sum().item(), pt, lo, hi])
            print(corpus, L, snr, "RCA vs", k, f"reduction {pt:.4f} [{lo:.4f}, {hi:.4f}]", flush=True)
        for (k, g), (e, n) in G.items():
            srows.append([L, snr, k, g, e, n, e / max(n, 1)])
        if groups:
            print(corpus, L, snr, {f"{k}/{g}": round(e / max(n, 1), 4) for (k, g), (e, n) in G.items()}, flush=True)
with open(os.path.join(DATA, "e11_boot.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["corpus", "L", "snr_db", "scheme", "err_rca", "err_scheme", "reduction", "ci_lo", "ci_hi"])
    w.writerows(brows)
with open(os.path.join(DATA, "e11_switch.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["L", "snr_db", "scheme", "case", "errors", "n", "rate"]); w.writerows(srows)
print("wrote e11_boot.csv, e11_switch.csv")
