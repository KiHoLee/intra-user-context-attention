"""E15-T: sentence detection (TED) with the current sentence at a fixed channel gain.

Over flat Rayleigh fading with independent slots, the error of any detector is
    P(rho) = int_0^inf e^{-g} P(err | current gain g; past at rho) dg
           = (1/rho) int_0^inf e^{-x/rho} p(x; rho) dx,
where p(x; rho) is the error when the current sentence arrives at the fixed
effective SNR x (average SNR rho, power gain x/rho) and the earlier sentences over flat
Rayleigh fading at the average SNR rho. This script measures p(x; rho) for every
detection scheme on a grid of x, for three values of rho, so that the Rayleigh
error and its high-SNR limit A/rho, A = int p(x; rho) dx, follow by quadrature.
The current and the earlier sentences come from two independent channel draws:
the likelihood of the current sentence from the fixed-gain draw, every past token
(soft decision, LMMSE estimate, decided sentence) and the linear prior from the
Rayleigh draw.
usage: python exp15_talks.py            writes data/e15_talks_gain.csv
"""
import os, sys, csv, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from receivers import *
from receivers import _avg_ll

SEEDS = SEEDS_ALL
SentenceEval.BETA_LIN = float(os.environ.get("BETA_LIN", 0.5))
X_DB = [float(x) for x in os.environ.get("X_DB", ",".join(str(x) for x in range(-24, 3))).split(",")]
RHO = [float(x) for x in os.environ.get("RHO_DB", "0,10,20").split(",")]
NDR = int(os.environ.get("NDRAW", 2))
SCH = ["ML", "LinCtx", "DF", "MemF", "RCA", "Genie"]

tb = TestBed("ted"); mask = tb.pos >= CFG["Wmax"]
evs = {s: SentenceEval(tb, s, keys=("kb", "norel", "dfo", "clean")) for s in SEEDS}
cs, lam = tb.cand_s, tb.lam
W = SentenceEval.W
rows = []


@torch.no_grad()
def past_side(rp, ap, vp):
    LLp = tb.exact_ll(rp, ap, cs)
    MLp = torch.cat([LLp[i:i+4096].argmax(-1) for i in range(0, tb.n, 4096)]); del LLp
    m = torch.cat([torch.softmax(_avg_ll(rp[i:i+2048], ap[i:i+2048], vp[i:i+2048], cs), -1) @ cs
                   for i in range(0, tb.n, 2048)])
    tok = {"kb": (m / lam.sqrt(), obs_features(rp, ap, vp, lam)[1]),
           "lmmse": obs_features(rp, ap, vp, lam),
           "df": (cs[MLp] / lam.sqrt(), torch.full_like(rp, REL_HI)),
           "true": (tb.s / lam.sqrt(), torch.full_like(rp, REL_HI))}
    lin = tb.linear_prior(rp, ap, vp, W, bs=1024)
    return tok, lin


for rho in RHO:
    for x in X_DB:
        acc = {}
        for dr in range(NDR):
            rp, ap, vp = tb.channel(1, rho, seed=9000 + 100 * dr + int(rho))
            tok, lin = past_side(rp, ap, vp)
            # the current slot is a flat Rayleigh slot at the average SNR rho whose power gain is x/rho,
            # so that the receiver and its channel estimator are exactly those of the Rayleigh run
            rc, ac, vc = tb.channel(1, rho, seed=5000 + 1000 * dr + int(10 * x) + int(rho), gain=10 ** ((x - rho) / 10))
            LLc = tb.exact_ll(rc, ac, cs)          # tb.noise belongs to the current draw
            ok = lambda j: (tb.cand_id[j] != tb.true_id).float()[mask]
            ml = ok(torch.cat([LLc[i:i+4096].argmax(-1) for i in range(0, tb.n, 4096)]))
            lc = ok(evs[SEEDS[0]].detect_with(LLc, ("lin",) + tuple(lin)))
            for s in SEEDS:
                ev = evs[s]
                res = {"ML": ml, "LinCtx": lc}
                for k in ("DF", "MemF", "RCA", "Genie"):
                    key, kind = ev.NET[k]
                    res[k] = ok(ev.detect_with(LLc, ("net", key, ev.ctx_u(key, tok[kind], W))))
                for k, e in res.items():
                    acc.setdefault((k, s), []).append(e)
            del LLc
        for (k, s), lst in sorted(acc.items()):
            e = torch.cat(lst)
            rows.append([rho, x, k, s, e.sum().item(), e.mean().item(), e.numel()])
        print("t", rho, x, {k: round(np.mean([torch.cat(acc[(k, s)]).mean().item() for s in SEEDS]), 4) for k in SCH}, flush=True)
    with open(os.path.join(DATA, "e15_talks_gain.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["rho_db", "x_db", "scheme", "seed", "errors", "rate", "n"]); w.writerows(rows)
print("wrote e15_talks_gain.csv", flush=True)
