"""E9: how often the context term changes the decision on the current sentence,
versus the realized SNR of the current sentence (flat fading, independent slots).

TED: per-sentence ML detection (argmax of the likelihood) versus RCA, memory fusion
and the genie reference, which add their context terms to the same likelihood
(detector of the paper, likelihood plus context term). Sentences with a full window.
MultiWOZ: each learned receiver versus the per-sentence receiver of the paper, the
intent network trained and run with an empty past, of the same training seed.
Turns with at least one earlier turn. Since the two decisions come from different
networks, the control PS-alt compares the per-sentence receivers of two training
seeds, which shows how often two networks disagree without any context.

At a fixed average SNR the earlier sentences have the same quality in every bin,
so the bins isolate the reliability of the current sentence. Bins of 2.5 dB of the
realized SNR |H_hat|^2 * SNR of the current sentence. Per (point, scheme, seed,
bin): decisions, changed decisions, errors corrected (no-context wrong, context
right), errors introduced (no-context right, context wrong), errors without and
with context. Three training seeds. Writes data/e9_override.csv.
"""
import os, sys, csv, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from receivers import *

SEEDS = SEEDS_ALL
POINTS = {"ted": [0.0, 10.0], "woz": [0.0, 10.0]}
NDR = {"ted": int(os.environ.get("E9_TED_DRAWS", 64)), "woz": int(os.environ.get("E9_WOZ_DRAWS", 128))}
SCHEMES = ["RCA", "MemF", "Genie"]
E0, DB, NB = -30.0, 2.5, 24                     # bins [-30, -27.5), ..., [27.5, 30)


@torch.no_grad()
def outcomes_ted(evs, s, r, a, v, pre):
    ev = evs[s]; tb = ev.tb
    c = ev._prep(r, a, v, ev.W, SCHEMES)
    ref = c["ML"]
    out = {}
    for k in SCHEMES:
        key, kind = ev.NET[k]
        j = ev.detect_with(c["LL"], ("net", key, ev.ctx_u(key, c[("tok", kind)], ev.W)))
        out[k] = (ref == tb.true_id, j == tb.true_id, j != ref)
    return out


@torch.no_grad()
def prep_woz(evs, r, a, v):
    """per-sentence decisions of every seed and the seed-independent past tokens"""
    cur = obs_features(r, a, v, evs[0].tb.lam)
    ps = {s: evs[s].run("ps", cur, cur, 0).argmax(-1) for s in SEEDS}
    toks = {kind: evs[0].tokens(kind, r, a, v) for kind in {evs[0].NET[k][1] for k in SCHEMES}}
    return cur, ps, toks


@torch.no_grad()
def outcomes_woz(evs, s, r, a, v, pre):
    ev = evs[s]; cur, ps, toks = pre
    out = {}
    for k in SCHEMES:
        key, kind = ev.NET[k]
        full = ev.run(key, cur, toks[kind], ev.W).argmax(-1)
        out[k] = (ps[s] == ev.lab, full == ev.lab, full != ps[s])
    alt = ps[(s + 1) % len(SEEDS)]
    out["PS-alt"] = (ps[s] == ev.lab, alt == ev.lab, alt != ps[s])
    return out


rows = []
for corpus in ["ted", "woz"]:
    tb = TestBed(corpus)
    if corpus == "ted":
        evs = {s: SentenceEval(tb, s, keys=("kb", "norel", "clean")) for s in SEEDS}
        mask, outcomes = tb.pos >= CFG["Wmax"], outcomes_ted
    else:
        evs = {s: IntentEval(tb, s, keys=("ps", "kbr", "lmn", "clean")) for s in SEEDS}
        mask, outcomes = tb.pos >= 1, outcomes_woz
    for snr in POINTS[corpus]:
        acc = {}
        for dr in range(301, 301 + NDR[corpus]):
            r, a, v = tb.channel(1, snr, seed=dr + int(10 * snr) * 7)
            g = 20 * torch.log10(a[:, 0] / tb.basis.beta + 1e-12) + snr
            b = torch.floor((g - E0) / DB).long()
            m = mask & (b >= 0) & (b < NB)
            bb = b[m]
            cnt = lambda x: torch.bincount(bb[x[m]], minlength=NB).cpu().numpy()
            pre = prep_woz(evs, r, a, v) if corpus == "woz" else None
            for s in SEEDS:
                for k, (okr, okc, ch) in outcomes(evs, s, r, a, v, pre).items():
                    A = acc.setdefault((k, s), np.zeros((6, NB), dtype=np.int64))
                    A[0] += torch.bincount(bb, minlength=NB).cpu().numpy()
                    A[1] += cnt(ch); A[2] += cnt(~okr & okc); A[3] += cnt(okr & ~okc)
                    A[4] += cnt(~okr); A[5] += cnt(~okc)
        line = f"{corpus} snr={snr:5.1f}"
        for (k, s), A in sorted(acc.items()):
            for i in range(NB):
                if A[0, i]:
                    rows.append([corpus, snr, k, s, E0 + DB * (i + 0.5)] + [int(x) for x in A[:, i]])
            if s == 0:
                t = A.sum(1)
                line += (f" | {k} changed {t[1] / t[0]:.4f} corrected {t[2] / t[0]:.4f}"
                         f" introduced {t[3] / t[0]:.4f} err {t[4] / t[0]:.4f}->{t[5] / t[0]:.4f}")
        print(line, flush=True)
out = os.path.join(DATA, "e9_override.csv")
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["corpus", "snr_db", "scheme", "seed", "snr_bin_db", "n", "changed", "corrected",
                "introduced", "err_noctx", "err_ctx"])
    w.writerows(rows)
print("wrote", out)
