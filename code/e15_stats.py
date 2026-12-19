"""Paired dialogue bootstrap for the E15 dialogue results (CPU only).

For every point of data/e15_turns_<part>.npz and every conventional scheme X, the
error ratio RCA/X is computed on all turns, on turns that switch the previous intent
and on turns that keep it. The errors are averaged over the five training seeds per
turn, whole dialogues are resampled with replacement (B = 2000, rng seed 0), and the
2.5% and 97.5% quantiles of the resampled ratio form the interval. "best" is the
conventional scheme with the lowest pooled error at that point and subset, "bestFQ" the
best of the fixed-query schemes (HMM-K, DF-K, MemF-K, MemF) and "bestQ" the better of the
current-query schemes MemF-Q and DF-Q.
usage: python e15_stats.py a i s     writes data/e15_boot_<part>.csv
"""
import os, sys, csv, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import CACHE, DATA

B = 2000
CONV = ["RCA-Q0", "HMM-K", "DF-K", "MemF-K", "MemF", "MemF-Q", "DF-Q"]
# dialogue ids and intent labels of the test turns: from the cache, or from the shipped
# data/woz_test_dialogues.npz (sid, lab only), so the bootstrap reruns without the corpus
_f = os.path.join(CACHE, "woz_test.npz")
z = np.load(_f if os.path.exists(_f) else os.path.join(DATA, "woz_test_dialogues.npz"), allow_pickle=True)
sid, lab = z["sid"], z["lab"]
_, did = np.unique(sid, return_inverse=True); nd = did.max() + 1
pos = np.zeros(len(sid), int)
for i in range(1, len(sid)):
    pos[i] = pos[i - 1] + 1 if sid[i] == sid[i - 1] else 0
prev = np.r_[lab[:1], lab[:-1]]
SUB = {"all": np.ones(len(sid), bool), "switch": (pos >= 1) & (lab != prev), "same": (pos >= 1) & (lab == prev)}
rng = np.random.default_rng(0)
W = np.stack([np.bincount(rng.integers(0, nd, nd), minlength=nd) for _ in range(B)]).astype(float)   # [B, nd]

for part in sys.argv[1:] or ["a"]:
    T = np.load(os.path.join(DATA, f"e15_turns_{part}.npz"))
    keys = [k.split("|") for k in T.files]
    pts = sorted({tuple(k[:-2]) for k in keys}, key=lambda p: tuple(float(u) for u in p))
    rows = []
    for p in pts:
        pre = "|".join(p)
        sch = sorted({k[-2] for k in keys if tuple(k[:-2]) == p})
        seeds = sorted({k[-1] for k in keys if tuple(k[:-2]) == p})
        E = {k: np.stack([T[f"{pre}|{k}|{s}"].astype(float) for s in seeds]) for k in sch}   # [S, n]
        prop = "RCA-Q"
        conv = [k for k in CONV if k in E]
        for sub, m in SUB.items():
            mean = {k: E[k][:, m].mean() for k in sch}
            grp = {"best": conv, "bestFQ": [k for k in ("HMM-K", "DF-K", "MemF-K", "MemF") if k in E],
                   "bestQ": [k for k in ("MemF-Q", "DF-Q") if k in E]}
            pick = {g: min(ks, key=lambda k: mean[k]) for g, ks in grp.items() if ks}
            for other in conv + list(pick) + [k for k in ("RCA-QN", "RCA-K") if k in E]:   # ablations, not in any group
                o = pick.get(other, other)
                dR = np.bincount(did[m], E[prop][:, m].mean(0), minlength=nd)
                dX = np.bincount(did[m], E[o][:, m].mean(0), minlength=nd)
                ratio = dR.sum() / dX.sum()
                bs = (W @ dR) / (W @ dX)
                seed_r = E[prop][:, m].sum(1) / E[o][:, m].sum(1)
                rows.append(list(p) + [sub, other, o, round(ratio, 4), round(np.quantile(bs, 0.025), 4),
                                       round(np.quantile(bs, 0.975), 4), round((bs >= 1).mean(), 4),
                                       round(seed_r.min(), 4), round(seed_r.max(), 4), int((seed_r < 1).sum()),
                                       round(mean[prop], 4), round(mean[o], 4), int(m.sum())])
    nk = len(pts[0])
    hdr = (["L", "snr_db"] if nk == 2 else ["L", "snr_db", "shadow_db"]) + \
          ["subset", "other", "scheme_used", "ratio", "lo", "hi", "p_ge1", "seed_min", "seed_max", "seeds_below1",
           "rate_rca", "rate_other", "n_turns"]
    with open(os.path.join(DATA, f"e15_boot_{part}.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
    print("wrote", f"e15_boot_{part}.csv", flush=True)
