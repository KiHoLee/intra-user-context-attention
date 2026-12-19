"""E17 statistics: hierarchical bootstrap over training seeds and test dialogues (CPU only).

Round-3 review (R3 M3): the paired dialogue bootstrap of e15_stats.py averages the errors over
the five training seeds before it resamples dialogues, so its intervals leave out the training
variance. Here every replicate (B = 2000, rng seed 0) resamples the test dialogues with
replacement (shared by both schemes, since they see the same channel draws) and, independently
for each scheme, its five training seeds with replacement. The 2.5% and 97.5% quantiles of the
replicated error ratio RCA/X form the interval.
Inputs: data/e15_turns_<part>.npz and data/e17_turns_<part>.npz (EF, and RCA-Q again as a
pairing check, which must equal the E15 errors turn by turn).
Comparisons: X in {each conventional scheme, EF, bestFQ, bestQ}, bestFQ = lowest pooled error
among the fixed-query schemes HMM-K, DF-K, MemF-K, MemF, RCA-K (RCA-FQ), bestQ = better of
MemF-Q and DF-Q; also EF/RCA-Q0 (early fusion against per-sentence reception).
Part s (per-slot shadowing, networks trained under it) has no EF run and uses e15_turns_s.npz alone.
usage: python e17_stats.py a i s    writes data/e17_hboot_<part>.csv
"""
import os, sys, csv, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import CACHE, DATA

B = 2000
FQ = ["HMM-K", "DF-K", "MemF-K", "MemF", "RCA-K"]
Q = ["MemF-Q", "DF-Q"]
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
WD = np.stack([np.bincount(rng.integers(0, nd, nd), minlength=nd) for _ in range(B)]).astype(float)   # [B, nd]

for part in sys.argv[1:] or ["a"]:
    T5 = np.load(os.path.join(DATA, f"e15_turns_{part}.npz"))
    f7 = os.path.join(DATA, f"e17_turns_{part}.npz")      # part s (shadowing) has no EF run
    T7 = np.load(f7) if os.path.exists(f7) else None
    k5 = [k.split("|") for k in T5.files]
    pts = sorted({tuple(k[:-2]) for k in k5}, key=lambda p: tuple(float(u) for u in p))
    rows, mism = [], 0
    for p in pts:
        pre = "|".join(p)
        seeds = sorted({k[-1] for k in k5 if tuple(k[:-2]) == p})
        E = {}
        for k in sorted({k[-2] for k in k5 if tuple(k[:-2]) == p}):
            E[k] = np.stack([T5[f"{pre}|{k}|{s}"].astype(float) for s in seeds])
        if T7 is not None:
            E["EF"] = np.stack([T7[f"{pre}|EF|{s}"].astype(float) for s in seeds])
            chk = np.stack([T7[f"{pre}|RCA-Q|{s}"].astype(float) for s in seeds])
            mism += int((chk != E["RCA-Q"]).sum())
        S = len(seeds)
        US = {k: np.stack([np.bincount(rng.integers(0, S, S), minlength=S) for _ in range(B)]).astype(float) / S for k in E}
        for sub, m in SUB.items():
            mean = {k: E[k][:, m].mean() for k in E}
            pick = {g: min([k for k in ks if k in E], key=lambda k: mean[k])
                    for g, ks in (("bestFQ", FQ), ("bestQ", Q)) if any(k in E for k in ks)}
            Dk = {k: np.stack([np.bincount(did[m], E[k][j, m], minlength=nd) for j in range(S)]) for k in E}   # [S, nd]
            def comp(a, b, label):
                ratio = Dk[a].sum() / Dk[b].sum()
                num = ((US[a] @ Dk[a]) * WD).sum(1); den = ((US[b] @ Dk[b]) * WD).sum(1)
                bs = num / den
                sr = E[a][:, m].sum(1) / E[b][:, m].sum(1)
                rows.append(list(p) + [sub, label, a, b, round(ratio, 4), round(np.quantile(bs, 0.025), 4),
                                       round(np.quantile(bs, 0.975), 4), round(sr.min(), 4), round(sr.max(), 4),
                                       round(mean[a], 4), round(mean[b], 4), int(m.sum())])
            for x in ["RCA-Q0", "HMM-K", "DF-K", "MemF-K", "MemF", "RCA-K", "MemF-Q", "DF-Q", "EF", "RCA-QN"]:
                if x in E: comp("RCA-Q", x, x)
            for g in pick: comp("RCA-Q", pick[g], g)
            if "EF" in E:
                comp("EF", "RCA-Q0", "EF/PS"); comp("EF", pick["bestFQ"], "EF/bestFQ")
    hdr = (["L", "snr_db"] if len(pts[0]) == 2 else ["L", "snr_db", "shadow_db"]) + ["subset", "label", "num", "den", "ratio", "lo", "hi", "seed_min", "seed_max",
           "rate_num", "rate_den", "n_turns"]
    with open(os.path.join(DATA, f"e17_hboot_{part}.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
    print("wrote", f"e17_hboot_{part}.csv", "RCA-Q pairing mismatches", mism, flush=True)
