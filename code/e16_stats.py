"""Statistics of E16 (coded index link on talks), CPU only.

For every point of data/e16_turns.npz: the error rate of every scheme (mean over the five
training seeds), the ratio of every context scheme to per-sentence ML decoding and the
ratio RCA/DF, each with a 95% interval from resampling whole talk streams (blocks of 32
sentences, B = 2000, rng seed 0) on the seed-averaged errors, and the smallest and largest
per-seed ratio. It also prints the SNR saved at fixed error rates, interpolated in
log error between grid points.
usage: python e16_stats.py      writes data/e16_stats.csv
"""
import os, sys, csv, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import CACHE, DATA, TED_STREAM_LEN

B = 2000
ND = int(os.environ.get("E16_DRAWS", 8))          # channel draws per point (exp16_coded.py)
z = np.load(os.path.join(CACHE, "ted_test.npz"), allow_pickle=True)
sid = z["sid"]
_, did = np.unique(sid, return_inverse=True); nd = did.max() + 1
rng = np.random.default_rng(0)
Wb = np.stack([np.bincount(rng.integers(0, nd, nd), minlength=nd) for _ in range(B)]).astype(float)

T = np.load(os.path.join(DATA, "e16_turns.npz"))
keys = [k.split("|") for k in T.files]
pts = sorted({(int(k[0]), float(k[1])) for k in keys})
SCH = ["ML", "DF", "RCA-NR", "RCA", "Genie"]
rows, rate = [], {}


def per_stream(x):
    return np.bincount(did, weights=x, minlength=nd)


for L, snr in pts:
    seeds = sorted({k[3] for k in keys if int(k[0]) == L and float(k[1]) == snr})
    E = {k: np.stack([T[f"{L}|{snr}|{k}|{s}"].astype(float) for s in seeds]) for k in SCH}
    S = {k: per_stream(E[k].mean(0)) for k in SCH}
    for k in SCH:
        rate[(L, snr, k)] = E[k].mean() / ND
    for k, ref in [(k, "ML") for k in SCH[1:]] + [("RCA", "DF")]:
        num, den = S[k].sum(), S[ref].sum()
        if den == 0:
            continue
        bs = (Wb @ S[k]) / np.maximum(Wb @ S[ref], 1e-12)
        ps = [E[k][i].sum() / max(E[ref][i].sum(), 1e-12) for i in range(len(seeds))]
        rows.append([L, snr, k, ref, num / den, np.quantile(bs, 0.025), np.quantile(bs, 0.975),
                     min(ps), max(ps), rate[(L, snr, ref)], E[ref].sum() / len(seeds)])
with open(os.path.join(DATA, "e16_stats.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["L", "snr_db", "scheme", "ref", "ratio", "lo", "hi", "seed_min", "seed_max", "ref_rate", "ref_errors"])
    w.writerows(rows)
for r in rows:
    print(f"L={r[0]} {r[1]:6.1f} dB {r[2]:7s}/{r[3]:3s} {r[4]:.3f} [{r[5]:.3f},{r[6]:.3f}] seeds {r[7]:.3f}-{r[8]:.3f}"
          f"  ref {r[9]:.2e} ({r[10]:.0f} err)")


def snr_at(L, k, t):
    xs = sorted(s for (l, s, kk) in rate if l == L and kk == k)
    y = [rate[(L, x, k)] for x in xs]
    for i in range(len(xs) - 1):
        if y[i] >= t > y[i + 1] > 0:
            a = (np.log(y[i]) - np.log(t)) / (np.log(y[i]) - np.log(y[i + 1]))
            return xs[i] + a * (xs[i + 1] - xs[i])
    return None


for L in (1, 8, 0):
    for t in (0.3, 0.1, 0.03, 0.01, 0.003, 0.001):
        ml = snr_at(L, "ML", t)
        if ml is None:
            continue
        print("gain dB", L, t, {k: None if snr_at(L, k, t) is None else round(ml - snr_at(L, k, t), 3) for k in SCH[1:]})
