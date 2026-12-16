"""E0: discourse statistics of the sentence streams.

Writes data/e0_lagcorr.csv : corpus, lag, rho_bar (variance-weighted lag
correlation), rho_top16 (mean over the 16 leading PCA coordinates), diag_frac
(fraction of lag-k cross-covariance energy on the diagonal of the PCA basis),
and data/e0_corpus.csv : corpus, split, sentences, streams, mean stream length,
unique texts, and for MultiWOZ the fraction of turns whose intent equals that of
the previous turn of the same dialogue.
"""
import os, sys, csv, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *

KMAX = 16
rows, crow = [], []
for corpus in ["ted", "woz"]:
    emb, sid, _ = load_split(corpus, "train")
    basis = Basis(emb)
    for split in ["train", "val", "test"]:
        e, sd, tx = load_split(corpus, split)
        keep = float("nan")
        if corpus == "woz":
            lab = np.load(os.path.join(CACHE, f"woz_{split}.npz"), allow_pickle=True)["lab"]
            same = sd[1:] == sd[:-1]
            keep = float((lab[1:][same] == lab[:-1][same]).mean())
        crow.append([corpus, split, len(e), len(np.unique(sd)), len(e) / len(np.unique(sd)),
                     len(np.unique(tx.astype(str))), keep])
    rng = np.random.default_rng(0)
    variants = [(corpus, sid), (corpus + "_shuffled", sid, rng.permutation(len(emb)))]
    for v in variants:
        name = v[0]
        e = emb if len(v) == 2 else emb[v[2]]
        s = basis.fwd(torch.tensor(e, dtype=torch.float64))
        lam = basis.lam
        rho = lag_corr(s, sid, KMAX)            # [K+1, d]
        for k in range(KMAX + 1):
            if k == 0:
                df = 1.0
            else:
                same = torch.as_tensor(sid[k:] == sid[:-k])
                Ck = (s[k:][same].T @ s[:-k][same]) / same.sum()
                df = float((torch.diagonal(Ck) ** 2).sum() / (Ck ** 2).sum())
            rows.append([name, k, float((lam * rho[k]).sum() / lam.sum()),
                         float(rho[k][:16].mean()), df])
        print(name, "rho_bar lag1..4:", [round(r[2], 3) for r in rows[-KMAX:][:4]],
              "diag_frac lag1:", round(rows[-KMAX][4], 3))

os.makedirs(DATA, exist_ok=True)
with open(os.path.join(DATA, "e0_lagcorr.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["corpus", "lag", "rho_bar", "rho_top16", "diag_frac"]); w.writerows(rows)
with open(os.path.join(DATA, "e0_corpus.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["corpus", "split", "sentences", "streams", "mean_len", "unique_texts",
                                   "intent_kept"]); w.writerows(crow)
for r in crow: print(r)
