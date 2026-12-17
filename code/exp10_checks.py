"""E10: checks requested in review.

usage: python exp10_checks.py <task>
  lin_beta   scale of the linear context term, chosen on the TED validation split
  hmm_beta   likelihood scale of the HMM filter, chosen on the MultiWOZ validation split
  matched    per-sentence ML with the matched likelihood, whose noise variance
             depends on the candidate through the channel-estimation error,
             against the average-variance likelihood of the paper (TED)
  awgn       every receiver over a channel without fading (same networks)
  margin     context margin Delta = kappa(true) - kappa(ML decision) on the ML
             error events (TED), and the error ratio that Proposition 1 predicts
             from its distribution, against the measured ratio
  openkb     TED with the soft decisions of the earlier sentences taken over a
             knowledge base of training sentences that excludes the test sentences:
             RCA-OW feeds closed-world soft decisions to the RCA network, RCA-OWR feeds
             Gaussian-mixture soft decisions to the network trained on them (kbr)
Each task writes data/e10_<task>.csv.
"""
import os, sys, csv, math, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from receivers import *

task = sys.argv[1]
SEEDS = SEEDS_ALL
torch.set_grad_enabled(False)                    # evaluation only (no stored autograd graphs)
rows = []


def ted_err(tb, j):
    return (tb.cand_id[j] != tb.true_id).float()


def draw_seed(dr, L, snr):
    return dr + int(10 * snr) * 7 + L * 1000


if task == "lin_beta":
    tb = TestBed("ted", split="val")
    ev = SentenceEval(tb, 0, keys=())
    mask = tb.pos >= CFG["Wmax"]
    betas = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    for L, snr in [(1, -5.0), (1, 0.0), (1, 5.0), (1, 10.0), (1, 20.0), (8, -5.0), (8, 0.0)]:
        nd = {20.0: 24, 10.0: 8}.get(snr, 4)
        acc = {}
        for dr in range(201, 201 + nd):
            r, a, v = tb.channel(L, snr, seed=draw_seed(dr, L, snr))
            c = ev._prep(r, a, v, ev.W, ["LinCtx"])
            acc.setdefault("ML", []).append(ted_err(tb, c["ML"])[mask])
            for b in betas:
                SentenceEval.BETA_LIN = b
                acc.setdefault(b, []).append(ted_err(tb, ev.detect_with(c["LL"], ("lin",) + tuple(c["lin"])))[mask])
        e0 = torch.cat(acc["ML"]).mean().item()
        for k, lst in acc.items():
            x = torch.cat(lst)
            rows.append([L, snr, "ML" if k == "ML" else f"LinCtx_b{k}", x.sum().item(), x.mean().item(), x.numel()])
        print(L, snr, "ML", round(e0, 5), {b: round(torch.cat(acc[b]).mean().item() / e0, 4) for b in betas}, flush=True)
    hdr = ["L", "snr_db", "scheme", "errors", "rate", "n"]

elif task == "hmm_beta":
    tb = TestBed("woz", split="val")
    betas = [float(x) for x in os.environ.get("HMM_BETAS", "0.2,0.3,0.5,0.7,1.0,1.5,2.0,3.0").split(",")]
    evs = {s: IntentEval(tb, s, keys=("ps",), split="val") for s in SEEDS}
    for L, snr in [(1, -5.0), (1, 0.0), (1, 5.0), (1, 10.0), (1, 20.0), (8, -5.0), (8, 0.0), (8, 10.0)]:
        acc = {}
        for dr in [201, 202, 203, 204]:
            r, a, v = tb.channel(L, snr, seed=draw_seed(dr, L, snr))
            cur = obs_features(r, a, v, tb.lam)
            for s in SEEDS:
                ev = evs[s]
                lp = ev.run("ps", cur, cur, 0)
                acc.setdefault(("PS", s), []).append((lp.argmax(-1) != ev.lab).float())
                for b in betas:
                    IntentEval.BETA_HMM = b
                    acc.setdefault((f"HMM_b{b}", s), []).append((ev.hmm(lp).argmax(-1) != ev.lab).float())
        line = f"L={L} snr={snr}"
        for (k, s), lst in sorted(acc.items()):
            x = torch.cat(lst)
            rows.append([L, snr, k, s, x.sum().item(), x.mean().item(), x.numel()])
        for k in ["PS"] + [f"HMM_b{b}" for b in betas]:
            line += f" | {k} {np.mean([torch.cat(acc[(k, s)]).mean().item() for s in SEEDS]):.4f}"
        print(line, flush=True)
    hdr = ["L", "snr_db", "scheme", "seed", "errors", "rate", "n"]

elif task == "matched":
    tb = TestBed("ted")
    mask = tb.pos >= CFG["Wmax"]
    beta, lam, cs = tb.basis.beta, tb.lam, tb.cand_s
    zc2 = (beta ** 2) * (cs[:, 0::2] ** 2 + cs[:, 1::2] ** 2)          # |z_c|^2 per symbol [C, d/2]
    for L, snr in [(1, 0.0), (1, 10.0), (8, -5.0)]:
        for gp in [0.0, 6.0, 20.0]:
            sig2 = 10 ** (-snr / 10); sigp2 = sig2 / 10 ** (gp / 10); sige2 = sigp2 / (1 + sigp2)
            vc = ((sig2 + sige2 * zc2) / 2).repeat_interleave(2, dim=-1)  # [C, d]
            ivc = 1.0 / vc
            lv = 0.5 * torch.log(vc).sum(-1)
            acc = {}
            nd = {(1, 10.0): 16}.get((L, snr), 4)
            for dr in range(301, 301 + nd):
                r, a, v = tb.channel(L, snr, Gp_db=gp, seed=dr * 10 + int(gp))
                jm, jx = [], []
                for i in range(0, tb.n, 2048):
                    sl = slice(i, i + 2048)
                    ll = (a[sl] * r[sl] / v[sl]) @ cs.T - 0.5 * (a[sl] ** 2 / v[sl]) @ (cs ** 2).T
                    jm.append(ll.argmax(-1))
                    llx = (-0.5 * (r[sl] ** 2) @ ivc.T + (a[sl] * r[sl]) @ (cs * ivc).T
                           - 0.5 * (a[sl] ** 2) @ (cs ** 2 * ivc).T - lv)
                    jx.append(llx.argmax(-1))
                acc.setdefault("ML", []).append(ted_err(tb, torch.cat(jm))[mask])
                acc.setdefault("ML-matched", []).append(ted_err(tb, torch.cat(jx))[mask])
            for k, lst in acc.items():
                x = torch.cat(lst)
                rows.append([L, snr, gp, k, x.sum().item(), x.mean().item(), x.numel()])
            print(L, snr, gp, {k: round(torch.cat(l).mean().item(), 5) for k, l in acc.items()}, flush=True)
    hdr = ["L", "snr_db", "Gp_db", "scheme", "errors", "rate", "n"]

elif task == "awgn_probe":
    for corpus, snrs in [("ted", [-12.5, -10.0, -7.5, -5.0, -2.5, 0.0]), ("woz", [-15.0, -10.0, -5.0, 0.0, 5.0])]:
        tb = TestBed(corpus)
        for snr in snrs:
            r, a, v = tb.channel(0, snr, seed=draw_seed(11, 0, snr))
            if corpus == "ted":
                ev = SentenceEval(tb, 0, keys=())
                c = ev._prep(r, a, v, ev.W, [])
                e = ted_err(tb, c["ML"])[tb.pos >= CFG["Wmax"]].mean().item()
            else:
                e = float("nan")
            print(corpus, snr, round(e, 5), flush=True)
    sys.exit(0)

elif task == "awgn":
    # every scheme over a channel without fading; the networks are those of the fading experiments
    for corpus in ["ted", "woz"]:
        tb = TestBed(corpus)
        if corpus == "ted":
            grid = [float(x) for x in os.environ.get("AWGN_TED", "-10,-9,-8,-7,-6,-5").split(",")]
            evs = {s: SentenceEval(tb, s) for s in SEEDS}; mask = tb.pos >= CFG["Wmax"]
            sch = ["ML", "LinCtx", "DF", "MemF", "RCA", "Genie"]
            ndt = {-5.0: 32, -6.0: 8, -7.0: 4}
        else:
            grid = [float(x) for x in os.environ.get("AWGN_WOZ", "-15,-10,-5,0,5,10,20").split(",")]
            evs = {s: IntentEval(tb, s) for s in SEEDS}; mask = torch.ones(tb.n, dtype=torch.bool, device=DEVICE)
            sch = ["PS", "HMM", "DF", "MemF", "RCA", "Genie"]
            ndt = {}
        for snr in grid:
            acc = {}
            for dr in range(11, 11 + ndt.get(snr, 2 if corpus == "ted" else 4)):
                r, a, v = tb.channel(0, snr, seed=draw_seed(dr, 0, snr))
                for s in SEEDS:
                    for k, e in evs[s].all_schemes(r, a, v, schemes=sch).items():
                        if not k.endswith("_cos"): acc.setdefault((k, s), []).append(e[mask])
            line = f"{corpus} awgn snr={snr}"
            for (k, s), lst in sorted(acc.items()):
                x = torch.cat(lst)
                rows.append([corpus, k, s, snr, x.sum().item(), x.mean().item(), x.numel()])
            for k in sch:
                line += f" | {k} {np.mean([torch.cat(acc[(k, s)]).mean().item() for s in SEEDS]):.4f}"
            print(line, flush=True)
    hdr = ["corpus", "scheme", "seed", "snr_db", "errors", "rate", "n"]

elif task == "margin":
    # Delta on the ML error events and the predicted ratio E[c(Delta)]:
    # Rayleigh flat fading, c_1(Delta) = exp(-Delta) (Delta >= 0), 1 + |Delta| (Delta < 0);
    # no fading, c(Delta) = exp(-Delta / 2) at high SNR
    tb = TestBed("ted"); mask = tb.pos >= CFG["Wmax"]
    evs = {s: SentenceEval(tb, s, keys=("kb", "norel")) for s in SEEDS}
    pts = [(1, 5.0, 24), (1, 10.0, 48), (1, 15.0, 96), (1, 20.0, 160), (0, -8.0, 4), (0, -7.0, 8), (0, -6.0, 24)]
    for L, snr, nd in pts:
        D = {k: [] for k in ("RCA", "MemF")}; E = {}
        for dr in range(11, 11 + nd):
            r, a, v = tb.channel(L, snr, seed=draw_seed(dr, L, snr))
            # likelihoods, ML decisions and past tokens do not depend on the training seed
            c = evs[SEEDS[0]]._prep(r, a, v, evs[SEEDS[0]].W, ["RCA", "MemF"])
            ml = c["ML"]
            wrong = (ml != tb.true_id) & mask
            for s in SEEDS:
                ev = evs[s]
                E.setdefault("ML", []).append(wrong[mask].float())
                for k in ("RCA", "MemF"):
                    key, kind = ev.NET[k]
                    u = ev.ctx_u(key, c[("tok", kind)], ev.W)
                    idx = torch.nonzero(wrong).squeeze(1)
                    sc = ev.nets[key][0].score(u[idx], ev.g[key])       # kappa for every candidate
                    D[k].append((sc.gather(1, tb.true_id[idx].view(-1, 1)) - sc.gather(1, ml[idx].view(-1, 1))).squeeze(1))
                    j = ev.detect_with(c["LL"], ("net", key, u))
                    E.setdefault(k, []).append(ted_err(tb, j)[mask])
            del c; torch.cuda.empty_cache()
        e0 = torch.cat(E["ML"]).mean().item()
        for k in ("RCA", "MemF"):
            d = torch.cat(D[k]).double()
            pred_r = torch.where(d >= 0, torch.exp(-d), 1 + d.abs()).mean().item()
            pred_a = torch.exp(-d / 2).mean().item()
            meas = torch.cat(E[k]).mean().item() / e0
            q = [torch.quantile(d.float(), x).item() for x in (0.1, 0.5, 0.9)]
            rows.append([L, snr, k, e0, meas, pred_r, pred_a, d.mean().item(), (d > 0).double().mean().item(),
                         q[0], q[1], q[2], d.numel()])
            print(L, snr, k, f"ML {e0:.5f} measured {meas:.4f} pred_rayleigh {pred_r:.4f} pred_awgn {pred_a:.4f}"
                  f" mean_delta {d.mean().item():.3f} q10/50/90 {q[0]:.2f}/{q[1]:.2f}/{q[2]:.2f} n {d.numel()}", flush=True)
    hdr = ["L", "snr_db", "scheme", "ml_err", "measured_ratio", "pred_ratio_rayleigh", "pred_ratio_awgn",
           "mean_delta", "share_positive", "q10", "q50", "q90", "n_events"]

elif task == "openkb":
    tb = TestBed("ted"); mask = tb.pos >= CFG["Wmax"]; lam = tb.lam
    emb, sid, txt = load_split("ted", "train")
    test_txt = set(np.unique(load_split("ted", "test")[2].astype(str)).tolist())
    u, first = np.unique(txt.astype(str), return_index=True)
    keep = np.array([t not in test_txt for t in u])
    first = first[keep]
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(first), size=min(len(first), tb.cand_s.shape[0]), replace=False))
    pool_ow = tb.basis.fwd(torch.tensor(emb[first[pick]], device=DEVICE))
    print("open knowledge base", pool_ow.shape[0], "training sentences; overlap removed", int((~keep).sum()), flush=True)
    rv_ow = kb_residual_var(pool_ow)
    print("open-world residual variance share", (rv_ow.sum() / tb.lam.sum()).item(), flush=True)
    evs = {s: SentenceEval(tb, s, keys=("kb", "norel", "clean", "kbr")) for s in SEEDS}
    for L, snr, nd in [(1, -5.0, 2), (1, 0.0, 4), (1, 10.0, 24), (8, -7.5, 2), (8, -5.0, 4), (8, -2.5, 8)]:
        acc = {}
        for dr in range(11, 11 + nd):
            r, a, v = tb.channel(L, snr, seed=draw_seed(dr, L, snr))
            tok_ow = past_tokens("kb", r, a, v, lam, pool_ow)
            tok_owr = past_tokens("kbr", r, a, v, lam, pool_ow, res_var=rv_ow)
            for s in SEEDS:
                ev = evs[s]
                res = ev.all_schemes(r, a, v, schemes=["ML", "RCA", "MemF", "Genie"])
                for k in ("ML", "RCA", "MemF", "Genie"):
                    acc.setdefault((k, s), []).append(res[k][mask])
                c = ev._prep(r, a, v, ev.W, ["RCA"])
                j = ev.detect_with(c["LL"], ("net", "kb", ev.ctx_u("kb", tok_ow, ev.W)))
                acc.setdefault(("RCA-OW", s), []).append(ted_err(tb, j)[mask])
                j = ev.detect_with(c["LL"], ("net", "kbr", ev.ctx_u("kbr", tok_owr, ev.W)))
                acc.setdefault(("RCA-OWR", s), []).append(ted_err(tb, j)[mask])
        line = f"L={L} snr={snr}"
        for (k, s), lst in sorted(acc.items()):
            x = torch.cat(lst)
            rows.append([L, snr, k, s, x.sum().item(), x.mean().item(), x.numel()])
        e0 = np.mean([torch.cat(acc[("ML", s)]).mean().item() for s in SEEDS])
        for k in ("RCA", "RCA-OW", "RCA-OWR", "MemF", "Genie"):
            line += f" | {k} {np.mean([torch.cat(acc[(k, s)]).mean().item() for s in SEEDS]) / e0:.4f}"
        print(line, f"| ML {e0:.4f}", flush=True)
    hdr = ["L", "snr_db", "scheme", "seed", "errors", "rate", "n"]

with open(os.path.join(DATA, f"e10_{task}.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
print("wrote", f"e10_{task}.csv")
