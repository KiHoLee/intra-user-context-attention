"""E6: what the context attention attends to.

Last-layer attention of the query token over [query, null, past sentences],
averaged over heads, for the proposed RCA and for memory fusion, flat fading,
independent slots, average SNR 0 dB (WOZ) and 10 dB (TED), training seed 0, trained window W.
  e6_attn_null.csv   : mean null weight of RCA and RCA-MIX, dialogue streams in order and shuffled
  e6_attn_rel.csv    : mean attention on a past sentence versus that sentence's
                       realized SNR (bins of 2.5 dB), for RCA and MemF
  e6_attn_switch.csv : WOZ, mean attention on the null token and on the most
                       recent past turn, split by whether the intent of the
                       current turn differs from that of the previous turn
"""
import os, sys, csv, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from receivers import *

rows, srows = [], []
bins = np.arange(-30, 20.1, 2.5)
for corpus, snr in [("woz", 0.0), ("ted", 10.0)]:
    tb = TestBed(corpus); lam = tb.lam
    ev = IntentEval(tb, 0) if corpus == "woz" else SentenceEval(tb, 0)
    W = ev.W
    nets = {k: ev.NET[k] for k in (["RCA", "MemF", "MemF-ZF", "RCA-MIX"] if corpus == "woz" else ["RCA", "MemF", "MemF-ZF"])}
    acc = {}
    for dr in range(41, 297):                   # 256 draws (smooth sparse low-SNR bins)
        r, a, v = tb.channel(1, snr, seed=dr)
        # realized per-sentence SNR in dB: |H_hat|^2 * SNR (flat fading, one gain per slot)
        g_db = 10 * torch.log10((a[:, 0] / tb.basis.beta) ** 2 + 1e-12) + snr
        gw, _ = tb.windowed(g_db, W)
        for name, (key, kind) in nets.items():
            net = ev.nets[key][0]
            shat, rel = ev.tokens(kind, r, a, v)
            sw, valid = tb.windowed(shat, W); rw, _ = tb.windowed(rel, W)
            att = torch.cat([net.attention(sw[i:i+4096, 1:], rw[i:i+4096, 1:], valid[i:i+4096, 1:])
                             for i in range(0, tb.n, 4096)])         # [n, 2 + W]
            past_w = att[:, 2:]                                       # weights on lag 1..W
            vmask = valid[:, 1:]
            # normalize by the number of available past sentences: 1 = uniform share
            nav = vmask.sum(1, keepdim=True).clamp_min(1)
            rel_w = past_w / past_w.sum(1, keepdim=True).clamp_min(1e-12) * nav
            gg = gw[:, 1:]
            for b0 in bins:
                sel = vmask & (gg >= b0) & (gg < b0 + 2.5)
                if sel.any():                    # running sum and count per bin
                    sm, ct = acc.get((name, b0), (0.0, 0))
                    acc[(name, b0)] = (sm + rel_w[sel].double().sum().item(), ct + int(sel.sum()))
            if corpus == "woz":
                lab = ev.lab
                prev = torch.cat([lab[:1], lab[:-1]])
                has = vmask[:, 0]
                sw_ = has & (lab != prev); st_ = has & (lab == prev)
                for tag, sel in [("switch", sw_), ("same", st_)]:
                    srows.append([name, dr, tag, att[sel, 1].mean().item(), (past_w[sel, 0] / past_w[sel].sum(1)).mean().item(), int(sel.sum())])
    for (name, b0), (sm, ct) in sorted(acc.items()):
        rows.append([corpus, name, b0 + 1.25, sm / ct, ct])
    print(corpus, "done", flush=True)
# null weight of RCA and RCA-MIX on the dialogue test streams in order and shuffled
nrows = []
for shuf in (False, True):
    tb = TestBed("woz", shuffle=shuf); ev = IntentEval(tb, 0, shuffle=shuf)
    for name in ("RCA", "RCA-MIX"):
        key, kind = ev.NET[name]; net = ev.nets[key][0]
        nw = []
        for dr in range(41, 57):
            r, a, v = tb.channel(1, 0.0, seed=dr)
            shat, rel = ev.tokens(kind, r, a, v)
            sw, valid = tb.windowed(shat, ev.W); rw, _ = tb.windowed(rel, ev.W)
            att = torch.cat([net.attention(sw[i:i+4096, 1:], rw[i:i+4096, 1:], valid[i:i+4096, 1:])
                             for i in range(0, tb.n, 4096)])
            has = valid[:, 1]
            nw.append(att[has, 1])
        x = torch.cat(nw)
        nrows.append(["shuffled" if shuf else "ordered", name, x.mean().item(), x.numel()])
        print("null weight", nrows[-1], flush=True)
with open(os.path.join(DATA, "e6_attn_null.csv"), "w", newline="") as fo:
    w = csv.writer(fo); w.writerow(["streams", "scheme", "null_weight", "count"]); w.writerows(nrows)
with open(os.path.join(DATA, "e6_attn_rel.csv"), "w", newline="") as fo:
    w = csv.writer(fo); w.writerow(["corpus", "scheme", "snr_bin_db", "rel_weight", "count"]); w.writerows(rows)
with open(os.path.join(DATA, "e6_attn_switch.csv"), "w", newline="") as fo:
    w = csv.writer(fo); w.writerow(["scheme", "draw", "case", "null_weight", "lag1_share", "count"]); w.writerows(srows)
for r in rows: print(r)
for r in srows: print(r)
