"""E12: context attention whose query is the current sentence (RCA-Q), MultiWOZ intents.

RCA-Q builds its query token from the current turn's own token (soft decision over the
knowledge base and per-coordinate reliability, the same projection as the earlier
turns), so the attention compares the current reception with every earlier one.
RCA-QN removes the reliability vector from all tokens. RCA-Q0 keeps the current-token
query and sees no earlier turn, so it isolates what the current token adds by itself.
RCA-K, MemF-K and DF-K keep their own context path (constant query) and feed the same
current soft decision to the current path, so they receive the same current information
as RCA-Q without the current-query attention. Parts:
  a  error versus average SNR, flat and eight-tap fading, the draws of E2
  b  turns that keep or switch the intent of the previous turn, the draws of E11
  c  shuffled test streams, flat fading, the draws of E7
  d  pilot gain 0 to 20 dB at 0 dB over eight taps, the draws of E7
  e  attention (last layer, head average, seed 0) on each earlier turn versus its
     realized SNR, split by whether its intent equals the current intent; null weight
     on switching and same-intent turns, ordered and shuffled streams
usage: python exp12_query.py [a|b|c|d|e ...]   (default: all)
Writes data/e12_snr.csv, e12_switch.csv, e12_shuffle.csv, e12_pilot.csv, e12_attn.csv,
e12_null.csv.
"""
import os, sys, csv, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from receivers import *

LABELS.update({"RCA-Q": "RCA, current query", "RCA-QN": "RCA, current query, no reliability",
               "RCA-Q0": "Current query, no past", "RCA-K": "RCA, current soft decision",
               "MemF-K": "Memory fusion, current soft decision", "DF-K": "Decision feedback, current soft decision"})
SEEDS = SEEDS_ALL
KEYS = ("ps", "kbr", "lmn", "dfo", "kbrq", "kbrqn", "kbrq0", "kbrk", "lmnk", "dfok")
SCH = ["PS", "HMM", "DF", "MemF", "RCA", "RCA-Q", "RCA-QN", "RCA-Q0", "RCA-K", "MemF-K", "DF-K"]
parts = sys.argv[1:] or list("abcde")


def write(name, hdr, rows):
    with open(os.path.join(DATA, name), "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
    print("wrote", name, flush=True)


tb = TestBed("woz")
evs = {s: IntentEval(tb, s, keys=KEYS) for s in SEEDS}
ALL = torch.ones(tb.n, dtype=torch.bool, device=DEVICE)

if "a" in parts:
    rows = []
    for L in (1, 8):
        for snr in [x * 2.5 for x in range(-6, 13)]:
            acc = {}
            for dr in [11, 12, 13, 14]:
                r, a, v = tb.channel(L, snr, seed=dr + int(10 * snr) * 7 + L * 1000)
                for s in SEEDS:
                    for k, e in evs[s].all_schemes(r, a, v, schemes=SCH).items():
                        acc.setdefault((k, s), []).append(e)
            line = f"a L={L} snr={snr:5.1f}"
            for (k, s), lst in sorted(acc.items()):
                x = torch.cat(lst); rows.append([k, s, L, snr, "err", x.sum().item(), x.mean().item(), x.numel()])
            for k in SCH:
                line += f" | {k} {np.mean([torch.cat(acc[(k, s)]).mean().item() for s in SEEDS]):.4f}"
            print(line, flush=True)
    write("e12_snr.csv", ["scheme", "seed", "L", "snr_db", "metric", "value", "rate", "n"], rows)

if "b" in parts:
    lab = evs[SEEDS[0]].lab
    prev = torch.cat([lab[:1], lab[:-1]]); has = tb.pos >= 1
    groups = {"switch": has & (lab != prev), "same": has & (lab == prev)}
    rows = []
    for L, snr in [(1, -5.0), (1, 0.0), (1, 10.0), (8, -5.0), (8, 0.0), (8, 10.0)]:
        G = {}
        for dr in [11, 12, 13, 14]:
            r, a, v = tb.channel(L, snr, seed=dr + int(10 * snr) * 7 + L * 1000)
            for s in SEEDS:
                for k, e in evs[s].all_schemes(r, a, v, schemes=SCH).items():
                    for g, m in groups.items():
                        c = G.setdefault((k, s, g), [0.0, 0]); c[0] += e[m].sum().item(); c[1] += int(m.sum())
        for (k, s, g), (er, n) in sorted(G.items()):
            rows.append([L, snr, k, s, g, er, n, er / n])
        print("b", L, snr, {(k, g): round(sum(G[(k, s, g)][0] for s in SEEDS) / sum(G[(k, s, g)][1] for s in SEEDS), 4)
                            for k in SCH for g in groups}, flush=True)
    write("e12_switch.csv", ["L", "snr_db", "scheme", "seed", "case", "errors", "n", "rate"], rows)

if "c" in parts:
    tbs = TestBed("woz", shuffle=True)
    evss = {s: IntentEval(tbs, s, shuffle=True, keys=KEYS) for s in SEEDS}
    rows = []
    for sn in (-5.0, 0.0, 10.0):
        acc = {}
        for dr in [51, 52, 53, 54]:
            r, a, v = tbs.channel(1, sn, seed=dr * 7 + int(sn))
            for s in SEEDS:
                for k, e in evss[s].all_schemes(r, a, v, schemes=SCH).items():
                    acc.setdefault((k, s), []).append(e)
        for (k, s), lst in sorted(acc.items()):
            x = torch.cat(lst); rows.append(["woz", k, s, 1, sn, x.sum().item(), x.mean().item(), x.numel()])
        print("c shuffled", sn, {k: round(np.mean([torch.cat(acc[(k, s)]).mean().item() for s in SEEDS]), 4) for k in SCH}, flush=True)
    write("e12_shuffle.csv", ["corpus", "scheme", "seed", "L", "snr_db", "errors", "rate", "n"], rows)

if "d" in parts:
    rows = []
    for gp in [0.0, 3.0, 6.0, 9.0, 12.0, 20.0]:
        acc = {}
        for dr in [51, 52, 53, 54]:
            r, a, v = tb.channel(8, 0.0, Gp_db=gp, seed=dr * 10 + int(gp))
            for s in SEEDS:
                for k, e in evs[s].all_schemes(r, a, v, schemes=SCH).items():
                    acc.setdefault((k, s), []).append(e)
        for (k, s), lst in sorted(acc.items()):
            x = torch.cat(lst); rows.append(["woz", k, s, 8, 0.0, gp, x.sum().item(), x.mean().item(), x.numel()])
        print("d gp", gp, {k: round(np.mean([torch.cat(acc[(k, s)]).mean().item() for s in SEEDS]), 4) for k in SCH}, flush=True)
    write("e12_pilot.csv", ["corpus", "scheme", "seed", "L", "snr_db", "Gp_db", "errors", "rate", "n"], rows)

if "e" in parts:
    bins = np.arange(-30, 20.1, 2.5)
    ev = evs[SEEDS[0]]; W = ev.W
    lab = ev.lab
    acc, rows, nrows = {}, [], []
    for name in ("RCA", "RCA-Q", "RCA-QN"):
        key, kind = ev.NET[name]; net = ev.nets[key][0]
        for dr in range(41, 105):                 # 64 draws
            r, a, v = tb.channel(1, 0.0, seed=dr)
            g_db = 10 * torch.log10((a[:, 0] / tb.basis.beta) ** 2 + 1e-12) + 0.0
            gw, _ = tb.windowed(g_db, W)
            lw, _ = tb.windowed(lab, W)
            shat, rel = ev.tokens(kind, r, a, v)
            sw, valid = tb.windowed(shat, W); rw, _ = tb.windowed(rel, W)
            cq = name != "RCA"
            att = torch.cat([net.attention(sw[i:i+4096, 1:], rw[i:i+4096, 1:], valid[i:i+4096, 1:],
                                           cur_tok=(sw[i:i+4096, 0], rw[i:i+4096, 0]) if cq else None)
                             for i in range(0, tb.n, 4096)])
            past_w = att[:, 2:]; vmask = valid[:, 1:]
            nav = vmask.sum(1, keepdim=True).clamp_min(1)
            rel_w = past_w / past_w.sum(1, keepdim=True).clamp_min(1e-12) * nav
            same = lw[:, 1:] == lab.view(-1, 1)
            gg = gw[:, 1:]
            for cons, cm in (("same_intent", same), ("other_intent", ~same)):
                for b0 in bins:
                    sel = vmask & cm & (gg >= b0) & (gg < b0 + 2.5)
                    if sel.any():
                        sm, ct = acc.get((name, cons, b0), (0.0, 0))
                        acc[(name, cons, b0)] = (sm + rel_w[sel].double().sum().item(), ct + int(sel.sum()))
            prev = torch.cat([lab[:1], lab[:-1]]); has = vmask[:, 0]
            for case, m in (("switch", has & (lab != prev)), ("same", has & (lab == prev))):
                nrows.append(["ordered", name, dr, case, att[m, 1].mean().item(), int(m.sum())])
        print("e attention", name, flush=True)
    for (name, cons, b0), (sm, ct) in sorted(acc.items()):
        rows.append([name, cons, b0 + 1.25, sm / ct, ct])
    tbs = TestBed("woz", shuffle=True); evs0 = IntentEval(tbs, SEEDS[0], shuffle=True, keys=KEYS)
    for name in ("RCA", "RCA-Q", "RCA-QN"):
        key, kind = evs0.NET[name]; net = evs0.nets[key][0]
        for dr in range(41, 57):
            r, a, v = tbs.channel(1, 0.0, seed=dr)
            shat, rel = evs0.tokens(kind, r, a, v)
            sw, valid = tbs.windowed(shat, W); rw, _ = tbs.windowed(rel, W)
            cq = name != "RCA"
            att = torch.cat([net.attention(sw[i:i+4096, 1:], rw[i:i+4096, 1:], valid[i:i+4096, 1:],
                                           cur_tok=(sw[i:i+4096, 0], rw[i:i+4096, 0]) if cq else None)
                             for i in range(0, tbs.n, 4096)])
            has = valid[:, 1]
            nrows.append(["shuffled", name, dr, "all", att[has, 1].mean().item(), int(has.sum())])
    write("e12_attn.csv", ["scheme", "consistency", "snr_bin_db", "rel_weight", "count"], rows)
    write("e12_null.csv", ["streams", "scheme", "draw", "case", "null_weight", "count"], nrows)
