"""E15: round-1 review checks on dialogues (MultiWOZ intents).

New schemes: MemF-Q (lmnq) and DF-Q (dfoq), memory fusion and decision feedback
whose attention query reads the current turn's soft decision, as in RCA (RCA-Q).
MemF is the memory fusion network without the current soft decision (lmn).
Every point stores the per-turn error counts over its draws (data/e15_turns_<part>.npz,
key "<L>|<snr>|<scheme>|<seed>", uint8) for the paired dialogue bootstrap and the
switch/same split.
parts:
  a  error versus average SNR, L = 1 and 8, -15 to 30 dB (draws as in E14 a)
  i  channel without fading, -15 to 20 dB (draws as in E14 i)
  v  HMM likelihood exponent 0.25..1.5 on the validation and test splits (per point choice)
  s  per-slot shadowing, SNR offset ~ N(0, 8^2) dB per turn, networks trained under it
     (run with CTX_SUF=S); decision feedback decides with the per-turn noise variance
  e  attention over the earlier turns, every seed, RCA and RCA-FQ (flat fading, 0 dB)
usage: python exp15_dialogue.py [a i v s e]
"""
import os, sys, csv, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from receivers import *
from pmi_net import past_tokens

SEEDS = SEEDS_ALL
parts = sys.argv[1:] or list("aiv")
SH = float(os.environ.get("SHADOW_DB", 8.0))
E2 = lambda pt, dr: dr + int(10 * pt["snr"]) * 7 + pt["L"] * 1000
HDR = ["scheme", "seed", "errors", "rate", "n"]


def write(name, hdr, rows):
    with open(os.path.join(DATA, name), "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
    print("wrote", name, flush=True)


def grid(tb, evs, points, sch, seedf, tag, kw=None):
    rows, turns = [], {}
    for pt in points:
        acc = {}
        for dr in pt["draws"]:
            r, a, v = tb.channel(pt["L"], pt["snr"], seed=seedf(pt, dr), **(kw or {}))
            for s in SEEDS:
                for k, e in evs[s].all_schemes(r, a, v, schemes=sch).items():
                    acc[(k, s)] = acc.get((k, s), 0) + e
        for (k, s), x in sorted(acc.items()):
            rows.append(pt["key"] + [k, s, x.sum().item(), x.mean().item() / len(pt["draws"]), x.numel() * len(pt["draws"])])
            turns["|".join(str(u) for u in pt["key"]) + f"|{k}|{s}"] = x.to(torch.uint8).cpu().numpy()
        line = {k: round(np.mean([acc[(k, s)].mean().item() / len(pt["draws"]) for s in SEEDS]), 4) for k in sch if (k, SEEDS[0]) in acc}
        print(tag, pt["key"], line, flush=True)
    return rows, turns


SCH = ["RCA-Q0", "HMM-K", "DF-K", "MemF-K", "MemF", "MemF-Q", "DF-Q", "RCA-K", "RCA-Q"]
KEYS = ("kbrq0", "dfok", "lmnk", "lmn", "lmnq", "dfoq", "kbrk", "kbrq")

if SUF != "S" and any(p in parts for p in "ai"):
    tb = TestBed("woz")
    evs = {s: IntentEval(tb, s, keys=KEYS) for s in SEEDS}
    if "a" in parts:
        pts = [dict(L=L, snr=x * 2.5, draws=[11, 12, 13, 14], key=[L, x * 2.5]) for L in (1, 8) for x in range(-6, 13)]
        rows, turns = grid(tb, evs, pts, SCH, E2, "a")
        write("e15_snr.csv", ["L", "snr_db"] + HDR, rows); np.savez_compressed(os.path.join(DATA, "e15_turns_a.npz"), **turns)
    if "i" in parts:
        pts = [dict(L=0, snr=sn, draws=[11, 12, 13, 14], key=[0, sn]) for sn in [-15.0, -10.0, -5.0, -2.5, 0.0, 2.5, 5.0, 10.0, 20.0]]
        rows, turns = grid(tb, evs, pts, SCH, E2, "i")
        write("e15_awgn.csv", ["L", "snr_db"] + HDR, rows); np.savez_compressed(os.path.join(DATA, "e15_turns_i.npz"), **turns)

if "v" in parts and SUF != "S":
    BETAS = [0.25, 0.5, 0.75, 1.0, 1.5]
    rows = []
    for split, draws in (("val", [71, 72]), ("test", [11, 12, 13, 14])):
        tbx = TestBed("woz", split=split)
        evx = {s: IntentEval(tbx, s, keys=("kbrq0",), split=split) for s in SEEDS}
        for L in (1, 8):
            for x in range(-6, 13):
                snr = x * 2.5; acc = {}
                for dr in draws:
                    r, a, v = tbx.channel(L, snr, seed=E2(dict(L=L, snr=snr), dr))
                    cur = obs_features(r, a, v, tbx.lam)
                    for s in SEEDS:
                        ev = evx[s]
                        q0 = ev.run("kbrq0", cur, cur, 0, curkb=ev.tokens("kbr", r, a, v))
                        for b in BETAS:
                            ev.BETA_HMM = b
                            acc[(b, s)] = acc.get((b, s), 0) + (ev.hmm(q0).argmax(-1) != ev.lab).float().sum().item()
                n = tbx.n * len(draws)
                for (b, s), e in sorted(acc.items()):
                    rows.append([split, L, snr, b, s, e, e / n, n])
                print("v", split, L, snr, {b: round(np.mean([acc[(b, s)] / n for s in SEEDS]), 4) for b in BETAS}, flush=True)
    write("e15_hmmbeta.csv", ["split", "L", "snr_db", "beta", "seed", "errors", "rate", "n"], rows)

if "s" in parts:
    assert SUF == "S", "run part s with CTX_SUF=S (networks trained with per-slot shadowing)"

    class ShadowEval(IntentEval):
        def tokens(self, kind, r, a, v):
            if kind == "df":                 # hard decision with the per-turn noise variance, as in training
                return past_tokens("dfo", r, a, v, self.tb.lam, self.pool)
            return super().tokens(kind, r, a, v)

    tb = TestBed("woz")
    sch = ["RCA-Q0", "HMM-K", "MemF-Q", "DF-Q", "RCA-QN", "RCA-Q"]
    evs = {s: ShadowEval(tb, s, keys=("kbrq0", "lmnq", "dfoq", "kbrqn", "kbrq")) for s in SEEDS}
    pts = [dict(L=L, snr=sn, draws=[81, 82, 83, 84], key=[L, sn, SH]) for L in (1, 8) for sn in (-10.0, -5.0, 0.0, 5.0, 10.0, 20.0)]
    rows, turns = grid(tb, evs, pts, sch, E2, "s", kw=dict(shadow_db=SH))
    write("e15_shadow.csv", ["L", "snr_db", "shadow_db"] + HDR, rows); np.savez_compressed(os.path.join(DATA, "e15_turns_s.npz"), **turns)

if "e" in parts and SUF != "S":
    # attention of the last layer (head average) over the earlier turns, every seed, for RCA (current
    # query, RCA-Q) and RCA-FQ (fixed query, RCA-K), flat fading at 0 dB; weights relative to the
    # uniform share, split by whether the earlier turn has the current intent; null weight per case
    bins = np.arange(-30, 20.1, 2.5)
    tb = TestBed("woz"); tbs = TestBed("woz", shuffle=True)
    rows, nrows = [], []
    for s in SEEDS:
        ev = IntentEval(tb, s, keys=("kbrq", "kbrk")); evs0 = IntentEval(tbs, s, shuffle=True, keys=("kbrq", "kbrk"))
        W = ev.W; lab = ev.lab
        for name in ("RCA-Q", "RCA-K"):
            key, kind = ev.NET[name]; net = ev.nets[key][0]; acc = {}
            for dr in range(41, 57):
                r, a, v = tb.channel(1, 0.0, seed=dr)
                g_db = 10 * torch.log10((a[:, 0] / tb.basis.beta) ** 2 + 1e-12)
                gw, _ = tb.windowed(g_db, W); lw, _ = tb.windowed(lab, W)
                shat, rel = ev.tokens(kind, r, a, v)
                sw, valid = tb.windowed(shat, W); rw, _ = tb.windowed(rel, W)
                att = torch.cat([net.attention(sw[i:i+4096, 1:], rw[i:i+4096, 1:], valid[i:i+4096, 1:],
                                               cur_tok=(sw[i:i+4096, 0], rw[i:i+4096, 0])) for i in range(0, tb.n, 4096)])
                past_w = att[:, 2:]; vmask = valid[:, 1:]
                rel_w = past_w / past_w.sum(1, keepdim=True).clamp_min(1e-12) * vmask.sum(1, keepdim=True).clamp_min(1)
                same = lw[:, 1:] == lab.view(-1, 1); gg = gw[:, 1:]
                for cons, cm in (("same_intent", same), ("other_intent", ~same)):
                    for b0 in bins:
                        sel = vmask & cm & (gg >= b0) & (gg < b0 + 2.5)
                        if sel.any():
                            sm, ct = acc.get((cons, b0), (0.0, 0))
                            acc[(cons, b0)] = (sm + rel_w[sel].double().sum().item(), ct + int(sel.sum()))
                prev = torch.cat([lab[:1], lab[:-1]]); has = vmask[:, 0]
                for case, m in (("switch", has & (lab != prev)), ("same", has & (lab == prev))):
                    nrows.append(["ordered", name, s, dr, case, att[m, 1].mean().item(), int(m.sum())])
            for (cons, b0), (sm, ct) in sorted(acc.items()):
                rows.append([name, s, cons, b0 + 1.25, sm / ct, ct])
            key, kind = evs0.NET[name]; net = evs0.nets[key][0]
            for dr in range(41, 49):
                r, a, v = tbs.channel(1, 0.0, seed=dr)
                shat, rel = evs0.tokens(kind, r, a, v)
                sw, valid = tbs.windowed(shat, W); rw, _ = tbs.windowed(rel, W)
                att = torch.cat([net.attention(sw[i:i+4096, 1:], rw[i:i+4096, 1:], valid[i:i+4096, 1:],
                                               cur_tok=(sw[i:i+4096, 0], rw[i:i+4096, 0])) for i in range(0, tbs.n, 4096)])
                has = valid[:, 1]
                nrows.append(["shuffled", name, s, dr, "all", att[has, 1].mean().item(), int(has.sum())])
            print("e", s, name, flush=True)
    write("e15_attn.csv", ["scheme", "seed", "consistency", "snr_bin_db", "rel_weight", "count"], rows)
    write("e15_null.csv", ["streams", "scheme", "seed", "draw", "case", "null_weight", "count"], nrows)
