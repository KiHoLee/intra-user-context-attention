"""E17: early-fusion receiver EF on dialogues (MultiWOZ intents), round-3 review (R2 M1).

EF feeds the current turn to the encoder as one more token, read by a fixed learned query
together with the past tokens of RCA, with no separate current path (intent_net.CtxIntent,
early=True). RCA-Q is evaluated again on the same draws as a pairing check against E15.
The draws, channel seeds and points are those of exp15_dialogue.py parts a and i, so the
per-turn errors (data/e17_turns_<part>.npz, same keys) pair with data/e15_turns_<part>.npz.
usage: python exp17_early.py [a i]
"""
import os, sys, csv, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from receivers import *

E2 = lambda pt, dr: dr + int(10 * pt["snr"]) * 7 + pt["L"] * 1000     # channel seeds of exp15_dialogue.py
HDR = ["scheme", "seed", "errors", "rate", "n"]


def write(name, hdr, rows):
    with open(os.path.join(DATA, name), "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
    print("wrote", name, flush=True)


def grid(tb, evs, points, sch, seedf, tag):                 # as in exp15_dialogue.py
    rows, turns = [], {}
    for pt in points:
        acc = {}
        for dr in pt["draws"]:
            r, a, v = tb.channel(pt["L"], pt["snr"], seed=seedf(pt, dr))
            for s in SEEDS:
                for k, e in evs[s].all_schemes(r, a, v, schemes=sch).items():
                    acc[(k, s)] = acc.get((k, s), 0) + e
        for (k, s), x in sorted(acc.items()):
            rows.append(pt["key"] + [k, s, x.sum().item(), x.mean().item() / len(pt["draws"]), x.numel() * len(pt["draws"])])
            turns["|".join(str(u) for u in pt["key"]) + f"|{k}|{s}"] = x.to(torch.uint8).cpu().numpy()
        print(tag, pt["key"], {k: round(np.mean([acc[(k, s)].mean().item() / len(pt["draws"]) for s in SEEDS]), 4) for k in sch}, flush=True)
    return rows, turns


SEEDS = SEEDS_ALL
parts = sys.argv[1:] or ["a", "i"]
SCH = ["RCA-Q", "EF"]
tb = TestBed("woz")
evs = {s: IntentEval(tb, s, keys=("kbrq", "kbref")) for s in SEEDS}
if "a" in parts:
    pts = [dict(L=L, snr=x * 2.5, draws=[11, 12, 13, 14], key=[L, x * 2.5]) for L in (1, 8) for x in range(-6, 13)]
    rows, turns = grid(tb, evs, pts, SCH, E2, "a")
    write("e17_snr.csv", ["L", "snr_db"] + HDR, rows)
    np.savez_compressed(os.path.join(DATA, "e17_turns_a.npz"), **turns)
if "i" in parts:
    pts = [dict(L=0, snr=sn, draws=[11, 12, 13, 14], key=[0, sn]) for sn in [-15.0, -10.0, -5.0, -2.5, 0.0, 2.5, 5.0, 10.0, 20.0]]
    rows, turns = grid(tb, evs, pts, SCH, E2, "i")
    write("e17_awgn.csv", ["L", "snr_db"] + HDR, rows)
    np.savez_compressed(os.path.join(DATA, "e17_turns_i.npz"), **turns)
