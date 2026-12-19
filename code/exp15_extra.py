"""E15-X: the remaining dialogue points of E14 (Doppler, context window, pilot gain,
shuffled streams) for the current-query conventional schemes MemF-Q and DF-Q.
RCA-Q is rerun as a check: the draw seeds equal those of E14, so its values must
match data/e14_<part>.csv, and the rows can be merged with E14 rows.
usage: python exp15_extra.py [g h d c b]     writes data/e15x_<name>.csv
"""
import os, sys, csv, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from receivers import *

SEEDS = SEEDS_ALL
MAIN = ["RCA-Q", "MemF-Q", "DF-Q"]
ABL = ["RCA-QN", "RCA-QL", "RCA-QNN", "RCA-QMIX", "MemF-ZF-K", "DF-C-K"]
KEYS = ("kbrq", "lmnq", "dfoq")
parts = sys.argv[1:] or list("ghdc")


def write(name, hdr, rows):
    with open(os.path.join(DATA, name), "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
    print("wrote", name, flush=True)


def pooled(acc, sch):
    return {k: round(np.mean([torch.cat(acc[(k, s)]).mean().item() for s in SEEDS]), 4) for k in sch if (k, SEEDS[0]) in acc}


tb = TestBed("woz")
evs = {s: IntentEval(tb, s, keys=KEYS) for s in SEEDS}


def grid_rows(points, sch, seedf, tag, W=None, tbx=None, evx=None, mask=None):
    tbx = tbx or tb; evx = evx or evs
    rows = []
    for pt in points:
        acc = {}
        for dr in pt["draws"]:
            r, a, v = tbx.channel(pt["L"], pt["snr"], seed=seedf(pt, dr), **pt.get("kw", {}))
            for s in SEEDS:
                for k, e in evx[s].all_schemes(r, a, v, W=W if W is None else pt.get("W", W), schemes=sch).items():
                    acc.setdefault((k, s), []).append(e if mask is None else e[mask])
        for (k, s), lst in sorted(acc.items()):
            x = torch.cat(lst); rows.append(pt["key"] + [k, s, x.sum().item(), x.mean().item(), x.numel()])
        print(tag, pt["key"], pooled(acc, sch), flush=True)
    return rows


E2 = lambda pt, dr: dr + int(10 * pt["snr"]) * 7 + pt["L"] * 1000
HDR = ["scheme", "seed", "errors", "rate", "n"]

if "a" in parts:
    pts = [dict(L=L, snr=x * 2.5, draws=[11, 12, 13, 14], key=[L, x * 2.5]) for L in (1, 8) for x in range(-6, 13)]
    write("e15x_snr.csv", ["L", "snr_db"] + HDR, grid_rows(pts, MAIN, E2, "a"))

if "f" in parts:
    pts = [dict(L=L, snr=sn, draws=[11, 12, 13, 14], key=[L, sn]) for L, sn in [(1, -5.0), (8, -5.0), (8, 0.0), (1, 10.0)]]
    write("e15x_ablation.csv", ["L", "snr_db"] + HDR, grid_rows(pts, MAIN + ABL, E2, "f"))

if "b" in parts:
    lab = evs[SEEDS[0]].lab
    prev = torch.cat([lab[:1], lab[:-1]]); has = tb.pos >= 1
    rows = []
    for case, m in (("switch", has & (lab != prev)), ("same", has & (lab == prev))):
        pts = [dict(L=L, snr=sn, draws=[11, 12, 13, 14], key=[L, sn, case])
               for L, sn in [(1, -5.0), (1, 0.0), (1, 10.0), (8, -5.0), (8, 0.0), (8, 10.0)]]
        rows += grid_rows(pts, MAIN, E2, "b", mask=m)
    write("e15x_switch.csv", ["L", "snr_db", "case"] + HDR, rows)

if "c" in parts:
    tbs = TestBed("woz", shuffle=True)
    evss = {s: IntentEval(tbs, s, shuffle=True, keys=KEYS) for s in SEEDS}
    pts = [dict(L=1, snr=sn, draws=[51, 52, 53, 54], key=[1, sn]) for sn in (-5.0, 0.0, 10.0)]
    write("e15x_shuffle.csv", ["L", "snr_db"] + HDR,
          grid_rows(pts, MAIN, lambda pt, dr: dr * 7 + int(pt["snr"]), "c", tbx=tbs, evx=evss))

if "d" in parts:
    pts = [dict(L=8, snr=0.0, draws=[51, 52, 53, 54], kw=dict(Gp_db=gp), key=[gp]) for gp in [0.0, 3.0, 6.0, 9.0, 12.0, 20.0]]
    write("e15x_pilot.csv", ["Gp_db"] + HDR, grid_rows(pts, MAIN, lambda pt, dr: dr * 10 + int(pt["kw"]["Gp_db"]), "d"))

if "g" in parts:
    FDT = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, None]
    pts = [dict(L=1, snr=0.0, draws=list(range(21, 61)), kw=dict(fdT=f), key=[-1 if f is None else f]) for f in FDT]
    write("e15x_doppler.csv", ["fdT"] + HDR,
          grid_rows(pts, MAIN, lambda pt, dr: dr * 100 + int(100 * (pt["kw"]["fdT"] if pt["kw"]["fdT"] is not None else 9)), "g"))

if "h" in parts:
    chans = None
    rows = []
    for W in [1, 2, 3, 4, 5, 6, 8]:
        pts = [dict(L=8, snr=0.0, draws=[31, 32, 33, 34], key=[W], W=W)]
        rows += grid_rows(pts, MAIN, lambda pt, dr: dr, "h", W=W)
    write("e15x_window.csv", ["W"] + HDR, rows)

if "i" in parts:
    pts = [dict(L=0, snr=sn, draws=[11, 12, 13, 14], key=[sn]) for sn in [-15.0, -10.0, -5.0, -2.5, 0.0, 2.5, 5.0, 10.0, 20.0]]
    write("e15x_awgn.csv", ["snr_db"] + HDR, grid_rows(pts, MAIN, E2, "i"))
