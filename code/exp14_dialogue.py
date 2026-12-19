"""E14: final dialogue (MultiWOZ intent) evaluation of the revised receiver set.

Every intent scheme reads the same current sentence: its LMMSE estimate, its
knowledge-base soft decision and its reliability (the "-K" current path). The
proposed RCA builds its attention query from the current soft decision (RCA-Q in
the code). Scheme keys in the CSV files:
  RCA-Q0   per-sentence reception (no earlier turn)
  HMM-K    HMM filter over the per-sentence posterior of RCA-Q0
  DF-K     decision feedback          MemF-K   memory fusion
  RCA-K    RCA with a fixed learned query (ablation RCA-FQ)
  RCA-Q    proposed RCA
  ablations RCA-QN (no reliability), RCA-QL (LMMSE tokens), RCA-QNN (no null token),
  RCA-QMIX (mixed pasts), MemF-ZF-K, DF-C-K
  PS       the earlier per-sentence network without the knowledge-base path (reference)
Parts (draw seeds as in E2/E7/E4/E5/E11, so points match the earlier experiments):
  a  error versus average SNR, L = 1 and 8, -15 to 30 dB
  b  turns that keep or switch the previous intent, six points
  c  shuffled test streams, flat fading
  d  pilot gain 0 to 20 dB at 0 dB over eight taps
  f  ablation table points (L, SNR) = (1,-5), (8,-5), (8,0), (1,10), all schemes
  g  normalized Doppler at 0 dB over flat fading, 40 draws per point
  h  context window W = 1..8 at 0 dB over eight taps
  i  channel without fading (L = 0 in TestBed.channel), -15 to 20 dB
usage: python exp14_dialogue.py [a b c d f g h i]   (default: all)
Writes data/e14_<part>.csv.
"""
import os, sys, csv, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from receivers import *

SEEDS = SEEDS_ALL
MAIN = ["PS", "RCA-Q0", "HMM-K", "DF-K", "MemF-K", "RCA-K", "RCA-Q"]
ABL = ["RCA-QN", "RCA-QL", "RCA-QNN", "RCA-QMIX", "MemF-ZF-K", "DF-C-K"]
KEYS = ("ps", "kbrq0", "dfok", "lmnk", "kbrk", "kbrq", "kbrqn", "rcaq", "kbrqnull", "kbrqmix", "zfk", "dfck")
parts = sys.argv[1:] or list("afbcdihg")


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
    write("e14_snr.csv", ["L", "snr_db"] + HDR, grid_rows(pts, MAIN, E2, "a"))

if "f" in parts:
    pts = [dict(L=L, snr=sn, draws=[11, 12, 13, 14], key=[L, sn]) for L, sn in [(1, -5.0), (8, -5.0), (8, 0.0), (1, 10.0)]]
    write("e14_ablation.csv", ["L", "snr_db"] + HDR, grid_rows(pts, MAIN + ABL, E2, "f"))

if "b" in parts:
    lab = evs[SEEDS[0]].lab
    prev = torch.cat([lab[:1], lab[:-1]]); has = tb.pos >= 1
    rows = []
    for case, m in (("switch", has & (lab != prev)), ("same", has & (lab == prev))):
        pts = [dict(L=L, snr=sn, draws=[11, 12, 13, 14], key=[L, sn, case])
               for L, sn in [(1, -5.0), (1, 0.0), (1, 10.0), (8, -5.0), (8, 0.0), (8, 10.0)]]
        rows += grid_rows(pts, MAIN, E2, "b", mask=m)
    write("e14_switch.csv", ["L", "snr_db", "case"] + HDR, rows)

if "c" in parts:
    tbs = TestBed("woz", shuffle=True)
    evss = {s: IntentEval(tbs, s, shuffle=True, keys=KEYS) for s in SEEDS}
    pts = [dict(L=1, snr=sn, draws=[51, 52, 53, 54], key=[1, sn]) for sn in (-5.0, 0.0, 10.0)]
    write("e14_shuffle.csv", ["L", "snr_db"] + HDR,
          grid_rows(pts, MAIN + ["RCA-QMIX", "RCA-QNN"], lambda pt, dr: dr * 7 + int(pt["snr"]), "c", tbx=tbs, evx=evss))

if "d" in parts:
    pts = [dict(L=8, snr=0.0, draws=[51, 52, 53, 54], kw=dict(Gp_db=gp), key=[gp]) for gp in [0.0, 3.0, 6.0, 9.0, 12.0, 20.0]]
    write("e14_pilot.csv", ["Gp_db"] + HDR, grid_rows(pts, MAIN, lambda pt, dr: dr * 10 + int(pt["kw"]["Gp_db"]), "d"))

if "g" in parts:
    FDT = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, None]
    pts = [dict(L=1, snr=0.0, draws=list(range(21, 61)), kw=dict(fdT=f), key=[-1 if f is None else f]) for f in FDT]
    write("e14_doppler.csv", ["fdT"] + HDR,
          grid_rows(pts, MAIN, lambda pt, dr: dr * 100 + int(100 * (pt["kw"]["fdT"] if pt["kw"]["fdT"] is not None else 9)), "g"))

if "h" in parts:
    chans = None
    rows = []
    for W in [1, 2, 3, 4, 5, 6, 8]:
        pts = [dict(L=8, snr=0.0, draws=[31, 32, 33, 34], key=[W], W=W)]
        rows += grid_rows(pts, MAIN, lambda pt, dr: dr, "h", W=W)
    write("e14_window.csv", ["W"] + HDR, rows)

if "i" in parts:
    pts = [dict(L=0, snr=sn, draws=[11, 12, 13, 14], key=[sn]) for sn in [-15.0, -10.0, -5.0, -2.5, 0.0, 2.5, 5.0, 10.0, 20.0]]
    write("e14_awgn.csv", ["snr_db"] + HDR, grid_rows(pts, MAIN, E2, "i"))
