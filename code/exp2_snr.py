"""E2/E3: interpretation error versus average SNR for both channel classes.

E2 (MultiWOZ intents): PS, HMM, DF, MemF, RCA, Genie
E3 (TED sentences):    ML, LinCtx, DF, MemF, RCA, Genie
Every scheme sees the same channel draws at every point (draw seeds below;
TED uses more draws at low error rates, table NDRAW).
Three training seeds per learned scheme. Default operating point: trained window (W = 8 for WOZ, 16 for TED),
pilot gain 6 dB, independent fading across sentence slots.
Writes data/e2_woz_snr.csv and data/e3_ted_snr.csv with one row per
(scheme, seed, L, snr): errors, decisions, and for TED the mean cosine
similarity of the decided sentence and the rate of decisions with cosine < 0.5.
"""
import os, sys, csv, torch
sys.path.insert(0, os.path.dirname(__file__))
from receivers import *

which = sys.argv[1]
SEEDS = SEEDS_ALL
if which == "woz":
    tb = TestBed("woz")
    grid = {1: [x * 2.5 for x in range(-6, 13)], 8: [x * 2.5 for x in range(-6, 13)]}
    draws = [11, 12, 13, 14]
    mask = torch.ones(tb.n, dtype=torch.bool, device=DEVICE)
    evs = {s: IntentEval(tb, s) for s in SEEDS}
    out = os.path.join(DATA, "e2_woz_snr.csv")
else:
    tb = TestBed("ted")
    grid = {1: [x * 2.5 for x in range(-4, 9)], 8: [x * 2.5 for x in range(-6, 1)]}
    # more channel draws where the error rate is low: at least about 8,000 errors
    # of the per-sentence ML receiver per point over flat fading (about 32,000
    # from -2.5 to 10 dB, where the ratio curves separate) and about 3,000 over
    # eight taps; earlier draws are a prefix of these
    NDRAW = {(1, -2.5): 12, (1, 0.0): 16, (1, 2.5): 28, (1, 5.0): 44, (1, 7.5): 76, (1, 10.0): 128,
             (1, 12.5): 57, (1, 15.0): 99, (1, 17.5): 183, (1, 20.0): 330,
             (8, -5.0): 5, (8, -2.5): 10, (8, 0.0): 120}
    draws = [11, 12]
    mask = tb.pos >= CFG["Wmax"]
    evs = {s: SentenceEval(tb, s) for s in SEEDS}
    out = os.path.join(DATA, "e3_ted_snr.csv")
# optional split of the TED points over GPUs: part a = flat fading at 20 dB and
# every eight-tap point, part c = flat fading from -2.5 to 7.5 dB, part d = flat
# fading at 10 dB, part b = the other flat-fading points; "merge" joins them and
# keeps from each part file only the points that belong to that part
PARTS = {"a": lambda L, s: (L == 1 and s == 20.0) or L == 8,
         "c": lambda L, s: L == 1 and -2.5 <= s <= 7.5,
         "d": lambda L, s: L == 1 and s == 10.0}
PARTS["b"] = lambda L, s: not any(f(L, s) for k, f in PARTS.items() if k != "b")
part = sys.argv[2] if len(sys.argv) > 2 else None
if part == "merge":
    import glob
    parts = sorted(glob.glob(out.replace(".csv", "_part*.csv")))
    hdr, body = None, []
    for fn in parts:
        k = fn[-5]
        with open(fn) as f:
            rd = list(csv.reader(f)); hdr = rd[0]
            body += [r for r in rd[1:] if PARTS[k](int(r[2]), float(r[3]))]
    body.sort(key=lambda r: (int(r[2]), float(r[3]), r[0], int(r[1]), r[4]))
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(body)
    print("merged", len(parts), "parts into", out); sys.exit(0)
if part is not None:
    grid = {L: [x for x in snrs if PARTS[part](L, x)] for L, snrs in grid.items()}
    out = out.replace(".csv", f"_part{part}.csv")
rows = []
for L, snrs in grid.items():
    for snr in snrs:
        acc = {}
        dl = draws if which == "woz" else list(range(11, 11 + NDRAW.get((L, snr), 2)))
        for dr in dl:
            r, a, v = tb.channel(L, snr, seed=dr + int(10 * snr) * 7 + L * 1000)
            for s in SEEDS:
                res = evs[s].all_schemes(r, a, v)
                for k, e in res.items():
                    acc.setdefault((k, s), []).append(e[mask])
        line = f"{which} L={L} snr={snr:5.1f}"
        for (k, s), lst in sorted(acc.items()):
            x = torch.cat(lst)
            if k.endswith("_cos"):
                rows.append([k[:-4], s, L, snr, "cos", x.mean().item(), (x < 0.5).float().mean().item(), x.numel()])
            else:
                rows.append([k, s, L, snr, "err", x.sum().item(), x.mean().item(), x.numel()])
                if s == 0: line += f" | {k} {x.mean().item():.4f}"
        print(line, flush=True)
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scheme", "seed", "L", "snr_db", "metric", "value", "rate", "n"])
    w.writerows(rows)
print("wrote", out)
