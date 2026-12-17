"""E4: interpretation error versus the normalized Doppler f_D * T_s between
consecutive sentence slots (Jakes model), flat fading (L = 1).
MultiWOZ at 0 dB and TED at 10 dB; fdT = -1 in the CSV marks independent
fading across slots. Twelve channel draws per point for fdT <= 0.1 (TED; forty at every point for
MultiWOZ), where a
stream sees few independent fades. Writes data/e4_doppler.csv.
"""
import os, sys, csv, torch
sys.path.insert(0, os.path.dirname(__file__))
from receivers import *

SEEDS = SEEDS_ALL
FDT = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, None]
rows = []
for corpus, snr, draws in [("woz", 0.0, [21, 22, 23, 24]), ("ted", 10.0, [21, 22])]:
    tb = TestBed(corpus)
    if corpus == "woz":
        evs = {s: IntentEval(tb, s) for s in SEEDS}; mask = torch.ones(tb.n, dtype=torch.bool, device=DEVICE)
    else:
        evs = {s: SentenceEval(tb, s) for s in SEEDS}; mask = tb.pos >= CFG["Wmax"]
    for f in FDT:
        acc = {}
        # slow fading leaves few independent fades per stream, so more draws there
        dl = list(range(draws[0], draws[0] + 12)) if (f is not None and f <= 0.1) else draws
        if corpus == "woz":
            dl = list(range(21, 61))             # 40 draws at every point (smooth curves)
        for dr in dl:
            r, a, v = tb.channel(1, snr, fdT=f, seed=dr * 100 + int(100 * (f if f is not None else 9)))
            for s in SEEDS:
                for k, e in evs[s].all_schemes(r, a, v).items():
                    if not k.endswith("_cos"):
                        acc.setdefault((k, s), []).append(e[mask])
        line = f"{corpus} fdT={f}"
        for (k, s), lst in sorted(acc.items()):
            x = torch.cat(lst)
            rows.append([corpus, k, s, snr, -1 if f is None else f, x.sum().item(), x.mean().item(), x.numel()])
            if s == 0: line += f" | {k} {x.mean().item():.4f}"
        print(line, flush=True)
with open(os.path.join(DATA, "e4_doppler.csv"), "w", newline="") as fo:
    w = csv.writer(fo); w.writerow(["corpus", "scheme", "seed", "snr_db", "fdT", "errors", "rate", "n"]); w.writerows(rows)
