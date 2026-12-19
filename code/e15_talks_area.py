"""Proposition 2 on talks: Rayleigh error from the fixed-gain error curves.

Reads data/e15_talks_gain.csv (p(x; rho) per scheme and seed) and data/e3_ted_snr.csv
(measured error over flat Rayleigh fading). For every rho and scheme, the error
curve p(x; rho), pooled over seeds, is integrated by the trapezoid rule in linear x;
below the smallest grid point p is held at its first value, above the largest it is
taken as zero. Writes data/e15_talks_area.csv with the area A = int p dx, the
predicted Rayleigh error (1/rho) int e^{-x/rho} p dx and the measured one.
"""
import os, sys, csv, collections, numpy as np
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

g = collections.defaultdict(list)
for r in csv.DictReader(open(os.path.join(DATA, "e15_talks_gain.csv"))):
    g[(float(r["rho_db"]), r["scheme"], float(r["x_db"]))].append(float(r["rate"]))
meas = collections.defaultdict(list)
for r in csv.DictReader(open(os.path.join(DATA, "e3_ted_snr.csv"))):
    if r["L"] == "1" and r["metric"] == "err":
        meas[(float(r["snr_db"]), r["scheme"])].append(float(r["rate"]))
rows = []
for rho in sorted({k[0] for k in g}):
    R = 10 ** (rho / 10)
    out = {}
    for sch in sorted({k[1] for k in g if k[0] == rho}):
        xs = sorted(k[2] for k in g if k[0] == rho and k[1] == sch)
        x = 10 ** (np.array(xs) / 10); p = np.array([np.mean(g[(rho, sch, u)]) for u in xs])
        area = p[0] * x[0] + np.trapezoid(p, x)
        pred = (p[0] * R * (1 - np.exp(-x[0] / R)) + np.trapezoid(np.exp(-x / R) * p, x)) / R
        m = np.mean(meas[(rho, sch)]) if (rho, sch) in meas else float("nan")
        out[sch] = (area, pred, m, p[0])
    for sch, (area, pred, m, p0) in out.items():
        rows.append([rho, sch, round(area, 5), round(area / out["ML"][0], 4), round(pred, 8), round(m, 8),
                     round(pred / out["ML"][1], 4), round(m / out["ML"][2], 4) if m == m else "", round(p0, 4)])
        print(rho, sch, "A", round(area, 4), "A/A_ML", round(area / out["ML"][0], 4), "pred", round(pred, 5),
              "meas", round(m, 5), "pred ratio", round(pred / out["ML"][1], 4),
              "meas ratio", round(m / out["ML"][2], 4) if m == m else "", "p(x_min)", round(p0, 4))
with open(os.path.join(DATA, "e15_talks_area.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["rho_db", "scheme", "area", "area_ratio_ml", "pred_rayleigh", "meas_rayleigh", "pred_ratio_ml",
                "meas_ratio_ml", "p_at_xmin"])
    w.writerows(rows)
