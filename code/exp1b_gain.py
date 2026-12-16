"""E1b: high-SNR context gain in dB versus the context margin Delta.

gain_L(Delta) = (10 / L) log10( c_L(0) / c_L(Delta) ), the horizontal shift of
the pairwise-error curve at high SNR for diversity order L. AWGN has no such
shift (the gain vanishes as the SNR grows).
The closed form of c_L(Delta) is checked against the integral it comes from,
c_L(Delta) = E_Z[ (x_+^L - x_-^L) / L! ; Z^2 > 2 Delta ], for L up to 8.
Writes data/e1_gain.csv and data/e1_const_int.csv.
"""
import os, sys, csv, math, numpy as np
from scipy import integrate, stats
sys.path.insert(0, os.path.dirname(__file__))
from common import DATA

def c_closed(D, L):
    if D == 0:
        from scipy import special
        return 2 ** L * special.factorial2(2 * L - 1) / (2 * math.factorial(L))
    S = lambda n: sum(math.factorial(n + k) / (math.factorial(k) * math.factorial(n - k)) * D ** (-k)
                      for k in range(n + 1))
    return D ** L / (2 * math.factorial(L)) * math.exp(-D) * (S(L) - S(L - 1))

def c_int(D, L):
    def f(z):
        if z * z <= 2 * D: return 0.0
        q = z * math.sqrt(z * z - 2 * D)
        xp, xm = z * z - D + q, z * z - D - q
        return (xp ** L - xm ** L) / math.factorial(L) * stats.norm.pdf(z)
    return integrate.quad(f, math.sqrt(2 * D), 40.0, limit=500, epsabs=0, epsrel=1e-11)[0]

rows, crow = [], []
for L in (1, 2, 4, 8):
    for D in np.round(np.arange(0, 6.01, 0.1), 2):
        rows.append([L, D, c_closed(D, L), 10 / L * math.log10(c_closed(0, L) / c_closed(D, L))])
    for D in (0.0, 0.5, 1.0, 2.0, 4.0):
        crow.append([L, D, c_closed(D, L), c_int(D, L)])
        print(L, D, crow[-1][2], crow[-1][3], flush=True)
with open(os.path.join(DATA, "e1_gain.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["L", "Delta", "c_closed", "gain_db"]); w.writerows(rows)
with open(os.path.join(DATA, "e1_const_int.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["L", "Delta", "c_closed", "c_integral"]); w.writerows(crow)
