"""E1: pairwise error of MAP interpretation with a context margin Delta.

Binary hypotheses separated by the pairwise SNR rho = delta^2 / sigma^2.
The channel log-likelihood ratio is N(mu, 2 mu) with mu = rho * g, where the
normalized gain g is 1 (AWGN) or Gamma(L, 1/L) (Rayleigh with L equal-power
branches, mean one). MAP errs when LLR + Delta < 0.

Closed forms checked here (Section III):
  exact finite-SNR fading error  P = E_Z[ F_L(L x_+ / rho) - F_L(L x_- / rho) ],
      x_pm = Z^2 - Delta pm Z sqrt(Z^2 - 2 Delta) for Delta >= 0 (Z > sqrt(2 Delta)),
      x_- = 0 and x_+ = (Z + sqrt(Z^2 + 2|Delta|))^2 / 2 for Delta < 0
  high-SNR constant  P * (rho / L)^L -> c_L(Delta)
      c_1 = exp(-Delta) (Delta >= 0),  1 + |Delta| (Delta < 0)
      c_2 = (Delta + 3) exp(-Delta) (Delta >= 0)
Writes data/e1_pep.csv (closed form and Monte Carlo per point) and
data/e1_const.csv (high-SNR constant: closed form vs numerical limit).
"""
import os, sys, csv, math, numpy as np
from scipy import integrate, stats, special
sys.path.insert(0, os.path.dirname(__file__))
from common import DATA

def x_bounds(z, D):
    if D >= 0:
        if z * z < 2 * D or z <= 0:
            return None
        q = z * math.sqrt(z * z - 2 * D)
        return z * z - D - q, z * z - D + q
    return 0.0, (z + math.sqrt(z * z - 2 * D)) ** 2 / 2

def pep_fading(rho, D, L):
    F = lambda x: stats.gamma.cdf(x, L, scale=1.0)       # Gamma(L, 1) CDF
    def f(z):
        b = x_bounds(z, D)
        if b is None: return 0.0
        return (F(L * b[1] / rho) - F(L * b[0] / rho)) * stats.norm.pdf(z)
    lo = math.sqrt(2 * D) if D > 0 else -10.0
    return integrate.quad(f, lo, 12.0, limit=400, epsabs=1e-14)[0]

def pep_awgn(rho, D):
    return stats.norm.sf((rho + D) / math.sqrt(2 * rho))

def c_closed(D, L):
    if L == 1:
        return math.exp(-D) if D >= 0 else 1 + abs(D)
    if D < 0:
        return float("nan")
    S = lambda n: sum(math.factorial(n + k) / (math.factorial(k) * math.factorial(n - k)) * D ** (-k)
                      for k in range(n + 1)) if D > 0 else None
    if D == 0:   # limit: c_L(0) = E[(2 Z^2)^L / L! ; Z > 0] = 2^L (2L-1)!! / (2 L!)
        return 2 ** L * special.factorial2(2 * L - 1) / (2 * math.factorial(L))
    return D ** L / (2 * math.factorial(L)) * math.exp(-D) * (S(L) - S(L - 1))

def mc(rho, D, L, n, rng):
    g = np.ones(n) if L == 0 else rng.gamma(L, 1.0 / L, n)
    mu = rho * g
    llr = mu + np.sqrt(2 * mu) * rng.standard_normal(n)
    return np.mean(llr + D < 0), n

rng = np.random.default_rng(20261216)
rows = []
snrs = np.arange(0, 41, 2.5)
cases = [(1, D) for D in (-2.0, 0.0, 1.0, 2.0, 4.0)] + [(2, 0.0), (2, 2.0), (0, 0.0), (0, 2.0)]
for L, D in cases:
    for sdb in snrs:
        rho = 10 ** (sdb / 10)
        p_cf = pep_awgn(rho, D) if L == 0 else pep_fading(rho, D, L)
        n = int(min(4e7, max(2e5, 400 / max(p_cf, 1e-12))))
        p_mc, _ = mc(rho, D, L, n, rng)
        hi = float("nan") if L == 0 else c_closed(D, L) * (L / rho) ** L
        rows.append(["awgn" if L == 0 else f"rayleigh_L{L}", L, D, sdb, p_cf, p_mc, n, hi])
    print(L, D, "done", flush=True)
os.makedirs(DATA, exist_ok=True)
with open(os.path.join(DATA, "e1_pep.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["channel", "L", "Delta", "snr_db", "pep_closed", "pep_mc", "n_mc", "pep_highsnr"])
    w.writerows(rows)
# high-SNR constant: numerical limit of P * (rho/L)^L at rho = 1e6 vs closed form
crow = []
for L in (1, 2, 3):
    for D in (-3.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 5.0):
        if L > 1 and D < 0: continue
        rho = 1e6
        num = pep_fading(rho, D, L) * (rho / L) ** L
        crow.append([L, D, c_closed(D, L), num])
        print("c", L, D, c_closed(D, L), num, flush=True)
with open(os.path.join(DATA, "e1_const.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["L", "Delta", "c_closed", "c_numeric"]); w.writerows(crow)
