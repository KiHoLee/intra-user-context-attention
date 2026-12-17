"""E1c: misleading margins for every diversity order and the gain of a calibrated prior.

For Delta = -b < 0 the error event is rho g < x_+, x_+ = (Z + sqrt(Z^2 + 2b))^2 / 2, so
  c_L(-b) = E[x_+^L] / L! = (b^L / L!) E[T_L(1 + Z^2 / b)],
with T_L the Chebyshev polynomial of the first kind (substitute Z = sqrt(2b) sinh(t)).
A calibrated prior that favors A over B by Delta is right with probability
e^Delta / (1 + e^Delta), so its high-SNR constant is
  cbar_L(Delta) = (e^Delta c_L(Delta) + c_L(-Delta)) / (1 + e^Delta),
and its gain is (10 / L) log10(c_L(0) / cbar_L(Delta)) dB.
Checks: closed form of c_L(-b) against numerical integration and against Monte
Carlo of the scaled pairwise error (rho/L)^L P at rho = 40 dB (L = 1) and 30 dB (L = 2).
Writes data/e1_margin.csv (one row per check and per gain value).
"""
import os, sys, csv, math, numpy as np
from scipy import integrate, stats, special
sys.path.insert(0, os.path.dirname(__file__))
from common import DATA


def c_closed(D, L):
    """c_L(Delta) of Proposition 1 for Delta >= 0 (as in exp1b_gain.py)"""
    if D == 0:
        return 2 ** L * special.factorial2(2 * L - 1) / (2 * math.factorial(L))
    S = lambda n: sum(math.factorial(n + k) / (math.factorial(k) * math.factorial(n - k)) * D ** (-k)
                      for k in range(n + 1))
    return D ** L / (2 * math.factorial(L)) * math.exp(-D) * (S(L) - S(L - 1))


def c_neg_closed(b, L):
    # E[T_L(1 + Z^2/b)] from the moments E[Z^2k] = (2k-1)!!
    coef = np.polynomial.chebyshev.cheb2poly([0] * L + [1])   # T_L(x) = sum_j coef_j x^j
    e = 0.0
    for j, cj in enumerate(coef):
        # E[(1 + Z^2/b)^j] = sum_k C(j,k) E[Z^2k] / b^k
        e += cj * sum(math.comb(j, k) * (special.factorial2(2 * k - 1) if k else 1.0) / b ** k for k in range(j + 1))
    return b ** L / math.factorial(L) * e


def c_neg_int(b, L):
    f = lambda z: (z + math.sqrt(z * z + 2 * b)) ** (2 * L) / 2 ** L / math.factorial(L) * stats.norm.pdf(z)
    return integrate.quad(f, -40, 40, limit=500, epsabs=0, epsrel=1e-11)[0]


def mc_ratio(b, L, rho_db, n, rng):
    """(rho/L)^L * P(error) for Delta = -b by Monte Carlo"""
    rho = 10 ** (rho_db / 10)
    errs = 0
    for _ in range(n // 10 ** 6):
        g = rng.gamma(L, 1.0 / L, 10 ** 6)
        z = rng.standard_normal(10 ** 6)
        errs += int(np.sum(rho * g + np.sqrt(2 * rho * g) * z - b < 0))
    p = errs / n
    return (rho / L) ** L * p, (rho / L) ** L * math.sqrt(p * (1 - p) / n)


rows = []
rng = np.random.default_rng(7)
for L in (1, 2, 4, 8):
    for b in (0.5, 1.0, 2.0, 4.0):
        cc, ci = c_neg_closed(b, L), c_neg_int(b, L)
        rows.append(["neg_int", L, -b, cc, ci, ""])
        print("neg", L, b, cc, ci, flush=True)
for L, rho_db, n in [(1, 40.0, 4 * 10 ** 8), (2, 30.0, 4 * 10 ** 8)]:
    for b in (1.0, 2.0):
        m, se = mc_ratio(b, L, rho_db, n, rng)
        rows.append(["neg_mc", L, -b, c_neg_closed(b, L), m, se])
        print("mc", L, b, c_neg_closed(b, L), m, se, flush=True)
for L in (1, 2, 4, 8):
    c0 = c_closed(0, L)
    for D in np.round(np.arange(0.0, 6.01, 0.5), 2):
        if D == 0:
            g_pos = g_neg = g_cal = 0.0
        else:
            cp, cn = c_closed(D, L), c_neg_closed(D, L)
            cbar = (math.exp(D) * cp + cn) / (1 + math.exp(D))
            g_pos = 10 / L * math.log10(c0 / cp)
            g_neg = 10 / L * math.log10(c0 / cn)
            g_cal = 10 / L * math.log10(c0 / cbar)
        rows.append(["gain", L, D, g_pos, g_neg, g_cal])
        if D in (1.0, 2.0, 6.0):
            print("gain", L, D, round(g_pos, 3), round(g_neg, 3), round(g_cal, 3), flush=True)
with open(os.path.join(DATA, "e1_margin.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["kind", "L", "Delta", "a", "b", "c"])   # neg_*: closed, check, se; gain: correct, misleading, calibrated (dB)
    w.writerows(rows)
print("wrote e1_margin.csv")
