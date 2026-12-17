"""Numbers quoted in Section VI, read from the stored CSV files (no simulation).

usage: python code/rev_numbers.py [section ...]
sections: woz ted doppler window pilot shuffle boot switch awgn margin openkb null lin hmm
"""
import os, sys, csv, math
from collections import defaultdict
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("CTX_DATA", os.path.join(ROOT, "data"))


def read(name):
    p = os.path.join(DATA, name)
    if not os.path.exists(p):
        print(f"[missing {name}]"); return []
    with open(p) as f:
        return list(csv.DictReader(f))


def pool(rows, keys, e="errors", n="n", filt=lambda r: True):
    acc = defaultdict(lambda: [0.0, 0.0])
    for r in rows:
        if filt(r):
            k = tuple(r[c] for c in keys)
            acc[k][0] += float(r[e]); acc[k][1] += float(r[n])
    return {k: v[0] / v[1] for k, v in acc.items() if v[1] > 0}


def seed_sd(rows, keys, e="errors", n="n", filt=lambda r: True):
    acc = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
    for r in rows:
        if filt(r):
            k = tuple(r[c] for c in keys)
            acc[k][r["seed"]][0] += float(r[e]); acc[k][r["seed"]][1] += float(r[n])
    return {k: float(np.std([a / b for a, b in d.values()], ddof=1)) for k, d in acc.items() if len(d) > 1}


def snr_at(pts, target):
    pts = sorted(pts)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 >= target > y1 and y1 > 0:
            t = (math.log(y0) - math.log(target)) / (math.log(y0) - math.log(y1))
            return x0 + t * (x1 - x0)
    return float("nan")


def snr_section(csvname, ref, schemes, targets):
    rows = [r for r in read(csvname) if r.get("metric") == "err"]
    if not rows: return
    p = pool(rows, ["scheme", "L", "snr_db"], e="value")
    sd = seed_sd(rows, ["scheme", "L", "snr_db"], e="value")
    for L in sorted({k[1] for k in p}, key=int):
        snrs = sorted({float(k[2]) for k in p if k[1] == L})
        print(f"--- {csvname} L={L}: error (ratio to {ref}) [seed SD]")
        for s in snrs:
            ks = f"{s}"
            cells = []
            for sc in schemes:
                v = p.get((sc, L, ks)); r0 = p.get((ref, L, ks))
                if v is None: continue
                cells.append(f"{sc} {v:.4f}({v / r0:.3f})[{sd.get((sc, L, ks), 0):.4f}]")
            ctx = [sc for sc in schemes if sc not in (ref, "Genie") and (sc, L, ks) in p]
            best = min(ctx, key=lambda sc: p[(sc, L, ks)])
            conv = [sc for sc in ctx if sc in ("HMM", "LinCtx", "DF", "MemF")]
            bc = min(conv, key=lambda sc: p[(sc, L, ks)]) if conv else None
            extra = f" | best {best}" + (f" | RCA vs {bc}: {1 - p[('RCA', L, ks)] / p[(bc, L, ks)]:+.3f}" if bc and ("RCA", L, ks) in p else "")
            print(f"{s:6.1f} " + " ".join(cells) + extra)
        for tgt in targets:
            xr = snr_at([(float(k[2]), v) for k, v in p.items() if k[0] == ref and k[1] == L], tgt)
            line = f"target {tgt}: {ref} at {xr:.2f} dB, gains"
            for sc in schemes:
                if sc == ref: continue
                x = snr_at([(float(k[2]), v) for k, v in p.items() if k[0] == sc and k[1] == L], tgt)
                line += f" | {sc} {xr - x:.2f}"
            print(line)


def sec_woz():
    snr_section("e2_woz_snr.csv", "PS", ["PS", "HMM", "DF", "MemF", "RCA", "Genie", "RCA-NR", "RCA-L", "MemF-ZF"],
                [0.4, 0.3, 0.2])


def sec_ted():
    snr_section("e3_ted_snr.csv", "ML", ["ML", "LinCtx", "DF", "MemF", "RCA", "Genie", "RCA-NR", "RCA-L", "MemF-ZF"],
                [0.3, 0.1, 0.03, 0.01, 0.003])


def ratio_table(csvname, xcol, schemes_of):
    rows = read(csvname)
    if not rows: return
    p = pool(rows, ["corpus", "scheme", xcol])
    for corpus in sorted({k[0] for k in p}):
        ref = "PS" if corpus == "woz" else "ML"
        xs = sorted({k[2] for k in p if k[0] == corpus}, key=float)
        print(f"--- {csvname} {corpus}: ratio to {ref}")
        for x in xs:
            print(f"{x:>6} " + " ".join(f"{sc} {p[(corpus, sc, x)] / p[(corpus, ref, x)]:.3f}"
                                         for sc in schemes_of(corpus) if (corpus, sc, x) in p))


def sec_doppler():
    ratio_table("e4_doppler.csv", "fdT", lambda c: ["RCA", "HMM", "DF", "MemF", "Genie"] if c == "woz"
                else ["RCA", "LinCtx", "DF", "MemF", "Genie"])


def sec_window():
    ratio_table("e5_window.csv", "W", lambda c: ["RCA", "HMM", "DF", "MemF", "Genie"] if c == "woz"
                else ["RCA", "LinCtx", "DF", "MemF", "Genie"])


def sec_pilot():
    rows = read("e7_pilot.csv")
    if not rows: return
    xcol = "Gp_db"
    p = pool(rows, ["corpus", "scheme", xcol])
    for corpus in sorted({k[0] for k in p}):
        print(f"--- pilot {corpus}")
        for x in sorted({k[2] for k in p if k[0] == corpus}, key=float):
            sch = sorted({k[1] for k in p if k[0] == corpus and k[2] == x})
            conv = [s for s in sch if s in ("HMM", "LinCtx", "DF", "MemF")]
            bc = min(conv, key=lambda s: p[(corpus, s, x)])
            print(f"{x:>6} " + " ".join(f"{s} {p[(corpus, s, x)]:.4f}" for s in sch)
                  + f" | RCA vs best conv {bc}: {1 - p[(corpus, 'RCA', x)] / p[(corpus, bc, x)]:+.3f}")


def sec_shuffle():
    rows = read("e7_shuffle.csv")
    if not rows: return
    keys = [c for c in ("corpus", "L", "snr_db", "scheme") if c in rows[0]]
    p = pool(rows, keys)
    for k in sorted(p):
        print(k, f"{p[k]:.4f}")


def sec_boot():
    for r in read("e11_boot.csv"):
        print(r["corpus"], r["L"], r["snr_db"], "RCA vs", r["scheme"],
              f"err {float(r['err_rca']):.4f}/{float(r['err_scheme']):.4f} red {float(r['reduction']):+.3f}"
              f" [{float(r['ci_lo']):+.3f}, {float(r['ci_hi']):+.3f}]")


def sec_switch():
    for r in read("e11_switch.csv"):
        print(r["L"], r["snr_db"], r["scheme"], r["case"], f"{float(r['rate']):.4f}", r["n"])


def sec_generic(name):
    rows = read(name)
    for r in rows[:400]:
        print(",".join(f"{k}={v}" for k, v in r.items()))


SECS = {"woz": sec_woz, "ted": sec_ted, "doppler": sec_doppler, "window": sec_window, "pilot": sec_pilot,
        "shuffle": sec_shuffle, "boot": sec_boot, "switch": sec_switch,
        "awgn": lambda: sec_generic("e10_awgn.csv"), "margin": lambda: sec_generic("e10_margin.csv"),
        "openkb": lambda: sec_generic("e10_openkb.csv"), "null": lambda: sec_generic("e6_attn_null.csv"),
        "lin": lambda: sec_generic("e10_lin_beta.csv"), "hmm": lambda: sec_generic("e10_hmm_beta.csv")}

if __name__ == "__main__":
    for s in (sys.argv[1:] or SECS):
        print(f"==================== {s}")
        SECS[s]()
