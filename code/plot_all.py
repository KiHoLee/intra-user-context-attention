"""Canonical replot script: regenerates every result figure of the paper from
the CSV files in data/ (no simulation) and writes the PDFs to fig/.

Geometry: one axes box per figure (author rule, 2026-12-16), 2.80 in x 2.10 in
(8:6) on a 3.5 in x 2.62 in canvas, included at the column width, so every
printed box has the same size.
Styles and legend order come from STYLE and ORDER only.
usage: python code/plot_all.py [figure names]
"""
import os, sys, csv, math
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, FIG = os.path.join(ROOT, "data"), os.path.join(ROOT, "fig")

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "lines.linewidth": 1.1,
                     "lines.markersize": 4.2, "axes.linewidth": 0.6, "grid.linewidth": 0.4,
                     "legend.handlelength": 2.6, "pdf.fonttype": 42})
MS = plt.rcParams["lines.markersize"]

# one style per scheme: colour, marker, line style (solid = proposed,
# dash-dot = conventional scheme, dotted = reference)
LABELS = {"PS": "Per-sentence", "ML": "Per-sentence ML", "HMM": "HMM filter", "LinCtx": "Linear context",
          "DF": "Decision feedback", "MemF": "Memory fusion", "RCA": "Proposed RCA", "Genie": "Genie context",
          "RCA-L": "RCA, LMMSE tokens", "RCA-LN": "RCA, LMMSE tokens, no reliability",
          "RCA-NR": "RCA, no reliability", "MemF-ZF": "Memory fusion, ZF", "DF-C": "Decision feedback, clean",
          "RCA-NN": "RCA, no null token", "RCA-MIX": "RCA, mixed pasts", "RCA-FQ": "RCA-FQ",
          "MemF-Q": "MemF-Q", "DF-Q": "DF-Q"}
# E14 keys of the dialogue receivers (all with the same current branch) -> paper names
KEY14 = {"RCA-Q": "RCA", "RCA-Q0": "PS", "HMM-K": "HMM", "DF-K": "DF", "MemF-K": "MemF", "RCA-K": "RCA-FQ"}
STYLE = {"RCA": ("#c62828", "o", "-"), "PS": ("#616161", "s", "-."), "ML": ("#616161", "s", "-."),
         "HMM": ("#2e7d32", "^", "-."), "LinCtx": ("#2e7d32", "^", "-."), "DF": ("#ef6c00", "v", "-."),
         "MemF": ("#1565c0", "D", "-."), "Genie": ("#000000", "x", ":"),
         "RCA-L": ("#6a1b9a", "p", "-"), "RCA-LN": ("#8d6e63", "h", "-"),
         "RCA-NR": ("#ad1457", "<", "-"), "RCA-NN": ("#00838f", ">", "-"), "RCA-MIX": ("#4e342e", "*", "-"),
         "MemF-ZF": ("#5c6bc0", "d", "-."), "DF-C": ("#ffa000", "1", "-."), "RCA-FQ": ("#6a1b9a", "p", "-"),
         "MemF-Q": ("#0288d1", "D", "--"), "DF-Q": ("#d84315", "v", "--")}
ORDER = ["RCA", "RCA-FQ", "MemF-Q", "DF-Q", "RCA-NR", "RCA-L", "RCA-LN", "RCA-NN", "RCA-MIX", "PS", "ML", "HMM", "LinCtx", "DF", "DF-C",
         "MemF", "MemF-ZF", "Genie"]
MAIN_WOZ = ["RCA", "RCA-FQ", "PS", "HMM", "DF", "MemF"]   # no dialogue genie: see Sec. VI-B
MAIN_TED = ["RCA", "ML", "LinCtx", "DF", "MemF", "Genie"]
FACE = {"Genie": "full", "MemF-Q": "full", "DF-Q": "full"}
MAIN_WOZ15 = ["RCA", "RCA-FQ", "MemF-Q", "DF-Q", "HMM", "DF", "MemF"]

BOX_W, BOX_H, CAN_H = 2.80, 2.10, 2.62
LEFT, BOT = 0.55, 0.45                     # inches from the canvas edge to the box


def canvas(n=1):
    fig = plt.figure(figsize=(3.5 * n, CAN_H))
    axs = [fig.add_axes([(3.5 * i + LEFT) / (3.5 * n), BOT / CAN_H, BOX_W / (3.5 * n), BOX_H / CAN_H])
           for i in range(n)]
    for ax in axs:
        ax.grid(True, which="major", alpha=0.35); ax.grid(True, which="minor", alpha=0.12)
    return fig, axs


def legend(ax, keys=None, handles=None, **kw):
    """legend in the declared order; handles given explicitly or from STYLE"""
    if handles is None:
        keys = sorted(keys, key=ORDER.index)
        handles = [Line2D([], [], color=STYLE[k][0], marker=STYLE[k][1], ls=STYLE[k][2],
                          mfc=STYLE[k][0] if FACE.get(k) == "full" else "white", label=LABELS[k]) for k in keys]
    kw.setdefault("frameon", True); kw.setdefault("framealpha", 0.92); kw.setdefault("edgecolor", "0.75")
    leg = ax.legend(handles=handles, **kw)
    leg.get_frame().set_linewidth(0.5)
    return leg


def curve(ax, k, x, y, me=None):
    c, m, ls = STYLE[k]
    ax.plot(x, y, color=c, marker=m, ls=ls, mfc=c if FACE.get(k) == "full" else "white",
            mec=c, markevery=me, label=LABELS[k])


def read(name):
    with open(os.path.join(DATA, name)) as f:
        return list(csv.DictReader(f))


def pooled(rows, keys, filt=lambda r: True, metric_col="errors", n_col="n"):
    """sum of errors / sum of trials over seeds and draws for each key tuple"""
    acc = defaultdict(lambda: [0.0, 0.0])
    for r in rows:
        if filt(r):
            k = tuple(r[c] for c in keys)
            acc[k][0] += float(r[metric_col]); acc[k][1] += float(r[n_col])
    return {k: v[0] / v[1] for k, v in acc.items()}


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)
    print("wrote fig/" + name + ".pdf")


# ---------------- Fig. 2: pairwise error and high-SNR context gain ----------------
def fig_theory():
    rows = read("e1_pep.csv")
    fig, (a1,) = canvas(1)
    cases = [("rayleigh_L1", -2.0, "#6d4c41", "v"), ("rayleigh_L1", 0.0, "#000000", "o"),
             ("rayleigh_L1", 2.0, "#c62828", "s"), ("rayleigh_L1", 4.0, "#ef6c00", "D"),
             ("awgn", 0.0, "#2e7d32", "h"), ("awgn", 2.0, "#9e9d24", "*")]
    for ch, D, c, m in cases:
        rr = [r for r in rows if r["channel"] == ch and float(r["Delta"]) == D]
        x = np.array([float(r["snr_db"]) for r in rr])
        pc = np.array([float(r["pep_closed"]) for r in rr]); pm = np.array([float(r["pep_mc"]) for r in rr])
        a1.plot(x, pc, color=c, ls="-" if ch != "awgn" else "--")
        ok = pm > 0
        a1.plot(x[ok][::2], pm[ok][::2], ls="none", marker=m, color=c, mfc="white")
    # direct labels instead of a legend that would cover the curves
    for D, x, y, c in [(-2, 11, 0.55, "#6d4c41"), (0, 22, 1.6e-3, "#000000"), (2, 22, 2.0e-4, "#c62828"),
                       (4, 22, 2.2e-5, "#ef6c00")]:
        a1.text(x, y, f"$\\Delta={D}$", color=c, fontsize=7, ha="left", va="center")
    a1.text(12.6, 1.2e-5, "AWGN\n$\\Delta=2$", color="#9e9d24", fontsize=7, ha="right", va="center")
    a1.text(16.4, 1.2e-5, "AWGN\n$\\Delta=0$", color="#2e7d32", fontsize=7, ha="left", va="center")
    a1.set_yscale("log"); a1.set_ylim(1e-6, 1); a1.set_xlim(0, 40)
    a1.set_xlabel("Average pairwise SNR $\\bar\\rho$ (dB)"); a1.set_ylabel("Pairwise error probability")
    key = [Line2D([], [], color="0.2", ls="-", label="Rayleigh, $L=1$"),
           Line2D([], [], color="0.2", ls="--", label="AWGN"),
           Line2D([], [], color="0.2", ls="none", marker="o", mfc="white", label="Monte Carlo")]
    legend(a1, handles=key, loc="upper right")
    save(fig, "fig_pep")


def fig_gain():
    """high-SNR gain G_L(Delta); removed from the manuscript in the revision (values quoted in Sec. IV)"""
    fig, (a2,) = canvas(1)
    g = read("e1_gain.csv")
    for L, c, m in [(1, "#c62828", "o"), (2, "#1565c0", "^"), (4, "#2e7d32", "s"), (8, "#6a1b9a", "D")]:
        rr = [r for r in g if int(r["L"]) == L]
        x = np.array([float(r["Delta"]) for r in rr]); y = np.array([float(r["gain_db"]) for r in rr])
        a2.plot(x, y, color=c, marker=m, mfc="white", markevery=10, label=f"Rayleigh, $L={L}$")
    a2.axhline(0, color="#2e7d32", ls="--", lw=1.0)
    a2.plot([], [], color="#2e7d32", ls="--", label="AWGN")
    a2.set_xlim(0, 6); a2.set_ylim(-0.5, 27)
    a2.set_xlabel("Context margin $\\Delta$"); a2.set_ylabel("High-SNR context gain (dB)")
    legend(a2, handles=a2.get_legend_handles_labels()[0], loc="upper left")
    save(fig, "fig_gain")


# ---------------- Figs. 3 and 4: error versus SNR ----------------
def fig_snr(csvname, main, outname, ylab, ylim, xr=None, yticks=None, legend_at=None):
    """one figure per channel: outname_L1, outname_L8"""
    rows = read(csvname)
    rows = [r for r in rows if r["metric"] == "err"]
    p = pooled(rows, ["scheme", "L", "snr_db"], metric_col="value")
    for L in ["1", "8"]:
        fig, (ax,) = canvas(1)
        lo, hi = xr[L] if xr else (-1e9, 1e9)
        for k in main:
            pts = sorted((float(s), v) for (kk, LL, s), v in p.items()
                         if kk == k and LL == L and lo <= float(s) <= hi)
            if pts:
                x, y = zip(*pts); curve(ax, k, x, y)
        ax.set_yscale("log"); ax.set_xlabel("Average SNR (dB)"); ax.set_ylabel(ylab)
        if ylim: ax.set_ylim(*ylim[L])
        if yticks:
            ax.set_yticks(yticks); ax.set_yticklabels([f"{t:g}" for t in yticks])
            ax.minorticks_off()
        legend(ax, main, **legend_at[L])
        save(fig, f"{outname}_L{L}")


def fig_snr_ratio(csvname, main, ref, outname, ylab, xr, ylim_of):
    """error rate of every scheme divided by that of the per-sentence receiver"""
    rows = [r for r in read(csvname) if r["metric"] == "err"]
    p = pooled(rows, ["scheme", "L", "snr_db"], metric_col="value")
    for L in ["1", "8"]:
        fig, (ax,) = canvas(1)
        lo, hi = xr[L]
        for k in main:
            pts = sorted((float(s), v / p[(ref, LL, s)]) for (kk, LL, s), v in p.items()
                         if kk == k and LL == L and lo <= float(s) <= hi)
            if pts:
                x, y = zip(*pts); curve(ax, k, x, y)
        ax.set_xlabel("Average SNR (dB)"); ax.set_ylabel(ylab); ax.set_ylim(*ylim_of[L])
        legend(ax, main, loc="lower left", ncol=2)
        save(fig, f"{outname}_L{L}")


# ---------------- Fig. 5: Doppler ----------------
def fig_doppler():
    """MultiWOZ intent error rate relative to the per-sentence receiver versus the
    normalized Doppler (single panel; the TED values are quoted in the text)"""
    rows = read("e4_doppler.csv")
    p = pooled(rows, ["corpus", "scheme", "fdT"])
    fig, axs = canvas(1)
    ax, corpus, ref = axs[0], "woz", "PS"
    for k in MAIN_WOZ:
        pts = sorted((float(f), v / p[(corpus, ref, f)]) for (c, kk, f), v in p.items()
                     if c == corpus and kk == k and float(f) >= 0)
        iid = [v / p[(corpus, ref, f)] for (c, kk, f), v in p.items() if c == corpus and kk == k and float(f) < 0]
        if pts:
            x, y = zip(*pts); curve(ax, k, x, y)
        if iid:
            ax.plot([1.6], iid, color=STYLE[k][0], marker=STYLE[k][1], ls="none",
                    mfc=STYLE[k][0] if FACE.get(k) == "full" else "white")
    ax.set_xscale("symlog", linthresh=0.01, linscale=0.4)
    ax.set_xlim(-0.001, 2.2); ax.set_ylim(0.5, 1.04)
    ax.set_xticks([0, 0.01, 0.1, 1, 1.6]); ax.set_xticklabels(["0", "0.01", "0.1", "1", "Indep."])
    ax.set_xlabel("Normalized Doppler $\\nu = f_D T_{\\mathrm{slot}}$")
    ax.set_ylabel("Error rate relative to per-sentence")
    legend(ax, MAIN_WOZ, loc="center", bbox_to_anchor=(0.5, 0.775), ncol=2)
    save(fig, "fig_doppler")


# ---------------- Fig. 6: context window ----------------
def fig_window():
    """error rate relative to the per-sentence receiver versus the context window"""
    rows = read("e5_window.csv")
    p = pooled(rows, ["corpus", "scheme", "W"])
    for corpus, main, ref in [("woz", MAIN_WOZ, "PS"), ("ted", MAIN_TED, "ML")]:
        fig, (ax,) = canvas(1)
        for k in main:
            pts = sorted((int(w), v / p[(corpus, ref, w)]) for (c, kk, w), v in p.items() if c == corpus and kk == k)
            if pts:
                x, y = zip(*pts); curve(ax, k, x, y)
        ax.set_xlabel("Context window $W$ (earlier sentences)")
        ax.set_ylabel("Error rate relative to per-sentence receiver")
        if corpus == "woz":
            ax.set_ylim(0.5, 1.04)
            legend(ax, MAIN_WOZ, loc="center", bbox_to_anchor=(0.5, 0.75), ncol=2)
        else:
            ax.set_ylim(0.58, 1.02); ax.set_xticks([1, 2, 4, 8, 12, 16])
            legend(ax, MAIN_TED, loc="lower left", ncol=2)
        save(fig, f"fig_window_{corpus}")


# ---------------- Fig. 7: attention versus past-sentence SNR ----------------
def fig_attention():
    rows = read("e6_attn_rel.csv")
    fig, axs = canvas(1)
    ax = axs[0]
    hs = []
    keys = ["RCA", "MemF", "MemF-ZF"]               # talks; the dialogue values are quoted in the text
    for k in keys:
        rr = sorted((float(r["snr_bin_db"]), float(r["rel_weight"])) for r in rows
                    if r["corpus"] == "ted" and r["scheme"] == k and int(r["count"]) >= 1000)
        if rr:
            x, y = zip(*rr); curve(ax, k, x, y)
    ax.axhline(1.0, color="0.5", lw=0.8, ls=":")
    ax.set_xlabel("Realized SNR of the past sentence (dB)"); ax.set_ylabel("Relative attention weight")
    legend(ax, keys, loc="lower right")
    save(fig, "fig_attention")


# ---------------- Figs. 3-4 and 6 from E14 (dialogues) ----------------
def read14(name, keys):
    rows = read(name)
    for r in rows: r["scheme"] = KEY14.get(r["scheme"], "x")
    return pooled([r for r in rows if r["scheme"] != "x"], keys)


def fig_woz14():
    p = read14("e14_snr.csv", ["scheme", "L", "snr_db"])
    yt = [0.08, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8]
    for L in ["1", "8"]:
        fig, (ax,) = canvas(1)
        for k in MAIN_WOZ:
            pts = sorted((float(s), v) for (kk, LL, s), v in p.items() if kk == k and LL == L and float(s) <= 25)
            if pts:
                x, y = zip(*pts); curve(ax, k, x, y)
        ax.set_yscale("log"); ax.set_xlabel("Average SNR (dB)"); ax.set_ylabel("Intent error rate")
        ax.set_ylim(0.065, 0.85); ax.set_yticks(yt); ax.set_yticklabels([f"{v:g}" for v in yt]); ax.minorticks_off()
        legend(ax, MAIN_WOZ, loc="upper right")
        save(fig, f"fig_woz_L{L}")


def fig_woz15():
    """E15: intent error rate relative to per-sentence reception, -15..30 dB. Memory fusion
    is the better of its two current inputs at each SNR (MemF-K and MemF, Sec. VI-B)."""
    rows = read("e15_snr.csv")
    p = pooled(rows, ["scheme", "L", "snr_db"])
    name = {"RCA-Q": "RCA", "RCA-K": "RCA-FQ", "MemF-Q": "MemF-Q", "DF-Q": "DF-Q", "HMM-K": "HMM", "DF-K": "DF"}
    for L in ["1", "8"]:
        fig, (ax,) = canvas(1)
        snrs = sorted({float(s) for (k, LL, s) in p if LL == L})
        ps = {s: p[("RCA-Q0", L, f"{s}")] for s in snrs}
        for k in MAIN_WOZ15:
            if k == "MemF":
                y = [min(p[("MemF", L, f"{s}")], p[("MemF-K", L, f"{s}")]) / ps[s] for s in snrs]
            else:
                src = [a for a, b in name.items() if b == k][0]
                y = [p[(src, L, f"{s}")] / ps[s] for s in snrs]
            curve(ax, k, snrs, y, me=(MAIN_WOZ15.index(k) % 2, 2))
        ax.set_xlabel("Average SNR (dB)"); ax.set_ylabel("Error rate relative to per-sentence")
        ax.set_xlim(-15.8, 30.8); ax.set_xticks(range(-15, 31, 5)); ax.set_ylim(0.4, 1.16)
        ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        legend(ax, MAIN_WOZ15, loc="upper right", ncol=2, columnspacing=1.0)
        save(fig, f"fig_woz_L{L}")


def fig_doppler14():
    p = read14("e14_doppler.csv", ["scheme", "fdT"])
    rows = [r for r in read("e15x_doppler.csv") if r["scheme"] in ("MemF-Q", "DF-Q")]   # same draws as E14
    p.update(pooled(rows, ["scheme", "fdT"]))
    fig, (ax,) = canvas(1)
    keys = ["RCA", "RCA-FQ", "MemF-Q", "DF-Q", "HMM", "DF", "MemF"]
    for k in keys:
        if k == "PS": continue
        pts = sorted((float(f), v / p[("PS", f)]) for (kk, f), v in p.items() if kk == k and float(f) >= 0)
        iid = [v / p[("PS", f)] for (kk, f), v in p.items() if kk == k and float(f) < 0]
        x, y = zip(*pts); curve(ax, k, x, y)
        ax.plot([1.6], iid, color=STYLE[k][0], marker=STYLE[k][1], ls="none", mfc="white")
    ax.set_xscale("symlog", linthresh=0.01, linscale=0.4)
    ax.set_xlim(-0.001, 2.2); ax.set_ylim(0.4, 1.04)
    ax.set_xticks([0, 0.01, 0.1, 1, 1.6]); ax.set_xticklabels(["0", "0.01", "0.1", "1", "Indep."])
    ax.set_xlabel("Normalized Doppler $\\nu = f_D T_{\\mathrm{slot}}$")
    ax.set_ylabel("Error rate relative to per-sentence")
    legend(ax, keys, loc="upper center", ncol=2)
    save(fig, "fig_doppler")


FIGS = {"theory": fig_theory,
        "woz": lambda: fig_snr("e2_woz_snr.csv", MAIN_WOZ, "fig_woz", "Intent error rate",
                               {"1": (0.07, 0.85), "8": (0.07, 0.85)}, xr={"1": (-15, 25), "8": (-15, 25)},
                               yticks=[0.08, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8],
                               legend_at={"1": dict(loc="upper right"), "8": dict(loc="upper right")}),
        "ted": lambda: fig_snr_ratio("e3_ted_snr.csv", MAIN_TED, "ML", "fig_ted",
                                     "Error rate relative to per-sentence ML",
                                     {"1": (-10, 20), "8": (-12.5, 0)}, {"1": (0.5, 1.04), "8": (0.5, 1.04)}),
        "doppler": fig_doppler14, "woz14": fig_woz14, "woz15": fig_woz15, "window": fig_window, "attention": fig_attention, "gain": fig_gain}

PAPER = ["theory", "woz15", "ted", "doppler"]   # figures of the manuscript (Figs. 2-6)
# "window" (context window, E5) and "gain" (G_L) are quoted in the text only; run them by name

if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    for name in (sys.argv[1:] or PAPER):
        try:
            FIGS[name]()
        except FileNotFoundError as e:
            print("skip", name, "(missing", os.path.basename(e.filename) + ")")
