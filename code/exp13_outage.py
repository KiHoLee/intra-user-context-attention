"""E13: outage probability of an ideally coded sentence index (log2 28,799 bits over 192 complex uses, perfect CSI) against per-sentence ML and RCA errors on talks."""
import sys, math, torch, csv, collections
sys.path.insert(0, ".")
from common import CFG, gen_channel, N_SYM
R = math.log2(28799) / N_SYM
gen = torch.Generator().manual_seed(1)
ml = collections.defaultdict(list)
for r in csv.DictReader(open("../data/e3_ted_snr.csv")):
    if r["scheme"] in ("ML", "RCA") and r["metric"] == "err": ml[(r["scheme"], int(r["L"]), float(r["snr_db"]))].append(float(r["rate"]))
for L, snrs in [(1, [0, 5, 10, 15, 20]), (8, [-10, -7.5, -5, -2.5, 0])]:
    for sdb in snrs:
        out = 0; n = 0
        for _ in range(50):
            H = gen_channel(20000, 1, L, None, gen, dev="cpu")[:, 0]
            I = torch.log2(1 + H.abs() ** 2 * 10 ** (sdb / 10)).mean(1)
            out += int((I < R).sum()); n += H.shape[0]
        k = ("ML", L, float(sdb)); k2 = ("RCA", L, float(sdb))
        m = sum(ml[k]) / len(ml[k]) if ml[k] else float("nan"); c = sum(ml[k2]) / len(ml[k2]) if ml[k2] else float("nan")
        print(f"L={L} snr={sdb:6.1f} outage_perfectCSI={out/n:.5f}  ML={m:.5f}  RCA={c:.5f}")
