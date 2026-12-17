"""Numbers quoted in Sec. VI for the override analysis E9 (current-sentence reliability),
pooled over seeds from data/e9_override.csv at the operating points of Fig. 11
(TED 10 dB, MultiWOZ 0 dB, flat fading)."""
import os, csv
from collections import Counter, defaultdict

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
acc = defaultdict(Counter)
for r in csv.DictReader(open(os.path.join(DATA, "e9_override.csv"))):
    acc[(r["corpus"], float(r["snr_db"]), r["scheme"], float(r["snr_bin_db"]))].update(
        {c: int(r[c]) for c in ["n", "changed", "corrected", "introduced", "err_noctx", "err_ctx"]})


def pool(corpus, snr, scheme, cond=lambda b: True):
    t = Counter()
    for (c, s, k, b), v in acc.items():
        if (c, s, k) == (corpus, snr, scheme) and cond(b):
            t.update(v)
    return t


bins = sorted({b for (c, s, k, b) in acc if (c, s, k) == ("ted", 10.0, "RCA")})
share = [(b, (acc[("ted", 10.0, "RCA", b)]["changed"] - acc[("ted", 10.0, "RCA", b)]["introduced"])
          / acc[("ted", 10.0, "RCA", b)]["err_noctx"]) for b in bins if b < 5 and acc[("ted", 10.0, "RCA", b)]["err_noctx"]]
t = pool("ted", 10.0, "RCA"); hi = pool("ted", 10.0, "RCA", lambda b: b > 5)
print(f"TED 10 dB: wrong per-sentence decisions changed per bin below 5 dB, min {min(x for _, x in share):.3f}")
print(f"TED 10 dB: corrected / introduced = {t['corrected']} / {t['introduced']} = {t['corrected'] / t['introduced']:.2f}")
print(f"TED 10 dB: above 5 dB, {hi['changed']} of {hi['n']} decisions changed")
print(f"TED 10 dB: wrong-to-wrong share of changes {(t['changed'] - t['corrected'] - t['introduced']) / t['changed']:.3f}")
alt = [acc[k]["changed"] / acc[k]["n"] for k in acc if k[:3] == ("woz", 0.0, "PS-alt") and acc[k]["n"] >= 1000]
print(f"MultiWOZ 0 dB: two per-sentence seeds disagree on {min(alt):.3f} to {max(alt):.3f} (bins with >= 1000 turns)")
for k in ["RCA", "PS-alt"]:
    t = pool("woz", 0.0, k, lambda b: b > 5)
    print(f"MultiWOZ 0 dB above 5 dB, {k}: corrected {100 * t['corrected'] / t['n']:.1f}%, "
          f"correct decisions overturned {100 * t['introduced'] / (t['n'] - t['err_noctx']):.1f}%")
