"""E16: sentence detection on talks over a coded index link (review round 2).

The transmitter sends the knowledge-base index of its sentence with the binary linear
code of common.CodedLink (length d = 384, rate 18/384, BPSK on every real dimension), so
every slot carries the same N_SYM unit-power symbols, pilots and energy as the semantic
link. The receiver decodes the index by maximum likelihood over the knowledge-base
codewords (ML), or adds the context score of a prior network to the codeword
log-likelihood (MAP decoding with the context as side information):
  RCA     past sentences as coded soft decisions with reliability (ted_pmi_kbcR)
  RCA-NR  the same without reliability (ted_pmi_kbncR)
  DF      past sentences as decoded entries, trained on its own decisions (ted_pmi_dfocR)
  Genie   the network trained on the clean past, fed the true past (ted_pmi_cleanR)
Channel draws use the seeds of exp15_talks.py, so the fading and noise realizations
equal those of the semantic link at the same point.
Writes data/e16_coded.csv (one row per point, scheme and training seed) and
data/e16_turns.npz (per-sentence error flags for the paired bootstrap).
usage: CTX_SUF=R python exp16_coded.py
"""
import os, sys, csv, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from receivers import *
from pmi_net import coded_tokens

SEEDS = SEEDS_ALL
NETS = {"RCA": ("kbc", "kb"), "RCA-NR": ("kbnc", "kb"), "DF": ("dfoc", "dfo"), "Genie": ("clean", "true")}
E2 = lambda L, snr, dr: dr + int(10 * snr) * 7 + L * 1000
W = 16


@torch.no_grad()
def coded_channel(tb, link, X, L, snr_db, seed):
    """the channel of TestBed.channel (same generator order) carrying codewords X [n, d]"""
    gen = torch.Generator(device=tb.dev); gen.manual_seed(seed)
    if L == 0:
        ph = torch.rand(tb.nS, tb.T, 1, generator=gen, device=tb.dev) * 2 * math.pi
        H = torch.polar(torch.ones(tb.nS, tb.T, CFG["K"], device=tb.dev), ph.expand(-1, -1, CFG["K"]))
    else:
        H = gen_channel(tb.nS, tb.T, L, CFG["fdT"], gen)
    Hs = H[tb.sid_t, tb.pos].unsqueeze(1)
    r, a, v = transmit(X.unsqueeze(1), link, Hs, snr_db, CFG["Gp_db"], gen)
    return r[:, 0], a[:, 0], v[:, 0].expand_as(r[:, 0])


def main():
    tb = TestBed("ted")
    link = CodedLink()
    Xc = link.words(tb.cand_id)                       # knowledge-base codewords [U, d]
    X = Xc[tb.true_id]                                # transmitted codeword of every sentence
    lam = tb.lam
    evs = {s: SentenceEval(tb, s, keys=tuple(k for k, _ in NETS.values())) for s in SEEDS}
    pts = ([(1, x * 2.5) for x in range(-8, 9)] + [(8, x * 2.5) for x in range(-8, 2)]
           + [(0, x * 2.5) for x in range(-8, 0)])
    draws = list(range(11, 19))
    if os.environ.get("E16_QUICK"):                  # smoke test
        pts, draws = [(1, -10.0), (1, 10.0), (8, 0.0), (0, -10.0)], [11]
    rows, turns = [], {}
    for L, snr in pts:
        acc = {}
        for dr in draws:
            r, a, v = coded_channel(tb, link, X, L, snr, E2(L, snr, dr))
            LL = torch.cat([(a[i:i+2048] * r[i:i+2048] / v[i:i+2048]) @ Xc.T for i in range(0, tb.n, 2048)])
            ml = LL.argmax(-1)
            tok = {"kb": coded_tokens("kb", r, a, v, Xc, tb.cand_s, lam),
                   "dfo": (tb.cand_s[ml] / lam.sqrt(), torch.full_like(r, REL_HI)),
                   "true": (tb.s / lam.sqrt(), torch.full_like(r, REL_HI))}
            e = (tb.cand_id[ml] != tb.true_id).float()
            for s in SEEDS:
                acc[("ML", s)] = acc.get(("ML", s), 0) + e
                ev = evs[s]
                for name, (key, kind) in NETS.items():
                    j = ev.detect_with(LL, ("net", key, ev.ctx_u(key, tok[kind], W)))
                    acc[(name, s)] = acc.get((name, s), 0) + (tb.cand_id[j] != tb.true_id).float()
        for (k, s), x in sorted(acc.items()):
            rows.append([L, snr, k, s, x.sum().item(), x.mean().item() / len(draws), x.numel() * len(draws)])
            turns[f"{L}|{snr}|{k}|{s}"] = x.to(torch.uint8).cpu().numpy()
        line = {k: round(np.mean([acc[(k, s)].mean().item() / len(draws) for s in SEEDS]), 5)
                for k in ["ML"] + list(NETS)}
        print("e16", L, snr, line, flush=True)
    with open(os.path.join(DATA, "e16_coded.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["L", "snr_db", "scheme", "seed", "errors", "rate", "n"]); w.writerows(rows)
    np.savez_compressed(os.path.join(DATA, "e16_turns.npz"), **turns)
    print("wrote e16_coded.csv", flush=True)


if __name__ == "__main__":
    main()
