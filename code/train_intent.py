"""Train an intent receiver on MultiWOZ user turns (one stream per dialogue).

usage: python train_intent.py <variant> <W> <steps> <seed> [tag]
variants:
  rca    proposed: context attention over the received past with the
         per-coordinate reliability features
  ps     per-sentence receiver (no past tokens)
  norel  memory fusion without reliability features (ablation; adapts the
         memory receiver principle, past features fused without channel quality)
  clean  context model trained on the clean past with a received current
         sentence; on decided past sentences it is the decision-feedback
         receiver, on the true past it is the genie reference
  kb     proposed final form: each past sentence enters as its soft decision,
         the posterior mean under the receiver's knowledge base of training
         turns (open world: the turn's own text is excluded during training),
         with the reliability features
  zf     memory fusion of equalized past features without channel quality
         (adapts the memory receiver principle); current path as in rca
  kbr    kb with the Gaussian-mixture soft decision (open-world residual)
  kbrn   kbr without the reliability vector (ablation)
  kbrx   combined token: kbr soft decision, reliability and LMMSE estimate
Every variant sees the same channel distribution per sample: taps L in {1, 8}
(half of each batch), SNR ~ U[-15, 30] dB, pilot gain ~ U[0, 12] dB, Jakes
f_D*Delta_t ~ U[0, 1]. Context variants draw the window length uniformly in
1..W. The checkpoint with the lowest loss on fixed validation draws is kept.
"""
import os, sys, time, json, copy, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from intent_net import CtxIntent
from pmi_net import obs_features, past_tokens, kb_residual_var, REL_HI

variant, W, steps, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
if variant in ("ps", "kbrq0"): W = 0          # kbrq0: current-token query, no past (control)
# revision variants: lmn   LMMSE tokens without reliability, current branch unchanged
#                    dfo   decision feedback trained on its own decided past (hard KB decisions)
#                    kbrnull proposed tokens, attention without the null token
#                    kbrmix  proposed tokens, a fraction MIX of training pasts from other streams
NOREL = ("norel", "zf", "kbrn", "lmn")           # variants whose past tokens carry no reliability
#                    kbrq    RCA-Q: proposed tokens, query built from the current sentence's token
#                    kbrqn   RCA-Q without reliability (current and past tokens)
#                    kbrk/lmnk/dfok  RCA/MemF/DF whose current path also reads the current
#                    sentence's knowledge-base soft decision (controls for RCA-Q)
NOREL = NOREL + ("kbrqn", "lmnk", "zfk")
#                    kbrqnull/kbrqmix/rcaq  RCA-Q ablations (no null, mixed pasts, LMMSE tokens)
#                    zfk/dfck  MemF-ZF and DF-C with the current knowledge-base path
#                    lmnq/dfoq  MemF-Q and DF-Q: memory fusion and decision feedback with the
#                               current-turn query of RCA (their cited forms attend from the current input)
NOREL = NOREL + ("lmnq",)
CURQ = variant in ("kbrq", "kbrqn", "kbrq0", "kbrqnull", "kbrqmix", "rcaq", "lmnq", "dfoq")
#                    kbref  EF: early fusion, the current turn as one more encoder token read by
#                           the fixed query, past tokens as in RCA (control for the additive split)
EARLY = variant in ("kbref",)
CURK = variant in ("kbrk", "lmnk", "dfok", "zfk", "dfck") or EARLY
TOK = {"kbrn": "kbr", "kbrnull": "kbr", "kbrmix": "kbr", "kbrq": "kbr", "kbrqn": "kbr", "kbrq0": "kbr", "kbrk": "kbr", "lmnk": "lmn", "dfok": "dfo", "kbrqnull": "kbr", "kbrqmix": "kbr", "rcaq": "rca", "zfk": "zf", "dfck": "clean", "lmnq": "lmn", "dfoq": "dfo", "kbref": "kbr"}.get(variant, variant)
USE_NULL = variant not in ("kbrnull", "kbrqnull")
MIX = float(os.environ.get("MIX", 0.2)) if variant in ("kbrmix", "kbrqmix") else 0.0
tag = sys.argv[5] if len(sys.argv) > 5 else f"woz_int_{variant}_s{seed}"
dev = DEVICE
seed_all(seed)
basis = None

def load(split):
    global basis
    z = np.load(os.path.join(CACHE, f"woz_{split}.npz"), allow_pickle=True)
    if basis is None:
        basis = Basis(z["emb"]).to(dev)
    s = basis.fwd(torch.tensor(z["emb"], device=dev))
    u, first, tid = np.unique(z["txt"].astype(str), return_index=True, return_inverse=True)
    return dict(s=s, lab=torch.tensor(z["lab"], device=dev), tid=torch.tensor(tid, device=dev),
                first=torch.tensor(first, device=dev),
                win=torch.tensor(make_windows(z["sid"], max(W, 1)), device=dev), n=len(s))

tr = load("train"); va = load("val")
lam = basis.lam
POOL_S = tr["s"][tr["first"]]                    # knowledge base: unique training turns
POOL_TID = torch.arange(len(POOL_S), device=dev)
RES_VAR = kb_residual_var(POOL_S) if (TOK in ("kbr", "kbrx") or CURQ or CURK) else None   # open-world residual
AUX = 1 if TOK in ("kbx", "kbrx") else 0
Wn = max(W, 1)
net = CtxIntent(use_rel=(variant not in NOREL), Wmax=Wn,
                cur_rel=(variant != "norel"), aux=AUX, use_null=USE_NULL, cur_query=CURQ, cur_kb=CURK and not EARLY, early=EARLY).to(dev)
opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=steps, pct_start=0.05)
M = 512
SHADOW = float(os.environ.get("SHADOW_DB", 0))      # per-slot shadowing std (dB), 0 = off

def batch(D, gen):
    idx = torch.randint(0, D["n"], (M,), generator=gen, device=dev)
    w = D["win"][idx]
    valid = w >= 0
    if W == 0:
        valid[:, 1:] = False
    else:
        wl = torch.randint(1, W + 1, (M,), generator=gen, device=dev)
        valid[:, 1:] &= torch.arange(1, Wn + 1, device=dev).view(1, -1) <= wl.view(-1, 1)
    s = D["s"][w.clamp_min(0)]
    snr = torch.rand(M, generator=gen, device=dev) * 45 - 15
    if SHADOW > 0:                               # per-slot SNR offsets (large-scale variation), [M, Wn+1]
        snr = snr.view(M, 1) + torch.randn(M, Wn + 1, generator=gen, device=dev) * SHADOW
    gp = torch.rand(M, generator=gen, device=dev) * 12
    fdT = torch.rand(M, generator=gen, device=dev)
    rr, aa, vv = [], [], []
    for h, L in enumerate(CFG["taps"]):
        sl = slice(h * M // 2, (h + 1) * M // 2)
        H = gen_channel(M // 2, Wn + 1, L, fdT[sl], gen).flip(1)     # index 0 = current slot
        r, a, v = transmit(s[sl], basis, H, snr[sl], gp[sl], gen)
        rr.append(r); aa.append(a); vv.append(v)
    r, a, v = torch.cat(rr), torch.cat(aa), torch.cat(vv)
    v = v.expand(r.shape)
    shat, rel = obs_features(r, a, v, lam)
    cs, cr, ps, pr = shat[:, 0], rel[:, 0], shat[:, 1:], rel[:, 1:]
    if TOK in ("kb", "kbg", "kbr", "kbrx", "zf", "dfo"):
        otid = D["tid"][w[:, 1:].clamp_min(0)] if D is tr else None
        ps, pr = past_tokens(TOK, r[:, 1:], a[:, 1:], v[:, 1:], lam, POOL_S, otid, POOL_TID, RES_VAR)
    qt = None
    if CURQ or CURK:                             # the current turn's own token (own text excluded in training)
        otid0 = D["tid"][w[:, :1].clamp_min(0)] if D is tr else None
        qs, qr = past_tokens("kbr", r[:, :1], a[:, :1], v[:, :1], lam, POOL_S, otid0, POOL_TID, RES_VAR)
        qt = (qs[:, 0], qr[:, 0])
    if variant in ("clean", "dfck"):
        ps, pr = s[:, 1:] / lam.sqrt(), torch.full_like(pr, REL_HI)
    vp = valid[:, 1:]
    if MIX > 0 and D is tr:                      # unrelated pasts: windows of other samples (training only)
        sel = torch.nonzero(torch.rand(M, generator=gen, device=dev) < MIX).squeeze(1)
        if len(sel) > 1:
            src = sel[torch.randperm(len(sel), generator=gen, device=dev)]
            ps, pr, vp = ps.clone(), pr.clone(), vp.clone()
            ps[sel], pr[sel], vp[sel] = ps[src], pr[src], vp[src]
    return D["lab"][idx], cs, cr, ps, pr, vp, qt

def loss_of(b):
    y, cs, cr, ps, pr, valid, qt = b
    return F.cross_entropy(net(cs, cr, ps, pr, valid, cur_tok=qt), y)

def err_of(b):
    y, cs, cr, ps, pr, valid, qt = b
    return (net(cs, cr, ps, pr, valid, cur_tok=qt).argmax(-1) != y).float().mean()

# checkpoint rule: SELECT=loss (validation cross-entropy, the original rule) or
# SELECT=err (validation error rate); VAL_N validation batches of M samples
SELECT = os.environ.get("SELECT", "loss")
VAL_N = int(os.environ.get("VAL_N", 16))
gv = torch.Generator(device=dev); gv.manual_seed(777)
val_batches = [batch(va, gv) for _ in range(VAL_N)]
gen = torch.Generator(device=dev); gen.manual_seed(seed + 1000)
t0 = time.time(); log = []; best = (1e9, None, -1)
for it in range(steps):
    net.train()
    loss = loss_of(batch(tr, gen))
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step(); sched.step()
    if (it + 1) % 500 == 0 or it == steps - 1:
        net.eval()
        with torch.no_grad():
            vl = float(np.mean([loss_of(b).item() for b in val_batches]))
            ve = float(np.mean([err_of(b).item() for b in val_batches]))
        crit = ve if SELECT == "err" else vl
        if crit < best[0]:
            best = (crit, copy.deepcopy(net.state_dict()), it + 1)
        log.append([it + 1, loss.item(), vl, ve])
        print(f"{tag} it {it+1} loss {loss.item():.4f} val {vl:.4f} verr {ve:.4f} t {time.time()-t0:.0f}s", flush=True)
os.makedirs(CKPT, exist_ok=True)
torch.save({"state": best[1], "best_it": best[2], "best_val": best[0], "variant": variant, "W": W,
            "Wn": Wn, "seed": seed, "steps": steps, "use_rel": variant not in NOREL,
            "cur_rel": variant != "norel", "aux": AUX, "select": SELECT, "val_n": VAL_N,
            "use_null": USE_NULL, "mix": MIX, "cur_query": CURQ, "cur_kb": CURK and not EARLY, "early": EARLY, "shadow_db": SHADOW,
            "params": sum(p.numel() for p in net.parameters())}, os.path.join(CKPT, tag + ".pt"))
with open(os.path.join(CKPT, tag + "_log.json"), "w") as f:
    json.dump(log, f)
print("saved", tag, "best it", best[2], SELECT, round(best[0], 4))
