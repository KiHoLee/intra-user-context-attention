"""Train the context prior network for sentence detection on TED streams
with InfoNCE (the optimal critic is log p(c | past) / p(c) up to a term that
does not depend on the candidate c).

usage: python train_pmi.py <variant> <W> <steps> <seed> [tag]
variants:
  rca    proposed: attention over the received past with reliability features
  norel  memory fusion without reliability features (ablation)
  clean  context model trained on the clean past; on decided past sentences it
         is the decision-feedback receiver, on the true past the genie reference
  kb     proposed final form: each past sentence enters as its soft decision,
         the posterior mean over the shared knowledge base (closed world: a
         pool of P unique sentences that contains the window's sentences),
         with the reliability features
  zf     memory fusion of equalized past features without channel quality
  kbn    kb without the reliability vector (ablation)
  kbx    combined token: kb soft decision, reliability and LMMSE estimate
  dfo    decision feedback trained on its own hard decisions over the pool
  kbr    open world: Gaussian-mixture soft decisions over random training
         sentences, the observation's own text excluded (as MultiWOZ kbr)
Channel draws per sample as in train_intent.py. The window length is drawn
uniformly in 1..W. The checkpoint with the lowest loss on fixed validation
draws is kept.
"""
import os, sys, time, json, copy, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from pmi_net import CtxPrior, obs_features, past_tokens, kb_residual_var, REL_HI, coded_tokens
LINK = os.environ.get("CTX_LINK", "")            # "coded": index sent with a binary linear code (E16)

variant, W, steps, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
tag = sys.argv[5] if len(sys.argv) > 5 else f"ted_pmi_{variant}_s{seed}"
dev = DEVICE
seed_all(seed)
basis = None

def load(split):
    global basis
    emb, sid, txt = load_split("ted", split)
    if basis is None:
        basis = Basis(emb).to(dev)
    _, first, tid = np.unique(txt.astype(str), return_index=True, return_inverse=True)
    s = basis.fwd(torch.tensor(emb, device=dev))
    win = torch.tensor(make_windows(sid, W), device=dev)
    return dict(s=s, sn=s / basis.lam.sqrt(), tid=torch.tensor(tid, device=dev), win=win,
                us=s[torch.tensor(first, device=dev)], U=len(first),
                has_past=torch.nonzero(win[:, 1] >= 0).squeeze(1), n=len(s))

tr = load("train"); va = load("val")
lam = basis.lam
link = CodedLink(dev) if LINK == "coded" else None
assert link is None or variant in ("kb", "kbn", "dfo"), "coded link: variants kb, kbn, dfo"
NOREL = ("norel", "zf", "kbn")                  # variants whose past tokens carry no reliability
TOK = {"kbn": "kb"}.get(variant, variant)        # kbn: proposed tokens without the reliability vector
AUX = 1 if TOK == "kbx" else 0                   # combined token: LMMSE estimate beside the reliability
net = CtxPrior(use_rel=(variant not in NOREL), Wmax=W, aux=AUX).to(dev)
P_KB = 28800                                     # knowledge-base size, as the test pool
# kbr (open world): the past tokens are Gaussian-mixture soft decisions over P_KB random training
# sentences. In training the observation's own text is excluded from the pool; in validation the
# pool holds training sentences whose text does not occur in the validation split.
if TOK == "kbr":
    _g = torch.Generator(device=dev); _g.manual_seed(4242)
    RES_VAR = kb_residual_var(tr["us"][torch.randperm(tr["U"], generator=_g, device=dev)[:P_KB]])
    _vt = set(np.unique(load_split("ted", "val")[2].astype(str)).tolist())
    _tt = np.unique(load_split("ted", "train")[2].astype(str))
    OW_VAL = torch.tensor(np.nonzero([t not in _vt for t in _tt])[0], device=dev)
opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=steps, pct_start=0.05)
M, NEG = 512, 3584

def batch(D, gen):
    idx = D["has_past"][torch.randint(0, len(D["has_past"]), (M,), generator=gen, device=dev)]
    w = D["win"][idx][:, 1:]
    wl = torch.randint(1, W + 1, (M,), generator=gen, device=dev)
    valid = (w >= 0) & (torch.arange(W, device=dev).view(1, -1) < wl.view(-1, 1))
    s = D["s"][w.clamp_min(0)]
    if variant == "clean":
        shat, rel = s / lam.sqrt(), torch.full_like(s, REL_HI)
    else:
        snr = torch.rand(M, generator=gen, device=dev) * 45 - 15
        gp = torch.rand(M, generator=gen, device=dev) * 12
        fdT = torch.rand(M, generator=gen, device=dev)
        rr, aa, vv = [], [], []
        for h, L in enumerate(CFG["taps"]):
            sl = slice(h * M // 2, (h + 1) * M // 2)
            H = gen_channel(M // 2, W + 1, L, fdT[sl], gen)[:, :W].flip(1)   # lag 1 = slot W-1
            if link is None:
                r, a, v = transmit(s[sl], basis, H, snr[sl], gp[sl], gen)
            else:                                # codeword of each window sentence's index
                r, a, v = transmit(link.words(D["tid"][w.clamp_min(0)][sl]), link, H, snr[sl], gp[sl], gen)
            rr.append(r); aa.append(a); vv.append(v)
        r, a, v = torch.cat(rr), torch.cat(aa), torch.cat(vv)
        v = v.expand(r.shape)
        if TOK == "kbr":
            if D is tr:
                pool = torch.randperm(tr["U"], generator=gen, device=dev)[:P_KB]
                shat, rel = past_tokens("kbr", r, a, v, lam, tr["us"][pool], D["tid"][w.clamp_min(0)], pool,
                                        res_var=RES_VAR)
            else:
                pool = OW_VAL[torch.randperm(len(OW_VAL), generator=gen, device=dev)[:P_KB]]
                shat, rel = past_tokens("kbr", r, a, v, lam, tr["us"][pool], res_var=RES_VAR)
        elif TOK in ("kb", "kbg", "kbx", "dfo"):
            need = torch.unique(D["tid"][w.clamp_min(0)].reshape(-1))
            if D["U"] <= P_KB:
                pool = torch.arange(D["U"], device=dev)
            else:
                extra = torch.randint(0, D["U"], (P_KB - len(need),), generator=gen, device=dev)
                pool = torch.unique(torch.cat([need, extra]))
            if link is None:
                shat, rel = past_tokens(TOK, r, a, v, lam, D["us"][pool])
            else:
                shat, rel = coded_tokens("dfo" if TOK == "dfo" else "kb", r, a, v, link.words(pool), D["us"][pool], lam)
        else:
            shat, rel = past_tokens(variant, r, a, v, lam)
    neg = torch.randint(0, D["n"], (NEG,), generator=gen, device=dev)
    return idx, neg, shat, rel, valid

def loss_of(D, b):
    idx, neg, shat, rel, valid = b
    u = net.context(shat, rel, valid)
    cidx = torch.cat([idx, neg])
    logits = net.score(u, net.cand_emb(D["sn"][cidx]))
    same = D["tid"][idx].view(-1, 1) == D["tid"][cidx].view(1, -1)
    same[torch.arange(M), torch.arange(M)] = False      # duplicates of the positive text are not negatives
    return F.cross_entropy(logits.masked_fill(same, -1e4), torch.arange(M, device=dev))

gv = torch.Generator(device=dev); gv.manual_seed(777)
VAL_N = int(os.environ.get("VAL_N", 16))
val_batches = [batch(va, gv) for _ in range(VAL_N)]
gen = torch.Generator(device=dev); gen.manual_seed(seed + 1000)
t0 = time.time(); log = []; best = (1e9, None, -1)
for it in range(steps):
    net.train()
    loss = loss_of(tr, batch(tr, gen))
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step(); sched.step()
    if (it + 1) % 500 == 0 or it == steps - 1:
        net.eval()
        with torch.no_grad():
            vl = float(np.mean([loss_of(va, b).item() for b in val_batches]))
        if vl < best[0]:
            best = (vl, copy.deepcopy(net.state_dict()), it + 1)
        log.append([it + 1, loss.item(), vl])
        print(f"{tag} it {it+1} loss {loss.item():.4f} val {vl:.4f} scale {net.logit_scale.exp().item():.1f} t {time.time()-t0:.0f}s", flush=True)
os.makedirs(CKPT, exist_ok=True)
torch.save({"state": best[1], "best_it": best[2], "best_val": best[0], "variant": variant, "W": W,
            "seed": seed, "steps": steps, "use_rel": variant not in NOREL, "aux": AUX,
            "params": sum(p.numel() for p in net.parameters())}, os.path.join(CKPT, tag + ".pt"))
with open(os.path.join(CKPT, tag + "_log.json"), "w") as f:
    json.dump(log, f)
print("saved", tag, "best it", best[2], "val", round(best[0], 4))
