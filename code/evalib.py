"""Evaluation helpers shared by the experiment scripts."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *


class TestBed:
    def __init__(self, corpus, split="test", shuffle=False, dev=DEVICE):
        self.dev = dev
        emb_tr, sid_tr, _ = load_split(corpus, "train")
        self.basis = Basis(emb_tr)
        s_tr = self.basis.fwd(torch.tensor(emb_tr, dtype=torch.float64))
        self.rho = lag_corr(s_tr, sid_tr, CFG["Wmax"]).float().to(dev)
        self.basis.to(dev)
        self.lam = self.basis.lam
        emb, sid, txt = load_split(corpus, split)
        if shuffle:                      # destroy the discourse order, keep the stream layout
            perm = np.random.default_rng(0).permutation(len(emb))
            emb, txt = emb[perm], txt[perm]
        u_txt, inv = np.unique(txt.astype(str), return_inverse=True)
        first = np.zeros(len(u_txt), dtype=np.int64)
        first[inv[::-1]] = np.arange(len(inv))[::-1]
        self.cand_e = torch.tensor(emb[first], device=dev)
        self.cand_s = self.basis.fwd(self.cand_e)
        self.cand_n = torch.nn.functional.normalize(self.cand_e, dim=-1)
        self.true_id = torch.tensor(inv, device=dev)
        self.cand_id = torch.arange(len(u_txt), device=dev)
        self.e = torch.tensor(emb, device=dev)
        self.s = self.basis.fwd(self.e)
        self.sid = sid
        sid_t = torch.tensor(sid, device=dev)
        pos = np.zeros(len(sid), dtype=np.int64)
        for i in range(1, len(sid)):
            pos[i] = pos[i - 1] + 1 if sid[i] == sid[i - 1] else 0
        self.pos = torch.tensor(pos, device=dev)
        self.sid_t = sid_t
        self.nS, self.T = int(sid_t.max()) + 1, int(pos.max()) + 1
        self.win = torch.tensor(make_windows(sid, CFG["Wmax"]), device=dev)
        self.n = len(emb)

    def channel(self, L, snr_db, fdT=CFG["fdT"], Gp_db=CFG["Gp_db"], seed=1, gain=None, shadow_db=0.0):
        """gain: flat channel of fixed power |H|^2 = gain with a random phase per slot (L ignored),
        the conditional channel of a flat Rayleigh slot whose power gain is gain (E14/E15 checks);
        shadow_db: per-slot SNR offset ~ N(0, shadow_db^2) dB around snr_db (large-scale variation)"""
        gen = torch.Generator(device=self.dev); gen.manual_seed(seed)
        if L == 0 or gain is not None:   # no fading (AWGN) or fixed gain: random phase per slot
            ph = torch.rand(self.nS, self.T, 1, generator=gen, device=self.dev) * 2 * math.pi
            amp = 1.0 if gain is None else math.sqrt(gain)
            H = torch.polar(torch.full((self.nS, self.T, CFG["K"]), amp, device=self.dev), ph.expand(-1, -1, CFG["K"]))
        else:
            H = gen_channel(self.nS, self.T, L, fdT, gen)
        Hs = H[self.sid_t, self.pos].unsqueeze(1)
        if shadow_db > 0:
            off = torch.randn(self.nS, self.T, generator=gen, device=self.dev) * shadow_db
            snr_db = snr_db + off[self.sid_t, self.pos]             # per-sentence SNR [n]
        r, a, v = transmit(self.s.unsqueeze(1), self.basis, Hs, snr_db, Gp_db, gen)
        if shadow_db > 0:
            snr_db = float(snr_db.mean())                          # nominal value for the exact likelihood
        # noise and channel-estimation error variance of this draw, for the exact likelihood
        sig2 = 10 ** (-snr_db / 10); sigp2 = sig2 / 10 ** (Gp_db / 10)
        self.noise = (sig2, sigp2 / (1 + sigp2))
        return r[:, 0], a[:, 0], v[:, 0]

    def exact_ll(self, r, a, pool_s, bs=2048):
        """exact log-likelihood of every pool entry: given the symbol z, the
        aligned noise is Gaussian with variance sigma^2 + sigma_e^2 |z|^2, so each
        candidate has its own variance; returns [n, P] up to a common constant"""
        sig2, sige2 = self.noise
        b2 = self.basis.beta ** 2
        vc = ((sig2 + sige2 * b2 * (pool_s[:, 0::2] ** 2 + pool_s[:, 1::2] ** 2)) / 2).repeat_interleave(2, dim=-1)
        ivc = 1.0 / vc
        A, B, C = (pool_s * ivc).T, (pool_s ** 2 * ivc).T, ivc.T
        lv = 0.5 * torch.log(vc).sum(-1)
        return torch.cat([(a[i:i+bs] * r[i:i+bs]) @ A - 0.5 * (a[i:i+bs] ** 2) @ B
                          - 0.5 * (r[i:i+bs] ** 2) @ C - lv for i in range(0, r.shape[0], bs)])

    def windowed(self, x, W):
        w = self.win[:, :W + 1]
        return x[w.clamp_min(0)], w >= 0

    # ---- receivers ----
    def ps_lmmse(self, r, a, v):
        return lmmse_ps(r, a, v, self.lam)

    def ctx_lmmse(self, r, a, v, W, bs=4096):
        R = toeplitz_R(self.rho, W)
        (rw, valid), (aw, _), (vw, _) = self.windowed(r, W), self.windowed(a, W), self.windowed(v, W)
        return torch.cat([lmmse_ctx(rw[i:i+bs], aw[i:i+bs], vw[i:i+bs], valid[i:i+bs], self.lam, R)
                          for i in range(0, self.n, bs)])

    def decide(self, s_hat, bs=4096):
        """cosine top-1 retrieval -> index into candidate pool"""
        q = torch.nn.functional.normalize(self.basis.inv(s_hat), dim=-1)
        return torch.cat([(q[i:i+bs] @ self.cand_n.T).argmax(-1) for i in range(0, q.shape[0], bs)])

    def linear_prior(self, r, a, v, W, bs=4096):
        """Gaussian context prior from the past only (lags 1..W): per-coordinate
        predictive mean m and variance P of the current PCA coordinates."""
        lam = self.lam
        R = toeplitz_R(self.rho, W)
        (rw, valid), (aw, _), (vw, _) = self.windowed(r, W), self.windowed(a, W), self.windowed(v, W)
        ms, Ps = [], []
        for i in range(0, self.n, bs):
            sl = slice(i, i + bs)
            aa = (aw[sl, 1:] * valid[sl, 1:].unsqueeze(-1)).permute(0, 2, 1)
            rr = (rw[sl, 1:] * valid[sl, 1:].unsqueeze(-1)).permute(0, 2, 1)
            C = lam.view(1, -1, 1, 1) * aa.unsqueeze(-1) * R[1:, 1:].permute(2, 0, 1).unsqueeze(0) * aa.unsqueeze(-2)
            C = C + torch.diag_embed(vw[sl, 1:].permute(0, 2, 1))
            c = lam.view(1, -1, 1) * R[0, 1:].T.unsqueeze(0) * aa
            x = torch.linalg.solve(C.double(), rr.double().unsqueeze(-1)).squeeze(-1)
            y = torch.linalg.solve(C.double(), c.double().unsqueeze(-1)).squeeze(-1)
            ms.append((c.double() * x).sum(-1).float())
            Ps.append((lam.double() - (c.double() * y).sum(-1)).float().clamp_min(1e-8))
        return torch.cat(ms), torch.cat(Ps)

    # ---- metrics ----
    def metrics(self, s_hat, mask=None):
        m = torch.ones(self.n, dtype=torch.bool, device=self.dev) if mask is None else mask
        nm = nmse(s_hat[m], self.s[m])
        e_hat = self.basis.inv(s_hat[m])
        cos = torch.nn.functional.cosine_similarity(e_hat, self.e[m], dim=-1)
        j = self.decide(s_hat[m])
        err = (self.cand_id[j] != self.true_id[m]).float()
        return dict(nmse_db=10 * torch.log10(nm.mean()).item(), cos=cos.mean().item(),
                    ser=err.mean().item(), n=int(m.sum()))


