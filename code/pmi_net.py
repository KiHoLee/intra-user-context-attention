"""Context prior network: attention over one user's past received sentences
that scores every candidate sentence of the shared knowledge base by an
estimate of the pointwise mutual information log p(c | past) / p(c).

Trained with InfoNCE, whose optimal critic equals that log ratio up to a term
that does not depend on the candidate, so the score adds directly to the
channel log-likelihood in the MAP detector.
"""
import math, torch, torch.nn as nn, torch.nn.functional as F
from common import CFG, lmmse_ps


class CtxPrior(nn.Module):
    def __init__(self, d=CFG["d"], D=256, layers=3, heads=4, ff=768, Wmax=CFG["Wmax"],
                 Dout=256, use_rel=True, drop=0.1, look=0, aux=0):
        super().__init__()
        self.use_rel, self.Wmax, self.look = use_rel, Wmax, look
        self.inp = nn.Linear((2 + aux) * d, D)      # aux: extra d-wide blocks in the rel part
        # token positions: lag 1..Wmax (past), -1..-look (future), plus query and null
        self.pos = nn.Embedding(Wmax + look + 3, D)
        self.query = nn.Parameter(torch.zeros(1, 1, D))
        self.null = nn.Parameter(torch.zeros(1, 1, D))
        enc = nn.TransformerEncoderLayer(D, heads, ff, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(D)
        self.out = nn.Linear(D, Dout)
        self.cand = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, Dout))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def ctx_tokens(self, shat, rel, valid):
        """shat, rel [M, J, d] for the context sentences (lags 1..W, then future
        sentences if look > 0), valid [M, J]."""
        if not self.use_rel:
            rel = torch.zeros_like(rel)
        x = self.inp(torch.cat([shat, rel], -1))
        J = x.shape[1]
        x = x + self.pos(torch.arange(J, device=x.device)).unsqueeze(0)
        M = x.shape[0]
        q = self.query.expand(M, 1, -1) + self.pos.weight[-2]
        nl = self.null.expand(M, 1, -1) + self.pos.weight[-1]
        x = torch.cat([q, nl, x], 1)
        pad = torch.cat([torch.zeros(valid.shape[0], 2, dtype=torch.bool, device=valid.device), ~valid], 1)
        return x, pad

    def context(self, shat, rel, valid):
        x, pad = self.ctx_tokens(shat, rel, valid)
        h = self.enc(x, src_key_padding_mask=pad)
        return self.out(self.norm(h[:, 0]))            # [M, Dout]

    def cand_emb(self, s_norm):                         # s_norm = s / sqrt(lam)
        return self.cand(s_norm)

    def score(self, u, g):
        """PMI estimate for every pair: [M, C]"""
        return self.logit_scale.exp().clamp(max=100) * F.normalize(u, dim=-1) @ F.normalize(g, dim=-1).T

    @torch.no_grad()
    def attention(self, shat, rel, valid):
        """last-layer attention of the query token over [query, null, context]"""
        x, pad = self.ctx_tokens(shat, rel, valid)
        for i, layer in enumerate(self.enc.layers):
            if i < len(self.enc.layers) - 1:
                x = layer(x, src_key_padding_mask=pad)
            else:
                y = layer.norm1(x)
                _, w = layer.self_attn(y, y, y, key_padding_mask=pad, need_weights=True,
                                       average_attn_weights=True)
                return w[:, 0]


def obs_features(r, a, v, lam):
    """Token content of a received sentence: per-sentence LMMSE estimate in
    whitened units and per-coordinate log(1 + SNR)."""
    shat = lmmse_ps(r, a, v, lam) / lam.sqrt()
    rel = torch.log1p(lam * a * a / v) / 5.0
    return shat, rel


REL_HI = math.log1p(1e4) / 5.0


def rel_gain(a, v, lam):
    """saturating reliability: per-coordinate LMMSE gain lam a^2 / (lam a^2 + v) in [0, 1)"""
    g = lam * a * a
    return g / (g + v)
ZF_CLIP = 4.0


@torch.no_grad()
def kb_residual_var(pool_s, bs=2048):
    """Per-coordinate residual variance of an open-world knowledge base: mean
    squared difference between every entry and its nearest other entry
    (leave-one-out), the error of snapping a new sentence to the knowledge base."""
    P = pool_s.shape[0]
    n2 = (pool_s ** 2).sum(-1)
    acc = torch.zeros(pool_s.shape[1], device=pool_s.device, dtype=pool_s.dtype)
    for i in range(0, P, bs):
        q = pool_s[i:i + bs]
        d = n2[i:i + bs, None] + n2[None, :] - 2 * q @ pool_s.T
        k = torch.arange(q.shape[0], device=q.device)
        d[k, i + k] = float("inf")
        acc += ((q - pool_s[d.argmin(-1)]) ** 2).sum(0)
    return acc / P


@torch.no_grad()
def kb_mean(r, a, v, pool_s, obs_tid=None, pool_tid=None, bs=2048, res_var=None):
    """Soft decision of a received sentence: posterior mean of its PCA
    coordinates under a uniform prior over the knowledge-base pool pool_s [P, d].
    With res_var [d], every entry is the center of a Gaussian component of that
    variance (open world): the likelihood uses v + a^2 res_var and each component
    contributes its own LMMSE update, so the estimate tends to the observation
    at high SNR. With obs_tid/pool_tid, pool entries carrying the observation's
    own text are excluded (open-world knowledge base during training)."""
    c2 = (pool_s ** 2).T
    out = []
    for i in range(0, r.shape[0], bs):
        sl = slice(i, i + bs)
        ri, ai, vi = r[sl], a[sl], v[sl]
        ve = vi if res_var is None else vi + ai * ai * res_var
        ll = (ai * ri / ve) @ pool_s.T - 0.5 * (ai ** 2 / ve) @ c2
        if obs_tid is not None:
            ll = ll.masked_fill(obs_tid[sl].view(-1, 1) == pool_tid.view(1, -1), -float("inf"))
        m = torch.softmax(ll, -1) @ pool_s
        if res_var is not None:
            g = res_var * ai / (res_var * ai * ai + vi)
            m = (1 - g * ai) * m + g * ri
        out.append(m)
    return torch.cat(out)


@torch.no_grad()
def kb_hard(r, a, v, pool_s, obs_tid=None, pool_tid=None, bs=1024):
    """Hard decision of a received sentence: the knowledge-base entry of largest
    likelihood (per-sentence ML). With obs_tid/pool_tid, entries carrying the
    observation's own text are excluded, as for the soft decision."""
    c2 = (pool_s ** 2).T
    out = []
    for i in range(0, r.shape[0], bs):
        sl = slice(i, i + bs)
        ll = (a[sl] * r[sl] / v[sl]) @ pool_s.T - 0.5 * (a[sl] ** 2 / v[sl]) @ c2
        if obs_tid is not None:
            ll = ll.masked_fill(obs_tid[sl].view(-1, 1) == pool_tid.view(1, -1), -float("inf"))
        out.append(pool_s[ll.argmax(-1)])
    return torch.cat(out)


def zf_features(r, a, lam):
    """Equalized (zero-forcing) observation in whitened units, clipped, as a
    conventional memory stores channel-decoder outputs without channel quality."""
    return (r / (a * lam.sqrt())).clamp(-ZF_CLIP, ZF_CLIP)


def past_tokens(kind, r, a, v, lam, pool_s=None, obs_tid=None, pool_tid=None, res_var=None):
    """tokens of past sentences for the context path; r, a, v [..., d]"""
    shp = r.shape
    v = v.expand(shp)                 # the noise variance does not depend on the slot
    if kind in ("kb", "kbg", "kbr"):
        m = kb_mean(r.reshape(-1, shp[-1]), a.reshape(-1, shp[-1]), v.reshape(-1, shp[-1]), pool_s,
                    None if obs_tid is None else obs_tid.reshape(-1), pool_tid,
                    res_var=res_var if kind == "kbr" else None).reshape(shp)
        return m / lam.sqrt(), (rel_gain(a, v, lam) if kind == "kbg" else torch.log1p(lam * a * a / v) / 5.0)
    if kind in ("kbx", "kbrx"):
        # combined token: soft decision as content, reliability and the per-sentence
        # LMMSE estimate (whitened) side by side in the second part
        m, rel = past_tokens(kind[:-1], r, a, v, lam, pool_s, obs_tid, pool_tid, res_var)
        return m, torch.cat([rel, obs_features(r, a, v, lam)[0]], -1)
    if kind == "zf":
        return zf_features(r, a, lam), torch.zeros_like(r)
    if kind == "dfo":                 # decided past sentence, flagged as fully reliable
        m = kb_hard(r.reshape(-1, shp[-1]), a.reshape(-1, shp[-1]), v.reshape(-1, shp[-1]), pool_s,
                    None if obs_tid is None else obs_tid.reshape(-1), pool_tid).reshape(shp)
        return m / lam.sqrt(), torch.full_like(r, REL_HI)
    return obs_features(r, a, v, lam)


@torch.no_grad()
def coded_tokens(kind, r, a, v, words_pool, us_pool, lam, bs=2048):
    """Past tokens over the coded index link (E16). The likelihood of every pool entry is
    the codeword likelihood (constant-modulus symbols, so the averaged-variance form is exact
    up to a common term); kind 'kb': soft decision = posterior mean of the entries' PCA
    coordinates with reliability log(1 + a^2 / v) / 5 per real dimension; kind 'dfo':
    the decided entry, flagged as fully reliable."""
    shp = r.shape
    v = v.expand(shp)
    r2, a2, v2 = r.reshape(-1, shp[-1]), a.reshape(-1, shp[-1]), v.reshape(-1, shp[-1])
    out = []
    for i in range(0, r2.shape[0], bs):
        ll = (a2[i:i+bs] * r2[i:i+bs] / v2[i:i+bs]) @ words_pool.T
        out.append(torch.softmax(ll, -1) @ us_pool if kind == "kb" else us_pool[ll.argmax(-1)])
    m = torch.cat(out).reshape(*shp[:-1], us_pool.shape[-1]) / lam.sqrt()
    rel = torch.log1p(a * a / v) / 5.0 if kind == "kb" else torch.full_like(m, REL_HI)
    return m, rel
