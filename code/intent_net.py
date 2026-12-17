"""Intent receiver for task-oriented streams (MultiWOZ user turns).

The posterior logit of every intent is the sum of two terms:
  current term : a classifier of the current received sentence alone
                 (per-sentence log-likelihood up to a constant)
  context term : attention over the same user's past received sentences
                 (log context prior up to a constant)
With no past tokens the context term reduces to a learned constant, so the
same network with W = 0 is the per-sentence receiver.
"""
import torch, torch.nn as nn
from common import CFG

N_INT = 11


class CtxIntent(nn.Module):
    def __init__(self, d=CFG["d"], D=256, layers=3, heads=4, ff=768, Wmax=CFG["Wmax"],
                 use_rel=True, drop=0.1, n_cls=N_INT, cur_rel=None, aux=0, use_null=True):
        super().__init__()
        # aux: extra d-wide blocks appended to the reliability part of every past
        # token (aux = 1 for the combined token: soft decision, reliability, LMMSE)
        self.use_rel, self.Wmax, self.use_null = use_rel, Wmax, use_null   # use_null=False: ablation without the null token
        self.cur_rel = use_rel if cur_rel is None else cur_rel   # reliability input of the current path
        self.cur = nn.Sequential(nn.Linear(2 * d, 512), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(512, 512), nn.GELU(), nn.Linear(512, n_cls))
        self.inp = nn.Linear((2 + aux) * d, D)
        self.pos = nn.Embedding(Wmax + 3, D)
        self.query = nn.Parameter(torch.zeros(1, 1, D))
        self.null = nn.Parameter(torch.zeros(1, 1, D))
        enc = nn.TransformerEncoderLayer(D, heads, ff, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(D)
        self.prior = nn.Linear(D, n_cls)

    def ctx_tokens(self, shat, rel, valid):
        if not self.use_rel:
            rel = torch.zeros_like(rel)
        x = self.inp(torch.cat([shat, rel], -1))
        J = x.shape[1]
        x = x + self.pos(torch.arange(J, device=x.device)).unsqueeze(0)
        M = x.shape[0]
        q = self.query.expand(M, 1, -1) + self.pos.weight[-2]
        nl = self.null.expand(M, 1, -1) + self.pos.weight[-1]
        pad = torch.zeros(valid.shape[0], 2, dtype=torch.bool, device=valid.device)
        if not self.use_null:
            pad = pad.clone(); pad[:, 1] = True            # the null token is masked out
        return torch.cat([q, nl, x], 1), torch.cat([pad, ~valid], 1)

    def forward(self, cur_shat, cur_rel, past_shat, past_rel, valid, parts=False):
        """cur_* [M, d]; past_* [M, J, d] (lag 1..J); valid [M, J]."""
        cr = cur_rel if self.cur_rel else torch.zeros_like(cur_rel)
        lc = self.cur(torch.cat([cur_shat, cr], -1))
        x, pad = self.ctx_tokens(past_shat, past_rel, valid)
        h = self.enc(x, src_key_padding_mask=pad)
        lp = self.prior(self.norm(h[:, 0]))
        return (lc, lp) if parts else lc + lp

    @torch.no_grad()
    def attention(self, past_shat, past_rel, valid):
        x, pad = self.ctx_tokens(past_shat, past_rel, valid)
        for i, layer in enumerate(self.enc.layers):
            if i < len(self.enc.layers) - 1:
                x = layer(x, src_key_padding_mask=pad)
            else:
                y = layer.norm1(x)
                _, w = layer.self_attn(y, y, y, key_padding_mask=pad, need_weights=True,
                                       average_attn_weights=True)
                return w[:, 0]
