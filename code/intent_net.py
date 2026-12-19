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
                 use_rel=True, drop=0.1, n_cls=N_INT, cur_rel=None, aux=0, use_null=True,
                 cur_query=False, cur_kb=False, early=False):
        super().__init__()
        # aux: extra d-wide blocks appended to the reliability part of every past
        # token (aux = 1 for the combined token: soft decision, reliability, LMMSE)
        self.use_rel, self.Wmax, self.use_null = use_rel, Wmax, use_null   # use_null=False: ablation without the null token
        # cur_query=True (RCA-Q): the query token is built from the current sentence's own
        # token (soft decision and reliability, same projection as the past tokens), so the
        # attention compares the current reception with every earlier one
        self.cur_query = cur_query
        # cur_kb=True (control): the current path also reads the current sentence's soft
        # decision over the knowledge base, with the query left constant
        self.cur_kb = cur_kb
        self.cur_rel = use_rel if cur_rel is None else cur_rel   # reliability input of the current path
        # early=True (EF, early fusion): no separate current path and no additive split. The current
        # turn enters the encoder as one more token (its LMMSE estimate, reliability and knowledge-base
        # soft decision with reliability), and the fixed learned query reads the joint sequence, so the
        # past tokens can attend to the current one in every layer. The output is the query state alone.
        self.early = early
        if early:
            # two-layer embedding of the current token, so EF has at least the parameters of RCA
            self.cin = nn.Sequential(nn.Linear(4 * d, 512), nn.GELU(), nn.Dropout(drop), nn.Linear(512, D))
        else:
          self.cur = nn.Sequential(nn.Linear((3 if cur_kb else 2) * d, 512), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(512, 512), nn.GELU(), nn.Linear(512, n_cls))
        self.inp = nn.Linear((2 + aux) * d, D)
        self.pos = nn.Embedding(Wmax + 3, D)
        self.query = nn.Parameter(torch.zeros(1, 1, D))
        self.null = nn.Parameter(torch.zeros(1, 1, D))
        enc = nn.TransformerEncoderLayer(D, heads, ff, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(D)
        self.prior = nn.Linear(D, n_cls)

    def ctx_tokens(self, shat, rel, valid, qtok=None, ctok=None):
        if not self.use_rel:
            rel = torch.zeros_like(rel)
        x = self.inp(torch.cat([shat, rel], -1))
        J = x.shape[1]
        x = x + self.pos(torch.arange(J, device=x.device)).unsqueeze(0)
        M = x.shape[0]
        q = self.query.expand(M, 1, -1) + self.pos.weight[-2]
        if self.cur_query:
            qs, qr = qtok
            if not self.use_rel:
                qr = torch.zeros_like(qr)
            q = q + self.inp(torch.cat([qs, qr], -1)).unsqueeze(1)
        nl = self.null.expand(M, 1, -1) + self.pos.weight[-1]
        pad = torch.zeros(valid.shape[0], 2, dtype=torch.bool, device=valid.device)
        if self.early:                                   # current token, position embedding of lag 0
            ct = self.cin(ctok).unsqueeze(1) + self.pos.weight[-3]
            nl = torch.cat([nl, ct], 1)
            pad = torch.zeros(valid.shape[0], 3, dtype=torch.bool, device=valid.device)
        if not self.use_null:
            pad = pad.clone(); pad[:, 1] = True            # the null token is masked out
        return torch.cat([q, nl, x], 1), torch.cat([pad, ~valid], 1)

    def forward(self, cur_shat, cur_rel, past_shat, past_rel, valid, parts=False, cur_tok=None):
        """cur_* [M, d]; past_* [M, J, d] (lag 1..J); valid [M, J]."""
        cr = cur_rel if self.cur_rel else torch.zeros_like(cur_rel)
        if self.early:
            ctok = torch.cat([cur_shat, cr, cur_tok[0], cur_tok[1]], -1)
            x, pad = self.ctx_tokens(past_shat, past_rel, valid, None, ctok)
            h = self.enc(x, src_key_padding_mask=pad)
            lp = self.prior(self.norm(h[:, 0]))
            return (torch.zeros_like(lp), lp) if parts else lp
        lc = self.cur(torch.cat([cur_shat, cr] + ([cur_tok[0]] if self.cur_kb else []), -1))
        x, pad = self.ctx_tokens(past_shat, past_rel, valid, cur_tok)
        h = self.enc(x, src_key_padding_mask=pad)
        lp = self.prior(self.norm(h[:, 0]))
        return (lc, lp) if parts else lc + lp

    @torch.no_grad()
    def attention(self, past_shat, past_rel, valid, cur_tok=None):
        x, pad = self.ctx_tokens(past_shat, past_rel, valid, cur_tok)
        for i, layer in enumerate(self.enc.layers):
            if i < len(self.enc.layers) - 1:
                x = layer(x, src_key_padding_mask=pad)
            else:
                y = layer.norm1(x)
                _, w = layer.self_attn(y, y, y, key_padding_mask=pad, need_weights=True,
                                       average_attn_weights=True)
                return w[:, 0]
