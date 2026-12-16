"""All receivers compared in the paper, evaluated on a TestBed.

Intent interpretation (MultiWOZ, knowledge base = unique training turns):
    PS, HMM, DF, MemF, RCA (proposed), Genie, ablations RCA-L, RCA-LN
Sentence detection (TED, knowledge base = unique test sentences):
    ML, LinCtx, DF, MemF, RCA (proposed), Genie, ablations RCA-L, RCA-LN
Every receiver sees the same received observations (r, a, v). The current
sentence always enters through the same path, so the schemes differ only in
how they use the same user's past sentences.
Labels are shared with plot_all.py through LABELS.
"""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from evalib import *
from intent_net import CtxIntent, N_INT
from pmi_net import rel_gain, kb_residual_var, CtxPrior, obs_features, past_tokens, kb_mean, REL_HI

LABELS = {"PS": "Per-sentence", "ML": "Per-sentence ML", "HMM": "HMM filter", "LinCtx": "Linear context",
          "DF": "Decision feedback", "MemF": "Memory fusion", "RCA": "Proposed RCA", "Genie": "Genie context",
          "RCA-L": "RCA, LMMSE tokens", "RCA-LN": "RCA, LMMSE tokens, no reliability"}
# checkpoint variant behind each learned scheme, and the past-token type it reads
NET_OF = {"RCA": ("kb", "kb"), "MemF": ("zf", "zf"), "RCA-L": ("rca", "lmmse"), "RCA-LN": ("norel", "lmmse"),
          "DF": ("clean", "df"), "Genie": ("kb", "genie")}
# Genie context: the proposed network itself, whose earlier tokens carry the true
# sentences with the reliability they were actually received with. Decision
# feedback keeps its own network trained on the clean past.


@torch.no_grad()
def ml_detect(pool_s, r, a, v, bs=2048):
    """per-sentence ML detection of the sentence from a candidate pool"""
    c2 = (pool_s ** 2).T
    return torch.cat([((a[i:i+bs] * r[i:i+bs] / v[i:i+bs]) @ pool_s.T
                       - 0.5 * (a[i:i+bs] ** 2 / v[i:i+bs]) @ c2).argmax(-1) for i in range(0, r.shape[0], bs)])


def _ckpt(name):
    return torch.load(os.path.join(CKPT, name + ".pt"), map_location=DEVICE)


def load_intent(name):
    ck = _ckpt(name)
    net = CtxIntent(use_rel=ck["use_rel"], Wmax=ck["Wn"], cur_rel=ck.get("cur_rel", ck["use_rel"]),
                    aux=ck.get("aux", 0)).to(DEVICE)
    net.load_state_dict(ck["state"]); net.eval()
    return net, ck


def load_prior(name):
    ck = _ckpt(name)
    net = CtxPrior(use_rel=ck["use_rel"], Wmax=ck["W"], aux=ck.get("aux", 0)).to(DEVICE)
    net.load_state_dict(ck["state"]); net.eval()
    return net, ck


class _Base:
    def tokens(self, kind, r, a, v):
        """per-sentence past tokens (shat, rel), each [n, d]"""
        tb, lam = self.tb, self.tb.lam
        if kind == "lmmse":
            return obs_features(r, a, v, lam)
        if kind in ("kb", "kbg"):
            return past_tokens(kind, r, a, v, lam, self.pool)
        if kind in ("kbr", "kbrx"):
            if getattr(self, "res_var", None) is None:
                self.res_var = kb_residual_var(self.pool)
            return past_tokens(kind, r, a, v, lam, self.pool, res_var=self.res_var)
        if kind == "kbx":
            return past_tokens(kind, r, a, v, lam, self.pool)
        if kind == "zf":
            return past_tokens("zf", r, a, v, lam)
        hi = torch.full_like(r, REL_HI)
        if kind == "df":
            return self.pool[ml_detect(self.pool, r, a, v)] / lam.sqrt(), hi
        if kind == "genie":
            # the genie replaces the content of every earlier token by the true
            # sentence and keeps the reliability that sentence was received with
            return tb.s / lam.sqrt(), obs_features(r, a, v, lam)[1]
        if kind == "geniex":
            # combined token of the genie: true sentence as content and as estimate
            return tb.s / lam.sqrt(), torch.cat([obs_features(r, a, v, lam)[1], tb.s / lam.sqrt()], -1)
        if kind == "genieg":
            return tb.s / lam.sqrt(), rel_gain(a, v.expand(r.shape), lam)
        raise ValueError(kind)


class IntentEval(_Base):
    """MultiWOZ intent receivers for one training seed."""
    # open-world knowledge base: the proposed receiver and the genie use the
    # Gaussian-mixture soft decision (kbr); every other mapping is shared
    NET = dict(NET_OF, RCA=("kbr", "kbr"), Genie=("kbr", "genie"), **{"RCA-X": ("kbrx", "kbrx")})

    def __init__(self, tb, seed, shuffle=False, keys=("ps", "rca", "norel", "clean", "kbr", "zf")):
        self.tb = tb
        z = np.load(os.path.join(CACHE, "woz_test.npz"), allow_pickle=True)
        lab = z["lab"]
        if shuffle:
            lab = lab[np.random.default_rng(0).permutation(len(lab))]
        self.lab = torch.tensor(lab, device=DEVICE)
        ztr = np.load(os.path.join(CACHE, "woz_train.npz"), allow_pickle=True)
        ltr, sdtr = ztr["lab"], ztr["sid"]
        A = np.ones((N_INT, N_INT)); p0 = np.ones(N_INT)
        for i in range(len(ltr)):
            if i == 0 or sdtr[i] != sdtr[i - 1]: p0[ltr[i]] += 1
            else: A[ltr[i - 1], ltr[i]] += 1
        self.logA = torch.tensor(np.log(A / A.sum(1, keepdims=True)), device=DEVICE, dtype=torch.float32)
        self.logp0 = torch.tensor(np.log(p0 / p0.sum()), device=DEVICE, dtype=torch.float32)
        marg = np.bincount(ltr, minlength=N_INT) + 1.0
        self.logmarg = torch.tensor(np.log(marg / marg.sum()), device=DEVICE, dtype=torch.float32)
        # knowledge base: unique training turns (open world for the test turns)
        _, first = np.unique(ztr["txt"].astype(str), return_index=True)
        self.pool = tb.basis.fwd(torch.tensor(ztr["emb"][first], device=DEVICE))
        self.nets = {k: load_intent(f"woz_int_{k}_s{seed}") for k in keys}

    @torch.no_grad()
    def run(self, key, cur, past, W):
        """cur = (shat, rel) of the current sentence, past = per-sentence tokens"""
        net, ck = self.nets[key]
        tb = self.tb
        Wn = min(max(W, 1), ck["Wn"])
        sw, valid = tb.windowed(past[0], Wn); rw, _ = tb.windowed(past[1], Wn)
        if W == 0:
            valid = valid.clone(); valid[:, 1:] = False
        return torch.cat([net(cur[0][i:i+4096], cur[1][i:i+4096], sw[i:i+4096, 1:], rw[i:i+4096, 1:],
                              valid[i:i+4096, 1:]) for i in range(0, tb.n, 4096)])

    @torch.no_grad()
    def hmm(self, lpost):
        """forward filter over each dialogue; the per-turn log-likelihood is the
        per-sentence log posterior minus the log marginal intent prior"""
        lc = torch.log_softmax(lpost, -1) - self.logmarg
        pos = self.tb.pos
        la = torch.empty_like(lc)
        for p in range(int(pos.max()) + 1):
            idx = torch.nonzero(pos == p).squeeze(1)
            if p == 0:
                x = self.logp0 + lc[idx]
            else:
                x = lc[idx] + torch.logsumexp(la[idx - 1].unsqueeze(-1) + self.logA.unsqueeze(0), 1)
            la[idx] = x - torch.logsumexp(x, -1, keepdim=True)
        return la

    W = 8                                        # trained context window (turns)

    def all_schemes(self, r, a, v, W=None, schemes=None):
        W = self.W if W is None else W
        want = schemes or ["PS", "HMM", "DF", "MemF", "RCA", "Genie", "RCA-L", "RCA-LN"]
        cur = obs_features(r, a, v, self.tb.lam)
        res, toks = {}, {}
        if "PS" in want or "HMM" in want:
            res["PS"] = self.run("ps", cur, cur, 0)
            if "HMM" in want: res["HMM"] = self.hmm(res["PS"])
        for k in want:
            if k in self.NET:
                key, kind = self.NET[k]
                if kind not in toks: toks[kind] = self.tokens(kind, r, a, v)
                res[k] = self.run(key, cur, toks[kind], W)
        return {k: (x.argmax(-1) != self.lab).float() for k, x in res.items() if k in want}


class SentenceEval(_Base):
    """TED sentence detection receivers for one training seed."""
    NET = NET_OF                                 # closed-world knowledge base

    def __init__(self, tb, seed, keys=("rca", "norel", "clean", "kb", "zf")):
        self.tb = tb
        self.pool = tb.cand_s                    # shared knowledge base = candidate pool
        self.nets = {k: load_prior(f"ted_pmi_{k}_s{seed}") for k in keys}
        self.g = {k: n[0].cand_emb(tb.cand_s / tb.lam.sqrt()).detach() for k, n in self.nets.items()}

    @torch.no_grad()
    def ctx_u(self, key, past, W):
        tb = self.tb; net = self.nets[key][0]
        sw, valid = tb.windowed(past[0], W); rw, _ = tb.windowed(past[1], W)
        return torch.cat([net.context(sw[i:i+4096, 1:], rw[i:i+4096, 1:], valid[i:i+4096, 1:])
                          for i in range(0, tb.n, 4096)])

    W = 16                                       # trained context window (sentences)
    # seed-independent quantities of one channel draw, shared by the evaluators of
    # all training seeds: likelihood matrix, ML decisions, linear prior, tokens
    _shared = {}

    @torch.no_grad()
    def _prep(self, r, a, v, W, want):
        key = (id(self.tb), r.data_ptr(), W, float(r.sum()), float(a.sum()), float(v.sum()))
        c = SentenceEval._shared
        if c.get("key") != key:
            c.clear(); c["key"] = key
            tb = self.tb; cs = tb.cand_s; c2 = (cs ** 2).T
            LL = torch.empty(tb.n, cs.shape[0], device=DEVICE)
            for i in range(0, tb.n, 2048):
                sl = slice(i, i + 2048)
                LL[sl] = (a[sl] * r[sl] / v[sl]) @ cs.T - 0.5 * (a[sl] ** 2 / v[sl]) @ c2
            c["LL"] = LL
            c["ML"] = torch.cat([LL[i:i+4096].argmax(-1) for i in range(0, tb.n, 4096)])
        tb = self.tb; lam = tb.lam
        if "LinCtx" in want and "lin" not in c:
            c["lin"] = tb.linear_prior(r, a, v, W)
        for k in want:
            kind = self.NET.get(k, (None, None))[1]
            if kind is None or ("tok", kind) in c:
                continue
            if kind in ("kb", "kbg", "kbx"):      # soft decisions from the shared likelihood matrix
                m = torch.cat([torch.softmax(c["LL"][i:i+2048], -1) @ tb.cand_s for i in range(0, tb.n, 2048)])
                rel = rel_gain(a, v.expand(r.shape), lam) if kind == "kbg" else obs_features(r, a, v, lam)[1]
                if kind == "kbx":
                    rel = torch.cat([rel, obs_features(r, a, v, lam)[0]], -1)
                c[("tok", kind)] = (m / lam.sqrt(), rel)
            elif kind == "df":
                c[("tok", kind)] = (tb.cand_s[c["ML"]] / lam.sqrt(), torch.full_like(r, REL_HI))
            else:
                c[("tok", kind)] = self.tokens(kind, r, a, v)
        return c

    @torch.no_grad()
    def detect_with(self, LL, prior=None, bs=2048):
        """argmax of the shared likelihood plus a context term;
        prior: None, ('net', key, u) or ('lin', m, P)"""
        tb = self.tb; cs = tb.cand_s; lam = tb.lam; c2 = (cs ** 2).T
        out = []
        for i in range(0, tb.n, bs):
            sl = slice(i, i + bs)
            sc = LL[sl]
            if prior is not None and prior[0] == "net":
                sc = sc + self.nets[prior[1]][0].score(prior[2][sl], self.g[prior[1]])
            elif prior is not None and prior[0] == "lin":
                ip = 1.0 / prior[2][sl]
                sc = sc - 0.5 * (-2 * (prior[1][sl] * ip) @ cs.T + (ip - 1.0 / lam) @ c2)
            out.append(sc.argmax(-1))
        return torch.cat(out)

    def all_schemes(self, r, a, v, W=None, schemes=None):
        W = self.W if W is None else W
        tb = self.tb
        want = schemes or ["ML", "LinCtx", "DF", "MemF", "RCA", "Genie", "RCA-L", "RCA-LN"]
        c = self._prep(r, a, v, W, want)
        res = {"ML": c["ML"]}
        if "LinCtx" in want:
            res["LinCtx"] = self.detect_with(c["LL"], ("lin",) + tuple(c["lin"]))
        for k in want:
            if k in self.NET:
                key, kind = self.NET[k]
                res[k] = self.detect_with(c["LL"], ("net", key, self.ctx_u(key, c[("tok", kind)], W)))
        en = torch.nn.functional.normalize(tb.e, dim=-1)
        out = {}
        for k, j in res.items():
            if k in want:
                out[k] = (tb.cand_id[j] != tb.true_id).float()
                out[k + "_cos"] = (tb.cand_n[j] * en).sum(-1)
        return out
