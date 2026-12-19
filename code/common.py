"""Shared library for paper 18: receiver-side context attention over one
user's sentence stream on a time-varying OFDM fading channel.

Every experiment imports the constants below (single source of the main
configuration, standard item 7.8) and the device flag (standard item 2.3).
"""
import os, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.environ.get("CTX_CACHE", os.path.join(ROOT, "cache"))
DATA = os.environ.get("CTX_DATA", os.path.join(ROOT, "data"))
CKPT = os.environ.get("CTX_CKPT", os.path.join(ROOT, "ckpt"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
TED_STREAM_LEN = 32          # TED test/train streams: consecutive blocks of 32 sentences

# ---------------- main configuration ----------------
CFG = dict(
    d=384,            # embedding dimension (all-MiniLM-L6-v2)
    K=64,             # OFDM subcarriers per symbol
    n_ofdm=3,         # OFDM symbols per sentence slot: N = d/2 = K*n_ofdm complex symbols
    taps=(1, 8),      # channel classes: flat (1 tap) and frequency-selective (8 taps)
    pdp_decay=3.0,    # exponential power-delay profile p_l ~ exp(-l/pdp_decay)
    W=8,              # default context window (past sentences)
    Wmax=16,          # largest window seen in training
    Gp_db=6.0,        # pilot gain: pilot SNR = data SNR + Gp_db
    fdT=None,         # default: independent fading from sentence slot to sentence slot
    snr_train=(-15.0, 30.0),
    fdT_train=(0.0, 1.0),
)
N_SYM = CFG["d"] // 2
assert N_SYM == CFG["K"] * CFG["n_ofdm"]


def seed_all(s):
    np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


# ---------------- corpus and PCA basis ----------------
def load_split(corpus, split):
    z = np.load(os.path.join(CACHE, f"{corpus}_{split}.npz"), allow_pickle=True)
    return z["emb"], z["sid"], z["txt"]


class Basis:
    """Fixed orthonormal PCA transform shared by transmitter and receiver.
    s = U^T (e - mean); lam = per-coordinate variances (descending)."""
    def __init__(self, emb_train):
        e = torch.tensor(emb_train, dtype=torch.float64)
        self.mean = e.mean(0)
        C = torch.cov((e - self.mean).T)
        lam, U = torch.linalg.eigh(C)
        idx = torch.argsort(lam, descending=True)
        self.lam = lam[idx].clamp_min(1e-8)
        self.U = U[:, idx]
        # symbol power normalization: E|z_n|^2 averaged over n equals 1
        self.beta = math.sqrt(N_SYM / float(self.lam.sum()))
        # per-symbol mean power q_n (coordinates 2n, 2n+1 form symbol n)
        self.q = (self.beta ** 2) * (self.lam[0::2] + self.lam[1::2])

    def to(self, dev, dtype=torch.float32):
        for k in ("mean", "lam", "U", "q"):
            setattr(self, k, getattr(self, k).to(dev, dtype))
        return self

    def fwd(self, e):   # e [..., d] -> s [..., d]
        return (e - self.mean) @ self.U

    def inv(self, s):
        return s @ self.U.T + self.mean


def lag_corr(s, sid, Kmax):
    """Per-coordinate lag correlation rho_i(k), k=0..Kmax, estimated inside
    streams from PCA coordinates s [n, d] (mean removed)."""
    s = torch.as_tensor(s, dtype=torch.float64)
    sid = torch.as_tensor(sid)
    var = (s * s).mean(0)
    out = [torch.ones_like(var)]
    for k in range(1, Kmax + 1):
        same = sid[k:] == sid[:-k]
        prod = (s[k:] * s[:-k])[same].mean(0)
        out.append(prod / var)
    return torch.stack(out, 0)  # [Kmax+1, d]


def make_windows(sid, W, positions="all"):
    """Index matrix [n_t, W+1] of (current, lag1, ..., lagW) inside each stream,
    -1 where the stream has no earlier sentence."""
    sid = np.asarray(sid)
    n = len(sid)
    idx = np.full((n, W + 1), -1, dtype=np.int64)
    for j in range(W + 1):
        src = np.arange(n) - j
        ok = (src >= 0)
        ok[ok] &= sid[src[ok]] == sid[ok]
        idx[ok, j] = src[ok]
    return idx


# ---------------- channel ----------------
def pdp(L, decay=CFG["pdp_decay"]):
    p = torch.exp(-torch.arange(L, dtype=torch.float64) / decay)
    return (p / p.sum()).float()


N_SOS = 16                    # sinusoids per tap in the sum-of-sinusoids Jakes model


def gen_channel(B, T, L, fdT, gen, dev=DEVICE):
    """Frequency response H [B, T, K] of an L-tap Rayleigh channel with an
    exponential PDP over T consecutive sentence slots (constant inside a slot).
    Time variation follows Clarke/Jakes isotropic scattering through the
    sum-of-sinusoids model of Zheng and Xiao with N_SOS sinusoids per tap, so
    the tap autocorrelation across slots is approximately J0(2 pi fdT k), where
    fdT = f_D * Delta_t is the maximum Doppler shift times the slot spacing.
    fdT = None draws every slot independently (sentences far apart in time).
    fdT may be a tensor [B]."""
    K = CFG["K"]
    p = pdp(L).to(dev)
    def cn(*shape):
        return torch.complex(torch.randn(*shape, generator=gen, device=dev),
                             torch.randn(*shape, generator=gen, device=dev)) / math.sqrt(2)
    if fdT is None:
        g = cn(B, T, L)
    else:
        f = torch.as_tensor(fdT, dtype=torch.float32, device=dev)
        if f.dim() == 0: f = f.expand(B)
        f = f.view(B, 1, 1, 1)
        m = torch.arange(1, N_SOS + 1, device=dev).view(1, 1, -1, 1).float()
        th = (torch.rand(B, L, 1, 1, generator=gen, device=dev) * 2 - 1) * math.pi
        alpha = (2 * math.pi * m - math.pi + th) / (4 * N_SOS)      # one quadrant, Zheng-Xiao
        phi_i = (torch.rand(B, L, N_SOS, 1, generator=gen, device=dev) * 2 - 1) * math.pi
        phi_q = (torch.rand(B, L, N_SOS, 1, generator=gen, device=dev) * 2 - 1) * math.pi
        t = torch.arange(T, device=dev).view(1, 1, 1, -1).float()
        w = 2 * math.pi * f * t
        gi = torch.cos(w * torch.cos(alpha) + phi_i).sum(2)
        gq = torch.cos(w * torch.sin(alpha) + phi_q).sum(2)
        g = (torch.complex(gi, gq) / math.sqrt(N_SOS)).permute(0, 2, 1)   # [B, T, L]
    g = g * torch.sqrt(p)
    return torch.fft.fft(g, n=K, dim=-1)     # unit average gain per subcarrier


def transmit(s, basis, H, snr_db, Gp_db, gen):
    """s [B,T,d] PCA coordinates -> receiver statistics.
    Returns r [B,T,d] phase-aligned real observations, a [B,T,d] gains,
    v [B,T,d] effective noise variance per real dimension. snr_db, Gp_db may be
    scalars or tensors [B]."""
    B, T, d = s.shape
    dev = s.device
    K = CFG["K"]
    beta = basis.beta
    z = beta * torch.complex(s[..., 0::2], s[..., 1::2])          # [B,T,N]
    n_idx = torch.arange(N_SYM, device=dev) % K
    Hs = H[..., n_idx]                                            # [B,T,N]
    snr = 10 ** (torch.as_tensor(snr_db, dtype=torch.float32, device=dev) / 10)
    if snr.dim() == 0: snr = snr.expand(B)
    sig2 = (1.0 / snr).view(B, 1, 1) if snr.dim() == 1 else (1.0 / snr).view(B, T, 1)   # per-slot SNR [B,T]
    gp = 10 ** (torch.as_tensor(Gp_db, dtype=torch.float32, device=dev) / 10)
    if gp.dim() == 0: gp = gp.expand(B)
    sigp2 = sig2 / gp.view(B, 1, 1)                               # pilot-observation noise
    def cn(shape, var):
        return torch.complex(torch.randn(*shape, generator=gen, device=dev),
                             torch.randn(*shape, generator=gen, device=dev)) * torch.sqrt(var / 2)
    y = Hs * z + cn(Hs.shape, sig2)
    # LMMSE channel estimate from a pilot observation Hs + e, e ~ CN(0, sigp2)
    Hhat = (Hs + cn(Hs.shape, sigp2)) / (1 + sigp2)
    sige2 = sigp2 / (1 + sigp2)                                    # estimation-error variance
    mag = Hhat.abs().clamp_min(1e-12)
    rc = torch.conj(Hhat) * y / mag
    r = torch.stack([rc.real, rc.imag], -1).reshape(B, T, d)
    a = (beta * mag).repeat_interleave(2, dim=-1)
    v = ((sig2 + sige2 * basis.q.view(1, 1, -1)) / 2).repeat_interleave(2, dim=-1)
    return r, a, v


# ---------------- analytic receivers ----------------
def lmmse_ps(r, a, v, lam):
    """Per-sentence (context-free) LMMSE in the PCA basis."""
    return lam * a * r / (lam * a * a + v)


def lmmse_ctx(r, a, v, valid, lam, R):
    """Context LMMSE (training-free plug-in). r,a,v [M, W+1, d] with lag 0 =
    current sentence; valid [M, W+1] bool; R [W+1, W+1, d] Toeplitz lag
    correlations per coordinate. Returns the estimate of the lag-0 coordinates."""
    M, W1, d = r.shape
    a = a * valid.unsqueeze(-1)
    r = r * valid.unsqueeze(-1)
    # per coordinate: Cov(obs) = lam A R A + V ; Cov(s_t, obs) = lam R[0,:] A
    A = a.permute(0, 2, 1)                       # [M, d, W1]
    Rm = R.permute(2, 0, 1).unsqueeze(0)         # [1, d, W1, W1]
    lamv = lam.view(1, d, 1, 1)
    C = lamv * A.unsqueeze(-1) * Rm * A.unsqueeze(-2)
    C = C + torch.diag_embed(v.permute(0, 2, 1))
    c = lam.view(1, d, 1) * Rm[..., 0, :] * A    # [M, d, W1]
    obs = r.permute(0, 2, 1)
    x = torch.linalg.solve(C.double(), obs.double().unsqueeze(-1)).squeeze(-1)
    return (c.double() * x).sum(-1).float()


def toeplitz_R(rho, W):
    """rho [Kmax+1, d] -> R [W+1, W+1, d] with R[j,k] = rho[|j-k|]."""
    j = torch.arange(W + 1)
    D = (j.view(-1, 1) - j.view(1, -1)).abs()
    return rho[D]


# ---------------- metrics ----------------
def nmse(s_hat, s):
    return ((s_hat - s) ** 2).sum(-1) / (s ** 2).sum(-1).clamp_min(1e-12)


def retrieval_correct(e_hat, cand, cand_txt_id, true_txt_id, bs=4096):
    """Top-1 retrieval by cosine similarity among the candidate pool.
    Correct when the retrieved sentence text equals the transmitted text."""
    cand = F.normalize(cand, dim=-1)
    out = []
    for i in range(0, e_hat.shape[0], bs):
        q = F.normalize(e_hat[i:i + bs], dim=-1)
        j = (q @ cand.T).argmax(-1)
        out.append(cand_txt_id[j] == true_txt_id[i:i + bs])
    return torch.cat(out)


# ---------------- coded index link (E16, review round 2) ----------------
K_BITS = 18                   # 2^18 indices cover every unique sentence of each TED split


class CodedLink:
    """Digital link for sentence detection: the transmitter sends the knowledge-base
    index of its sentence with a binary linear code of length d = 384 (random K_BITS x d
    generator matrix, fixed seed), BPSK on every real dimension, so that each slot carries
    N_SYM unit-power QPSK symbols on the same subcarriers, with the same energy and pilots
    as the semantic link. It exposes the two fields transmit() reads (beta, q)."""
    def __init__(self, dev=DEVICE, seed=16):
        g = torch.Generator().manual_seed(seed)
        self.G = torch.randint(0, 2, (K_BITS, CFG["d"]), generator=g).to(dev, torch.float32)
        self.pw = (2 ** torch.arange(K_BITS)).to(dev)
        self.beta = 1.0 / math.sqrt(2.0)
        self.q = torch.ones(N_SYM, device=dev)

    def words(self, idx):
        """index tensor [...] -> codewords in {+1, -1}, [..., d]"""
        bits = ((idx.reshape(-1, 1).long() // self.pw) % 2).float()
        c = torch.remainder(bits @ self.G, 2.0)
        return (1.0 - 2.0 * c).reshape(*idx.shape, -1)
