# Intra-user context attention over fading channels

Code, result data and figures for a semantic receiver that interprets each received
sentence in the context of the same user's earlier received sentences, each of which
arrived over its own fading channel. The attention of the receiver spans one user's
sentences across time instead of the users of one time slot.

The repository holds what reproduces the reported results: the simulation, training
and plotting scripts (`code/`), the raw result files behind every figure and table
(`data/`), and the figure PDFs (`fig/`).

## Requirements

Python 3.12, PyTorch 2.11 (CUDA 12.8; the scripts fall back to the CPU), NumPy 2.5,
SciPy 1.18, Matplotlib 3.11, sentence-transformers 6.2 and Hugging Face datasets 5.1.
Every script selects CUDA when a GPU is available through the single device flag in
`code/common.py`.

## Data preparation

```bash
python code/prep_embed.py ted woz
```

encodes the English sentences of TED talks (`sentence-transformers/parallel-sentences-talks`,
talk order, 32-sentence streams) and the user turns of MultiWOZ 2.2 (`pfb30/multi_woz_v22`,
one stream per dialogue, the active intent as the label) with all-MiniLM-L6-v2
(d = 384) and stores them in `cache/` (or the folder named by `CTX_CACHE`).

## Training

Five seeds (0 to 4) per learned scheme, 15,000 one-cycle steps each, validation every 500
steps. Intent networks keep the checkpoint with the lowest validation error
(`SELECT=err`), detection networks the lowest validation loss. Checkpoints go to `ckpt/`
under the tag given as the last argument (`woz_int_<variant>R_s<seed>`,
`ted_pmi_<variant>R_s<seed>`); the experiments load them with `CTX_SUF=R`.

| Scheme | MultiWOZ (intent) | TED (sentence detection) |
|---|---|---|
| Proposed RCA | `SELECT=err train_intent.py kbr 8 15000 <seed> <tag>` | `train_pmi.py kb 16 15000 <seed> <tag>` |
| RCA-NR (no reliability vector) | `kbrn` | `kbn` |
| RCA-L (LMMSE tokens with reliability) | `rca` | `rca` |
| RCA-NN (null token masked) | `kbrnull` | - |
| RCA-MIX (20% unrelated pasts in training) | `kbrmix` | - |
| Memory fusion (LMMSE estimates) | `lmn` | `norel` |
| MemF-ZF (equalized observations) | `zf` | `zf` |
| Decision feedback (trained on its own decisions) | `dfo` | `dfo` |
| Genie network (true past; DF-C feeds it decisions) | `clean` | `clean` |
| Per-sentence | `ps` | closed form (ML detection) |
| Open-world RCA for the open knowledge base check | - | `kbr` |

The likelihood exponent of the HMM filter (1.0) and the scale of the linear context
term (0.5) are chosen on the validation splits by `exp10_checks.py hmm_beta` and
`lin_beta` with `choose_beta.py`, and passed to the experiments as `BETA_HMM` and
`BETA_LIN`.

## Experiments, figures and data

| Result | Script | Data |
|---|---|---|
| Fig. 1 system diagram | (TikZ) | - |
| Fig. 2 pairwise error probability | `exp1_theory.py` | `e1_pep.csv`, `e1_const.csv`, `e1_const_int.csv` |
| Figs. 3 and 4 intent error vs SNR (MultiWOZ, L = 1 and 8) | `exp2_snr.py woz` | `e2_woz_snr.csv` |
| Figs. 5 and 6 error ratio vs SNR (TED, L = 1 and 8) | `exp2_snr.py ted` (or parts `a` to `d`, then `merge`) | `e3_ted_snr.csv` |
| Fig. 7 normalized Doppler | `exp4_doppler.py` | `e4_doppler.csv` |
| Fig. 8 attention vs past-sentence SNR | `exp6_attention.py` | `e6_attn_rel.csv`, `e6_attn_null.csv` (null-token weight) |
| Context window (text) | `exp5_window.py` | `e5_window.csv` |
| High-SNR gain G_L (text of Sec. IV) | `exp1b_gain.py` | `e1_gain.csv` |
| Decisions changed by the context vs the SNR of the current sentence | `exp9_override.py`, numbers by `e9_numbers.py` | `e9_override.csv` |
| Pilot gain and shuffled streams | `exp7_robust.py` | `e7_pilot.csv`, `e7_shuffle.csv` |
| Table IV ablation | `exp8_ablation.py`, `make_tables.py` | `e8_ablation.csv` |
| Channel without fading, context margin, open knowledge base, scale choice | `exp10_checks.py awgn`, `margin`, `openkb`, `lin_beta`, `hmm_beta` | `e10_*.csv` |
| Paired-bootstrap intervals and intent switch split | `exp11_stats.py` | `e11_boot.csv`, `e11_switch.csv` |
| Corpus statistics | `exp0_stats.py` | `e0_lagcorr.csv`, `e0_corpus.csv` |
| SNR gains and pooled errors | `summarize.py`, `rev_numbers.py` | `summary_snr.csv`, `summary_points.csv` |

`python code/plot_all.py` regenerates the figures of the paper in `fig/` from `data/`
without any simulation (`plot_all.py window gain` draws the two context-window graphs
and the gain curve, whose values the paper quotes in the text). An error rate at an
operating point is the sum of the `errors` (or `value`) column divided by the sum of
`n` over seeds and draws.

## Seeds and conventions

- Training: `seed_all(seed)` fixes the network initialization, the training draws use
  seed + 1000 and the validation draws seed 777.
- Evaluation: the channel-draw seeds are fixed inside each experiment script, and
  every scheme sees the same draws at every operating point. The number of draws grows
  where errors are rare, so that the curves are smooth: on TED, at least about 8,000
  per-sentence ML errors per flat-fading point (about 32,000 from -2.5 to 10 dB) and
  about 3,000 per eight-tap point (table `NDRAW` in `exp2_snr.py`), 40 MultiWOZ draws
  per Doppler value, and 256 draws for the attention statistics. `exp2_snr.py ted`
  can be split over GPUs with the parts `a` to `d` and joined with `merge`.
- Channel: each sentence embedding is projected onto its principal basis and mapped to
  N = 192 complex symbols on K = 64 OFDM subcarriers over three OFDM symbols, with unit
  average symbol energy. The channel has L = 1 or 8 Rayleigh taps with power delay
  profile proportional to exp(-l/3), Jakes time correlation with normalized Doppler
  f_D T_slot between consecutive sentence slots (independent slots by default), and
  pilot-based LMMSE channel estimation with pilot gain G_p (6 dB by default). Sentence detection uses the exact likelihood
  with candidate-dependent noise variance; the stored soft decisions use the
  averaged-variance likelihood. SNR is
  the average symbol energy over the noise variance per subcarrier.
