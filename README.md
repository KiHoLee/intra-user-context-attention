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

Three seeds (0, 1, 2) per learned scheme. Checkpoints go to `ckpt/`.

| Scheme | MultiWOZ (intent) | TED (sentence detection) |
|---|---|---|
| Proposed RCA | `train_intent.py kbr 8 6000 <seed>` | `train_pmi.py kb 16 6000 <seed>` |
| RCA-NR (no reliability vector) | `train_intent.py kbrn 8 6000 <seed>` | `train_pmi.py kbn 16 6000 <seed>` |
| RCA-L (LMMSE tokens) | `train_intent.py rca 8 15000 <seed>` | `train_pmi.py rca 16 15000 <seed>` |
| RCA-LN (LMMSE tokens, no reliability) | `train_intent.py norel 8 15000 <seed>` | `train_pmi.py norel 16 15000 <seed>` |
| Memory fusion | `train_intent.py zf 8 6000 <seed>` | `train_pmi.py zf 16 6000 <seed>` |
| Decision feedback (and genie for TED) | `train_intent.py clean 8 15000 <seed>` | `train_pmi.py clean 16 15000 <seed>` |
| Per-sentence | `train_intent.py ps 8 15000 <seed>` | closed form (ML detection) |

The genie context reference reuses the RCA network with the true earlier sentences.
The variants `kbrx` and `kbx` (soft decision, reliability and LMMSE estimate in one
token) were tested and are not used in the paper.

## Experiments, figures and data

| Result | Script | Data |
|---|---|---|
| Fig. 1 system diagram | (TikZ) | - |
| Fig. 2 pairwise error probability | `exp1_theory.py` | `e1_pep.csv`, `e1_const.csv`, `e1_const_int.csv` |
| Fig. 3 high-SNR context gain | `exp1b_gain.py` | `e1_gain.csv` |
| Figs. 4 and 5 intent error vs SNR (MultiWOZ, L = 1 and 8) | `exp2_snr.py woz` | `e2_woz_snr.csv` |
| Figs. 6 and 7 error ratio vs SNR (TED, L = 1 and 8) | `exp2_snr.py ted` (or parts `a` to `d`, then `merge`) | `e3_ted_snr.csv` |
| Fig. 8 normalized Doppler | `exp4_doppler.py` | `e4_doppler.csv` |
| Figs. 9 and 10 context window | `exp5_window.py` | `e5_window.csv` |
| Fig. 11 attention vs past-sentence SNR | `exp6_attention.py` | `e6_attn_rel.csv` |
| Decisions changed by the context vs the SNR of the current sentence (text of Sec. VI) | `exp9_override.py`, numbers by `e9_numbers.py` | `e9_override.csv` |
| Pilot gain and shuffled streams | `exp7_robust.py` | `e7_pilot.csv`, `e7_shuffle.csv` |
| Table IV ablation | `exp8_ablation.py`, `make_tables.py` | `e8_ablation.csv` |
| Corpus statistics | `exp0_stats.py` | `e0_lagcorr.csv`, `e0_corpus.csv` |
| SNR gains and pooled errors | `summarize.py` | `summary_snr.csv`, `summary_points.csv` |

`python code/plot_all.py` regenerates every result figure in `fig/` from `data/`
without any simulation. An error rate at an operating point is the sum of the
`errors` (or `value`) column divided by the sum of `n` over seeds and draws.

## Seeds and conventions

- Training: `seed_all(seed)` fixes the network initialization, the training draws use
  seed + 1000 and the validation draws seed 777; the checkpoint with the lowest
  validation loss is kept.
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
  f_D T_s between consecutive sentence slots (independent slots by default), and
  pilot-based LMMSE channel estimation with pilot gain G_p (6 dB by default). SNR is
  the average symbol energy over the noise variance per subcarrier.
