# Intra-user context attention over fading channels

Code and result data for a semantic receiver that interprets each received
sentence in the context of the same user's earlier received sentences, each of which
arrived over its own fading channel. The attention of the receiver spans one user's
sentences across time instead of the users of one time slot.

The repository holds what reproduces the reported results: the simulation, training
and plotting scripts (`code/`) and the raw result files behind every figure and table
(`data/`). The figures themselves are not included; the plotting script writes them
into `fig/` when run.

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
| MemF-Q, DF-Q (memory fusion and decision feedback tokens with the current-turn query) | `lmnq`, `dfoq` | - |
| Proposed RCA (intents: current-turn query) | `SELECT=err VAL_N=64 train_intent.py kbrq 8 15000 <seed> <tag>` | `train_pmi.py kb 16 15000 <seed> <tag>` |
| RCA-FQ (fixed query, soft decision of the current turn in the current input) | `kbrk` | - |
| RCA-NR (no reliability vector in the tokens) | `kbrqn` | `kbn` |
| RCA-L (LMMSE tokens with reliability) | `rcaq` | `rca` |
| RCA-NN (null token masked) | `kbrqnull` | - |
| RCA-MIX (20% unrelated pasts in training) | `kbrqmix` | - |
| Memory fusion (LMMSE estimates) | `lmnk` | `norel` |
| MemF-ZF (equalized observations) | `zfk` | `zf` |
| Decision feedback (trained on its own decisions) | `dfok` | `dfo` |
| Genie network (true past) / DF-C (decisions fed to a network trained on true pasts) | `dfck` | `clean` |
| Per-sentence (the RCA intent network with an empty past) | `kbrq0` | closed form (ML detection) |
| Open-world RCA for the open knowledge base check | - | `kbr` |

On MultiWOZ every learned scheme receives the LMMSE estimate, the reliability and the
knowledge-base soft decision of the current turn: RCA and its `kbrq*` variants through the
current input (LMMSE estimate and reliability) and the attention query (soft-decision token),
the fixed-query schemes (`*k`) through a three-block current input. The HMM filter uses the
posterior of the per-sentence network `kbrq0`. `code/run_q.sh`, `code/run_q2.sh` and `code/run_e15_train.sh` train
these networks (five seeds each); `exp15_dialogue.py` and `exp15_extra.py` evaluate them.
The older MultiWOZ variants (`kbr`, `kbrn`, `lmn`, `dfo`, `ps`, ...) belong to the first
submission and to the diagnostic run `exp12_query.py`; the paper reports `exp14_dialogue.py`.

The likelihood exponent of the HMM filter (1.0; `exp15_dialogue.py` part `v` chooses it per SNR on validation draws, `e15_hmmbeta.csv`) and the scale of the linear context
term (0.5) are chosen on the validation splits by `exp10_checks.py hmm_beta` and
`lin_beta` with `choose_beta.py`, and passed to the experiments as `BETA_HMM` and
`BETA_LIN`.

## Experiments, figures and data

The dialogue statistics (`e15_stats.py`, `e17_stats.py`) need only the dialogue ids and intent labels of the 7,372 test turns, shipped as `data/woz_test_dialogues.npz` (`sid`, `lab`), so every interval in the text reruns on a CPU without the corpus or the encoder: `python code/e17_stats.py a i s`.

| Result | Script | Data |
|---|---|---|
| Fig. 1 system diagram (not included) | - | - |
| Fig. 2 pairwise error probability | `exp1_theory.py` | `e1_pep.csv`, `e1_const.csv`, `e1_const_int.csv` |
| Figs. 3 and 4 intent error vs SNR (MultiWOZ, L = 1 and 8), paired dialogue bootstrap | `exp15_dialogue.py` part `a`, `e15_stats.py a` | `e15_snr.csv`, `e15_turns_a.npz`, `e15_boot_a.csv` |
| Fig. 5 error ratio vs SNR (TED, L = 1; L = 8 written to `fig/fig_ted_L8.pdf` by `plot_all.py ted`, quoted in the text) | `exp2_snr.py ted` (or parts `a` to `d`, then `merge`) | `e3_ted_snr.csv` |
| Fig. 6 normalized Doppler (MultiWOZ) | `exp14_dialogue.py` part `g`, MemF-Q and DF-Q by `exp15_extra.py` part `g` | `e14_doppler.csv`, `e15x_doppler.csv` (fdT = -1: independent slots) |
| Proposition 2 on talks: error over a fixed gain x/rho at average SNR rho, and the predicted Rayleigh error | `exp15_talks.py`, `e15_talks_area.py` | `e15_talks_gain.csv`, `e15_talks_area.csv` |
| Talks under Doppler (text) | `exp4_doppler.py` | `e4_doppler.csv` |
| Attention vs past-sentence SNR on talks (text) | `exp6_attention.py` | `e6_attn_rel.csv`, `e6_attn_null.csv` |
| Dialogue attention by intent and null weight, all seeds (text) | `exp15_dialogue.py` part `e` | `e15_attn.csv`, `e15_null.csv` |
| Context window on talks (text) | `exp5_window.py` | `e5_window.csv` |
| High-SNR gain G_L (text of Sec. IV) | `exp1b_gain.py` | `e1_gain.csv` |
| Decisions changed by the context vs the SNR of the current sentence | `exp9_override.py`, numbers by `e9_numbers.py` | `e9_override.csv` |
| Pilot gain and shuffled streams (talks) | `exp7_robust.py` | `e7_pilot.csv`, `e7_shuffle.csv` |
| Table III ablation, dialogue columns | `exp14_dialogue.py` part `f`; MemF-Q and DF-Q rows from `exp15_dialogue.py` part `a` | `e14_ablation.csv`, `e15_snr.csv` |
| Table III ablation, talk columns | `exp8_ablation.py`, `make_tables.py` | `e8_ablation.csv` |
| Dialogues: switching and repeated intents, no fading, with bootstrap | `exp15_dialogue.py` parts `a`, `i`, `e15_stats.py a i` | `e15_snr.csv`, `e15_awgn.csv`, `e15_boot_*.csv` |
| Dialogues with unequal slot SNRs (per-turn offset N(0, 8^2) dB, networks retrained with `CTX_SUF=S`) | `run_e15_train.sh`, `exp15_dialogue.py` part `s`, `e15_stats.py s` | `e15_shadow.csv`, `e15_turns_s.npz`, `e15_boot_s.csv` |
| Dialogues: shuffled streams, pilot gain, context window | `exp14_dialogue.py` parts `c`, `d`, `h`; MemF-Q and DF-Q by `exp15_extra.py` parts `c`, `d`, `h` | `e14_shuffle.csv`, `e14_pilot.csv`, `e14_window.csv`, `e15x_*.csv` |
| Outage of an ideally coded sentence index (text) | `exp13_outage.py` | printed, from `e3_ted_snr.csv` |
| Coded sentence index on talks (random binary linear code, 18 information bits, length 384, BPSK per real dimension; ML and context decoding over the knowledge base; L = 0, 1, 8; text of Sec. VI-E) | `run_e16.sh` (trains `ted_pmi_{kb,kbn,dfo}cR` with `CTX_LINK=coded`), `exp16_coded.py`, `e16_stats.py` | `e16_coded.csv`, `e16_turns.npz`, `e16_stats.csv` |
| Early fusion EF on dialogues (current turn as one more encoder token, fixed query, no current term; text of Sec. VI-B and Table II) and hierarchical seed-by-dialogue bootstrap of every dialogue interval in the text | `run_e17.sh` (trains `woz_int_kbrefR`), `exp17_early.py`, `e17_stats.py` | `e17_snr.csv`, `e17_awgn.csv`, `e17_turns_{a,i}.npz`, `e17_hboot_{a,i,s}.csv` |
| Channel without fading, context margin, open knowledge base, scale choice | `exp10_checks.py awgn`, `margin`, `openkb`, `lin_beta`, `hmm_beta` | `e10_*.csv` |
| Superseded runs, not quoted in the paper (first submission, E11, diagnostic query variants E12, E14 error-vs-SNR re-evaluated by E15) | `exp2_snr.py`, `exp11_stats.py`, `exp12_query.py`, `exp14_dialogue.py` part `a` | `data/superseded/` |
| Corpus statistics | `exp0_stats.py` | `e0_lagcorr.csv`, `e0_corpus.csv` |
| SNR gains at a target error and pooled errors (dialogues from `e15_snr.csv`, RCA = `RCA-Q`, per-sentence = `RCA-Q0`; RCA saves 4.40 and 2.61 dB at error 0.3) | `summarize.py` | `summary_snr.csv`, `summary_points.csv` |

In the `e14_*.csv` files the scheme column uses the names of the evaluation code: `RCA-Q` = Proposed RCA, `RCA-K` = RCA-FQ, `RCA-QN` = RCA-NR, `RCA-QL` = RCA-L, `RCA-QNN` = RCA-NN, `RCA-QMIX` = RCA-MIX, `MemF-K` = memory fusion (fixed query, wider current input), `MemF` = memory fusion with the narrow current input, `MemF-Q` and `DF-Q` = the current-query memories, `MemF-ZF-K` = MemF-ZF, `DF-K` = decision feedback, `DF-C-K` = DF-C, `HMM-K` = HMM filter, `RCA-Q0` = per-sentence reception (`PS` is the older per-sentence network, not plotted).

`python code/plot_all.py` writes the figures of the paper into `fig/` from `data/`
without any simulation (`plot_all.py window gain` draws the two context-window graphs
and the gain curve, whose values the paper quotes in the text). The script creates the
folder; the figures are not included in the repository. An error rate at an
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
