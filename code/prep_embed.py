"""Encode the sentence corpora once and cache the embeddings.

Corpora (all public on the Hugging Face hub):
  ted  : TED2020 English transcript sentences in talk order
         (sentence-transformers/parallel-sentences-talks, en-de, English side)
  woz  : MultiWOZ 2.2 user turns (pfb30/multi_woz_v22, parquet branch), one stream
         per dialogue, label = active intent of the turn (used in the paper)
  dd   : DailyDialog dialogues (li2017dailydialog/daily_dialog, parquet branch),
         one stream per speaker per dialogue (explored, not used in the paper)
Splits are contiguous for TED (80/10/10 by position) and the official
train/validation/test splits for MultiWOZ and DailyDialog, so no stream crosses splits.

Output (cache folder, not part of the paper data/): <corpus>_<split>.npz with
  emb  float32 [n, d]   unit-norm sentence embeddings (all-MiniLM-L6-v2)
  sid  int64   [n]      stream id (TED: consecutive blocks of STREAM_LEN)
  txt  object  [n]      sentence text
"""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import CACHE, ENCODER, DEVICE, TED_STREAM_LEN

def encode(texts, bs=512):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(ENCODER, device=str(DEVICE))
    e = m.encode(texts, batch_size=bs, convert_to_numpy=True,
                 normalize_embeddings=True, show_progress_bar=False)
    return e.astype(np.float32)

def prep_ted():
    import datasets
    ds = datasets.load_dataset("sentence-transformers/parallel-sentences-talks",
                               "en-de", split="train")
    txt = [s.strip() for s in ds["english"]]
    n = len(txt)
    emb = encode(txt)
    cut = [0, int(0.8 * n), int(0.9 * n), n]
    for name, a, b in zip(["train", "val", "test"], cut[:-1], cut[1:]):
        idx = np.arange(a, b)
        sid = (idx - a) // TED_STREAM_LEN
        np.savez(os.path.join(CACHE, f"ted_{name}.npz"), emb=emb[a:b], sid=sid,
                 txt=np.array(txt[a:b], dtype=object))
        print("ted", name, b - a, "sentences", sid.max() + 1, "streams")

def prep_dd():
    import datasets
    for split, name in [("train", "train"), ("validation", "val"), ("test", "test")]:
        ds = datasets.load_dataset("li2017dailydialog/daily_dialog", "default",
                                   split=split, revision="refs/convert/parquet")
        txt, sid = [], []
        s = 0
        for dlg in ds["dialog"]:
            utt = [u.strip() for u in dlg if u.strip()]
            for spk in (0, 1):
                turns = utt[spk::2]
                if len(turns) >= 2:
                    txt += turns
                    sid += [s] * len(turns)
                    s += 1
        emb = encode(txt)
        np.savez(os.path.join(CACHE, f"dd_{name}.npz"), emb=emb, sid=np.array(sid),
                 txt=np.array(txt, dtype=object))
        print("dd", name, len(txt), "utterances", s, "streams")

INTENTS = ["none", "find_restaurant", "book_restaurant", "find_hotel", "book_hotel",
           "find_train", "book_train", "find_attraction", "find_taxi", "find_hospital", "find_police"]

def prep_woz():
    """MultiWOZ 2.2 user turns, one stream per dialogue. Label = active intent of
    the turn (first non-NONE active intent in frame order; 'none' otherwise)."""
    import datasets
    for split, name in [("train", "train"), ("validation", "val"), ("test", "test")]:
        ds = datasets.load_dataset("pfb30/multi_woz_v22", split=split,
                                   revision="refs/convert/parquet")
        txt, sid, lab, nmulti = [], [], [], 0
        seen, s = set(), -1
        for d in ds:
            if d["dialogue_id"] in seen:      # the parquet branch lists every dialogue twice
                continue
            seen.add(d["dialogue_id"]); s += 1
            t = d["turns"]
            for i in range(len(t["utterance"])):
                if t["speaker"][i] != 0:
                    continue
                ints = [st["active_intent"] for st in t["frames"][i]["state"]
                        if st["active_intent"] != "NONE"]
                nmulti += len(ints) > 1
                it = ints[0] if ints else "none"
                txt.append(t["utterance"][i].strip()); sid.append(s)
                lab.append(INTENTS.index(it) if it in INTENTS else 0)
        emb = encode(txt)
        np.savez(os.path.join(CACHE, f"woz_{name}.npz"), emb=emb, sid=np.array(sid),
                 txt=np.array(txt, dtype=object), lab=np.array(lab))
        print("woz", name, len(txt), "turns", s + 1, "dialogues", nmulti, "multi-intent turns",
              np.bincount(lab, minlength=len(INTENTS)))

if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    which = sys.argv[1:] or ["ted", "woz"]
    if "ted" in which: prep_ted()
    if "dd" in which: prep_dd()
    if "woz" in which: prep_woz()
