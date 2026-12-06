"""REAL-data benchmark corpus built from a Kaggle set of arXiv abstracts.

Source: data/external/kaggle_abstracts.csv  (columns: title, abstract, is_ai_generated)
  * 2100 human-written arXiv abstracts;
  * 1953 LLM-generated abstracts written for the SAME titles (paired design).
The source contains only pure-human and pure-AI texts, so hybrids are CONSTRUCTED here from
real text: the human and the AI abstract of one title are mixed with a controlled AI proportion
or a single contiguous AI block of a controlled length.  Output schema == src/make_corpus.py,
so collect_logs.py / process_data.py / the notebook run unchanged.

Design choices
  * every title is used in exactly ONE document (disjoint roles) -> no leakage between val/test;
  * documents are ~DOC_WORDS words (real abstracts are ~120 words, not 450);
  * segment lengths are in WORDS: 20, 40, 60, 80, 100 (the 200/400 of the synthetic corpus do not
    fit into a ~125-word abstract; a single real sentence is already ~20 words); the realised length is stored in ai_segment_tokens;
  * AI-block / proportion units are whole sentences, so realised values differ slightly from targets.

Usage: python src/make_real_corpus.py --src data/external/kaggle_abstracts.csv --out data/raw/corpus.csv
"""
import argparse
import re

import numpy as np
import pandas as pd

SEED = 42
DOC_WORDS = 125
PROPORTIONS = (0.25, 0.50, 0.75)
SEGMENT_LENGTHS = (20, 40, 60, 80, 100)
N_PER_CELL = 100      # hybrid documents per cell
N_AI = 150            # pure-AI documents
N_HUMAN = 900         # pure-human documents (147 unpaired titles + paired ones)
N_TRAIN_PAIRS = 250   # remaining titles -> split='train' (pure-human + pure-AI) to fit trained classifiers
VAL_SHARE = 0.30


def _wc(s):
    return len(s.split())


def clean(text):
    return re.sub(r"\s+", " ", str(text).replace("\\r\\n", " ")).strip()


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z$\\(\"'])", clean(text))
    return [p for p in parts if p]


def longest_ai_run(sents, kinds):
    best = cur = 0
    for s, k in zip(sents, kinds):
        cur = cur + _wc(s) if k == "ai" else 0
        best = max(best, cur)
    return best


def build_proportion_doc(p, H, A, rng):
    """Sentence-interleaved hybrid, AI word share close to p (same logic as the synthetic corpus)."""
    hi = ai = 0
    sents, kinds, words, ai_words = [], [], 0, 0
    while words < DOC_WORDS and (hi < len(H) or ai < len(A)):
        # choose the sentence kind that brings the realised AI share closest to p
        err = {}
        if ai < len(A): err["ai"] = abs((ai_words + _wc(A[ai])) / (words + _wc(A[ai])) - p)
        if hi < len(H): err["human"] = abs(ai_words / (words + _wc(H[hi])) - p)
        kind = min(err, key=err.get)
        if len(err) == 2 and abs(err["ai"] - err["human"]) < 0.03:   # near tie -> random (irregular interleaving)
            kind = "ai" if rng.random() < p else "human"
        s = A[ai] if kind == "ai" else H[hi]
        ai += kind == "ai"; hi += kind == "human"
        sents.append(s); kinds.append(kind)
        words += _wc(s); ai_words += _wc(s) if kind == "ai" else 0
    return sents, kinds


def build_segment_doc(L, H, A, rng):
    """One contiguous AI block (~L words, whole sentences) inside human text at a random position."""
    best = None
    for _ in range(20):                       # pick the start whose block length is closest to L
        a0 = int(rng.integers(0, len(A)))
        blk, w = [], 0
        for s in A[a0:]:
            blk.append(s); w += _wc(s)
            if w >= L: break
        if best is None or abs(w - L) < abs(best[1] - L):
            best = (blk, w)
        if abs(w - L) <= 3: break
    block, bw = best
    need = max(DOC_WORDS - bw, 0)
    before_target = rng.random() * need
    sents, kinds = [], []
    hi = 0
    while hi < len(H) and sum(_wc(s) for s in sents) < before_target:
        sents.append(H[hi]); kinds.append("human"); hi += 1
    sents += block; kinds += ["ai"] * len(block)
    while hi < len(H) and sum(_wc(s) for s in sents) < DOC_WORDS:
        sents.append(H[hi]); kinds.append("human"); hi += 1
    return sents, kinds


def make_corpus(src, seed=SEED):
    rng = np.random.default_rng(seed)
    raw = pd.read_csv(src)
    raw["abstract"] = raw["abstract"].map(clean)
    hum = raw[raw.is_ai_generated == 0].drop_duplicates("title").set_index("title")["abstract"]
    ai = raw[raw.is_ai_generated == 1].drop_duplicates("title").set_index("title")["abstract"]
    paired = sorted(set(hum.index) & set(ai.index))
    unpaired = sorted(set(hum.index) - set(ai.index))
    rng.shuffle(paired)
    take = lambda n: [paired.pop() for _ in range(n)]

    rows = []

    def add(series, category, target_p, target_len, sents, kinds, title):
        total = sum(_wc(s) for s in sents)
        ai_w = sum(_wc(s) for s, k in zip(sents, kinds) if k == "ai")
        rows.append(dict(text=" ".join(sents), label=int(ai_w > 0), category=category,
                         ai_fraction=round(ai_w / total, 3), ai_segment_tokens=longest_ai_run(sents, kinds),
                         series=series, ai_fraction_target=target_p, segment_target=target_len,
                         n_words=total, title=title))

    for L in SEGMENT_LENGTHS:
        for t in take(N_PER_CELL):
            s, k = build_segment_doc(L, split_sentences(hum[t]), split_sentences(ai[t]), rng)
            add("segment", "hybrid", np.nan, L, s, k, t)
    for p in PROPORTIONS:
        for t in take(N_PER_CELL):
            s, k = build_proportion_doc(p, split_sentences(hum[t]), split_sentences(ai[t]), rng)
            add("proportion", "hybrid", p, 0, s, k, t)
    for t in take(N_AI):
        s = split_sentences(ai[t]); add("pure_ai", "pure-ai", 1.0, DOC_WORDS, s, ["ai"] * len(s), t)
    humans = unpaired + take(max(N_HUMAN - len(unpaired), 0))
    for t in humans[:N_HUMAN]:
        s = split_sentences(hum[t]); add("pure_human", "pure-human", 0.0, 0, s, ["human"] * len(s), t)

    for t in take(min(N_TRAIN_PAIRS, len(paired))):          # disjoint titles -> no leakage into val/test
        s = split_sentences(hum[t]); add("train", "pure-human", 0.0, 0, s, ["human"] * len(s), t)
        s = split_sentences(ai[t]); add("train", "pure-ai", 1.0, DOC_WORDS, s, ["ai"] * len(s), t)

    df = pd.DataFrame(rows)
    df["split"] = "test"
    for key, idx in df.groupby(["series", "ai_fraction_target", "segment_target"], dropna=False).groups.items():
        idx = list(idx)
        if key[0] == "train":
            df.loc[idx, "split"] = "train"; continue
        val = rng.choice(idx, size=max(1, round(VAL_SHARE * len(idx))), replace=False)
        df.loc[val, "split"] = "val"
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    df.insert(0, "id", np.arange(1, len(df) + 1))
    return df[["id", "text", "label", "category", "ai_fraction", "ai_segment_tokens", "split",
               "series", "ai_fraction_target", "segment_target", "n_words", "title"]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/external/kaggle_abstracts.csv")
    ap.add_argument("--out", default="data/raw/corpus.csv")
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    df = make_corpus(a.src, a.seed)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} documents -> {a.out}")
    print(df.groupby(["series", "category"]).size())
