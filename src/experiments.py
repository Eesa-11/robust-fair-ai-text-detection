"""Step 3: train every detector and save its scores.

    python src/experiments.py classic        # TF-IDF, perplexity, stylometry (seconds)
    python src/experiments.py transformer    # RoBERTa variants (slow; resumable)

Each run writes results/preds/<method>__<held-out family or none>__s<seed>.csv with
a score for every validation and test essay. A run whose file exists is skipped.
Metrics are computed from these files by evaluate.py.
"""
import sys
import time

import numpy as np
import pandas as pd

import config as C
from features import FEATURES

PREDS = C.RESULTS / "preds"
GROUP_ID = {"native": 0, "ai": 1, "l2": 2}

# method: (uses stylometric features, trains on L2 essays, uses Group DRO)
TRANSFORMERS = {
    "roberta": (False, False, False),            # baseline (standard training)
    "roberta_style": (True, False, False),       # + features
    "roberta_style_l2": (True, True, False),     # + L2 essays, still standard training
    "proposed": (True, True, True),              # + Group DRO
}
LOGO_METHODS = ["roberta", "roberta_style_l2", "proposed"]


def load():
    df = pd.read_csv(C.PROCESSED / "dataset.csv")
    feats = pd.read_csv(C.PROCESSED / "features.csv")
    if not (df.id == feats.id).all():
        raise ValueError("features.csv does not match dataset.csv: rerun features.py")
    return df, feats[FEATURES].to_numpy()


def train_rows(df, held, use_l2):
    keep = (df.split == "train") & (df.family != held)
    if not use_l2:
        keep &= df.group != "l2"
    return np.flatnonzero(keep)


def path_for(method, held, seed):
    return PREDS / f"{method}__{held or 'none'}__s{seed}.csv"


def save(df, rows, scores, method, held, seed):
    PREDS.mkdir(parents=True, exist_ok=True)
    if not np.isfinite(scores).all():
        raise ValueError(f"{method} held={held} seed={seed}: non-finite scores")
    path = path_for(method, held, seed)
    tmp = path.with_suffix(".tmp")      # rename at the end: no half-written files
    pd.DataFrame(dict(id=df.id.to_numpy()[rows], score=scores)).to_csv(tmp, index=False)
    tmp.replace(path)


def classic(df, X):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rows = np.flatnonzero(df.split != "train")
    text = df.text.to_numpy()
    for seed in C.SEEDS:
        for held in [None] + C.HOLD_OUT:
            tr = train_rows(df, held, use_l2=False)
            # Both models are deterministic given the data, so a seed means a
            # bootstrap resample of the training set.
            tr = np.random.default_rng(seed).choice(tr, len(tr))
            y = df.label.to_numpy()[tr]
            tfidf = make_pipeline(
                TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                LogisticRegression(C=10, max_iter=2000))
            tfidf.fit(text[tr], y)
            save(df, rows, tfidf.decision_function(text[rows]), "tfidf", held, seed)
            style = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            style.fit(X[tr], y)
            save(df, rows, style.decision_function(X[rows]), "style_lr", held, seed)
            # zero-shot: predictable text (low perplexity) = AI; nothing is trained
            save(df, rows, -X[rows, FEATURES.index("nll_mean")], "perplexity", held, seed)
        print("classic seed", seed, "done", flush=True)


def transformer(df, X):
    from transformer import Runner
    runner = Runner(X)
    rows = np.flatnonzero(df.split != "train")
    group = df.group.map(GROUP_ID).to_numpy()
    jobs = [(m, None, s) for s in C.SEEDS for m in TRANSFORMERS]
    jobs += [(m, h, s) for s in C.SEEDS for h in C.HOLD_OUT for m in LOGO_METHODS]
    jobs = [j for j in jobs if not path_for(*j).exists()]
    print(len(jobs), "runs to do", flush=True)
    for k, (method, held, seed) in enumerate(jobs, 1):
        start = time.time()
        use_style, use_l2, dro = TRANSFORMERS[method]
        tr = train_rows(df, held, use_l2)
        scores = runner.fit_predict(tr, df.label.to_numpy()[tr], group[tr], rows,
                                    seed, use_style, dro)
        save(df, rows, scores, method, held, seed)
        print(f"[{k}/{len(jobs)}] {method} held={held} seed={seed} n={len(tr)} "
              f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    data = load()
    {"classic": classic, "transformer": transformer}[sys.argv[1]](*data)
