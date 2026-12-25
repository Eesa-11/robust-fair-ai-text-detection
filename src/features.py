"""Step 2: GPT-2 perplexity, burstiness and lexical-diversity features.

    python src/features.py

Output: data/processed/features.csv (one row per essay)
"""
import re
import time

import numpy as np
import pandas as pd
import torch

import config as C

FEATURES = ["nll_mean", "nll_std", "burstiness", "mattr", "hapax",
            "sent_len_mean", "sent_len_cv", "word_len"]


def lexical(text, window=50):
    words = re.findall(r"[a-z']+", text.lower())
    if not words:
        return dict(mattr=0.0, hapax=0.0, sent_len_mean=0.0, sent_len_cv=0.0, word_len=0.0)
    # moving-average type-token ratio: unlike plain TTR it does not depend on length
    spans = [words[i:i + window] for i in range(max(1, len(words) - window + 1))]
    lengths = np.array([len(s.split()) for s in re.split(r"(?<=[.!?])\s+", text) if s.split()])
    counts = pd.Series(words).value_counts()
    return dict(
        mattr=float(np.mean([len(set(s)) / len(s) for s in spans])),
        hapax=float((counts == 1).sum() / len(words)),
        sent_len_mean=float(lengths.mean()),
        sent_len_cv=float(lengths.std() / lengths.mean()),
        word_len=float(np.mean([len(w) for w in words])),
    )


def sentence_ids(text, offsets):
    """Sentence index of every token, from its character start (the space before
    a word may or may not be part of the token)."""
    ends = [m.start() + 1 for m in re.finditer(r"[.!?]\s+", text)]
    return np.searchsorted(ends, [o[0] for o in offsets], side="right")


@torch.inference_mode()
def gpt2_features(texts, batch_size=16):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(C.PPL_MODEL)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(C.PPL_MODEL).to(device).eval()
    order = np.argsort([len(t) for t in texts])
    rows, start = [None] * len(texts), time.time()
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        batch = [texts[i] for i in idx]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=C.MAX_LEN, return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping").numpy()
        enc = enc.to(device)
        logits = model(**enc).logits[:, :-1].float()
        nll = torch.nn.functional.cross_entropy(
            logits.transpose(1, 2), enc["input_ids"][:, 1:], reduction="none").cpu().numpy()
        lengths = enc["attention_mask"].sum(1).cpu().numpy()
        for j, i in enumerate(idx):
            x = nll[j, :lengths[j] - 1]
            sent = sentence_ids(texts[i], offsets[j, 1:lengths[j]])
            # sentences with < 5 tokens give unstable averages
            means = [x[sent == s].mean() for s in np.unique(sent) if (sent == s).sum() >= 5]
            rows[i] = dict(nll_mean=float(x.mean()), nll_std=float(x.std()),
                           burstiness=float(np.std(means)) if len(means) > 1 else 0.0)
        if (b // batch_size) % 50 == 0:
            print(f"gpt2 {b + len(idx)}/{len(texts)}  {time.time() - start:.0f}s", flush=True)
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(C.PROCESSED / "dataset.csv")
    texts = df.text.tolist()
    out = pd.concat([df[["id"]], gpt2_features(texts),
                     pd.DataFrame([lexical(t) for t in texts])], axis=1)
    assert not out.isna().any().any()
    out.to_csv(C.PROCESSED / "features.csv", index=False)
    print(out.groupby(df.group)[FEATURES].mean().round(3).to_string())


if __name__ == "__main__":
    main()
