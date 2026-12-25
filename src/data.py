"""Step 1: raw corpora -> one clean, leak-free, length-matched table.

    python src/data.py

Output: data/processed/dataset.csv with columns
  id, text, label (1 = AI), group (native | l2 | ai), family, source, prompt,
  n_tokens, split (train | val | test), proficiency (L2 only)
"""
import json
import re
import unicodedata
import zipfile

import numpy as np
import pandas as pd

import config as C


def clean(text):
    """Remove formatting that identifies the *source* instead of the author.

    Several generators always start with a space, PERSUADE contains mis-decoded
    non-breaking spaces, PaLM emits markdown, and essays carry anonymisation tags."""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"',
                                         "–": "-", "—": "-", "…": "..."}))
    text = re.sub(r"[*#`]+", " ", text)
    text = re.sub(r"\b(?:PROPER|Generic|STUDENT|LOCATION|TEACHER|SCHOOL|OTHER)_[A-Za-z]+\b",
                  "Name", text, flags=re.I)
    text = text.encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", text).strip()


def key(text):
    """Letters only, so copies differing in spacing or punctuation still match."""
    return re.sub(r"[^a-z]", "", str(text).lower())


def shingles(text, n=8):
    words = re.findall(r"[a-z]+", str(text).lower())
    return {" ".join(words[i:i + n]) for i in range(max(1, len(words) - n + 1))}


def near_duplicates(candidates, reference, min_share=0.5):
    """Boolean mask: candidates sharing > min_share of 8-word shingles with one
    reference essay."""
    index = {}
    for i, text in enumerate(reference):
        for g in shingles(text):
            index.setdefault(g, set()).add(i)
    mask = []
    for text in candidates:
        grams, hits = shingles(text), {}
        for g in grams:
            for i in index.get(g, ()):
                hits[i] = hits.get(i, 0) + 1
        mask.append(bool(hits) and max(hits.values()) / len(grams) > min_share)
    return np.array(mask)


def load_raw():
    with zipfile.ZipFile(C.RAW / "daigt_v2" / "daigt_v2.zip") as z:
        daigt = pd.read_csv(z.open("train_v2_drcat_02.csv"))
    ell = pd.read_csv(C.RAW / "ellipse" / "ELLIPSE_Final_github_train.csv")
    with zipfile.ZipFile(C.RAW / "ellipse" / "ELLIPSE_Final_github_test.zip") as z:
        # password is published in the corpus README
        ell = pd.concat([ell, pd.read_csv(z.open("ELLIPSE_Final_github_test.csv",
                                                 pwd=b"ellipse_test"))])
    return daigt, ell


def length_matched_sample(pool, target_lengths, n, rng, bins):
    """Draw n rows from pool whose token-length histogram follows target_lengths."""
    share = np.histogram(target_lengths, bins)[0] / len(target_lengths)
    which = np.digitize(pool.n_tokens, bins) - 1
    picked = []
    for b, p in enumerate(share):
        rows = pool.index[which == b].to_numpy(copy=True)
        picked.extend(rng.permutation(rows)[:int(round(p * n))])
    if len(picked) < n:      # rounding, or a bin with too few essays
        rest = pool.index.difference(picked).to_numpy(copy=True)
        picked.extend(rng.permutation(rest)[:n - len(picked)])
    return pool.loc[rng.permutation(picked)[:n]].copy()


def assign(df, sizes):
    names = np.repeat(list(sizes), list(sizes.values()))
    df["split"] = names[:len(df)]
    return df


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.ENCODER)
    rng = np.random.default_rng(C.SPLIT_SEED)
    log = {}

    daigt, ell = load_raw()
    log["daigt_raw"], log["ellipse_raw"] = len(daigt), len(ell)

    native = daigt[daigt.label == 0]
    leak = near_duplicates(native.text, ell.full_text)
    log["native_rows"] = len(native)
    log["ellipse_essays_inside_daigt_native_removed"] = int(leak.sum())
    native = native[~leak].assign(group="native", family="human", label=0)

    # 'train_essays' also has 3 AI rows from an unknown generator: dropped by the map
    ai = daigt[daigt.label == 1].assign(group="ai", family=lambda d: d.source.map(C.FAMILIES))
    ai = ai.dropna(subset=["family"])
    l2 = pd.DataFrame(dict(text=ell.full_text, label=0, group="l2", family="human",
                           source="ellipse", prompt_name=ell.prompt, proficiency=ell.Overall))

    df = pd.concat([native, ai, l2], ignore_index=True)
    before = len(df)
    df = df[~df.text.map(key).duplicated()]
    log["duplicates_removed"] = before - len(df)

    # Crop to MAX_LEN tokens (2 are reserved for <s> and </s>)
    df["text"] = df.text.map(clean)
    enc = tok(df.text.tolist(), add_special_tokens=False, truncation=True,
              max_length=C.MAX_LEN - 2, return_offsets_mapping=True)
    df["n_tokens"] = [len(x) for x in enc["input_ids"]]
    df["text"] = [t[:o[-1][1]] if o else "" for t, o in zip(df.text, enc["offset_mapping"])]
    # essays with the same opening become identical once cropped
    same = df.text.map(key).duplicated()
    log["identical_after_cropping_removed"] = int(same.sum())
    df = df[~same]
    log["shorter_than_50_tokens_removed"] = int((df.n_tokens < C.MIN_LEN).sum())
    df = df[df.n_tokens >= C.MIN_LEN].reset_index(drop=True)
    log["available"] = df.groupby("group").size().to_dict()

    parts = []
    for fam in C.FAMILY_NAMES:
        pool = df[df.family == fam]
        pool = pool.loc[rng.permutation(pool.index.to_numpy(copy=True))[:C.AI_PER_FAMILY]].copy()
        n = {k: int(round(v * len(pool))) for k, v in C.AI_FRACTIONS.items()}
        n["test"] = len(pool) - n["train"] - n["val"]
        parts.append(assign(pool, n))
    ai_lengths = pd.concat(parts).n_tokens
    bins = np.r_[np.linspace(C.MIN_LEN, C.MAX_LEN - 2, 9)[:-1], C.MAX_LEN - 2, 10**6]
    for group, sizes in (("native", C.NATIVE_SPLIT), ("l2", C.L2_SPLIT)):
        parts.append(assign(length_matched_sample(
            df[df.group == group], ai_lengths, sum(sizes.values()), rng, bins), sizes))

    out = pd.concat(parts, ignore_index=True).rename(columns={"prompt_name": "prompt"})
    out.insert(0, "id", range(len(out)))
    out = out[["id", "text", "label", "group", "family", "source", "prompt",
               "n_tokens", "split", "proficiency"]]
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_csv(C.PROCESSED / "dataset.csv", index=False)

    log["final"] = out.groupby(["group", "split"]).size().unstack().to_dict("index")
    log["mean_tokens"] = out.groupby("group").n_tokens.mean().round(1).to_dict()
    log["max_len"] = C.MAX_LEN
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "data_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
