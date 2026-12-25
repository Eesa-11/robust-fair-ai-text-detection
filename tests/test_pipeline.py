"""python -m pytest tests -q   (tests on the real dataset are skipped until it is built)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as C  # noqa: E402
from data import clean, key, near_duplicates  # noqa: E402
from features import lexical, sentence_ids  # noqa: E402
from metrics import bootstrap_gap, detection_metrics, rate_above, threshold_at_fpr, tpr_at_fpr  # noqa: E402
from transformer import GroupDRO, additive_mask, batches  # noqa: E402


def test_threshold_never_exceeds_target_fpr():
    s = np.random.default_rng(0).normal(size=1000)
    for fpr in (0.01, 0.05):
        assert rate_above(s, threshold_at_fpr(s, fpr)) == pytest.approx(fpr)
    assert rate_above(np.ones(100), threshold_at_fpr(np.ones(100), 0.01)) == 0  # ties


def test_perfect_and_random_detectors():
    human, ai = np.linspace(-2, -1, 200), np.linspace(1, 2, 200)
    m = detection_metrics(human, ai, 0)
    assert m["f1"] == m["auroc"] == m["tpr_at_1fpr"] == 1
    assert tpr_at_fpr(ai, human) == 0


def test_bootstrap_gap():
    gap, lo, hi = bootstrap_gap([1] * 50 + [0] * 50, [0] * 100)
    assert gap == 0.5 and lo < 0.5 < hi and lo > 0.3


def test_clean_removes_source_artifacts():
    assert clean("  **Hi**\n\n## there\u00a0PROPER_NAME, it’s  ok ") == "Hi there Name, it's ok"


def test_near_duplicates():
    a = " ".join(f"{chr(97 + i % 26)}{chr(97 + i // 26)}x" for i in range(100))
    assert near_duplicates([a + " extra words here", "a totally different text"], [a]).tolist() == [True, False]


def test_sentence_ids():
    text = "One two. Three four."
    offsets = [(0, 3), (3, 7), (7, 8), (8, 14), (14, 19), (19, 20)]
    assert list(sentence_ids(text, offsets)) == [0, 0, 0, 1, 1, 1]


def test_lexical_diversity_orders_texts():
    assert lexical("the cat the cat the cat.")["mattr"] < lexical("one big dog ran far away.")["mattr"]


def test_group_dro_upweights_worst_group():
    dro = GroupDRO(2, eta=0.5)
    losses, groups = torch.tensor([0.1, 0.1, 2.0, 2.0]), torch.tensor([0, 0, 1, 1])
    first = dro(losses, groups)
    for _ in range(10):
        last = dro(losses, groups)
    assert dro.q[1] > 0.95 and last > first and float(dro.q.sum()) == pytest.approx(1)


def test_balanced_batches():
    groups = np.array([0] * 900 + [1] * 100)
    pick = np.concatenate(batches(np.arange(1000), groups, np.random.default_rng(0), True))
    assert 0.4 < groups[pick].mean() < 0.6
    pick = np.concatenate(batches(np.arange(1000), groups, np.random.default_rng(0), False))
    assert sorted(pick) == list(range(1000))


def test_mask():
    m = additive_mask(torch.tensor([1, 3]), 3)
    assert (m[0, 0, 0] == 0).tolist() == [True, False, False] and (m[1] == 0).all()


# Every profile builds its own data/<profile>/processed/dataset.csv (see run_all.py).
ROOT = Path(__file__).resolve().parents[1]
BUILT = sorted(p.parents[1].name for p in (ROOT / "data").glob("*/processed/dataset.csv"))
built = pytest.mark.parametrize("profile", BUILT or [pytest.param(
    None, marks=pytest.mark.skip(reason="no dataset built yet: run run_all.py"))])


def load_profile(profile):
    sys.path.insert(0, str(ROOT))
    from run_all import PROFILES
    max_len = PROFILES.get(profile, {}).get("MAX_LEN", 256)
    return pd.read_csv(ROOT / "data" / profile / "processed" / "dataset.csv"), max_len


@built
def test_dataset_has_no_leaks(profile):
    df, max_len = load_profile(profile)
    assert not df.text.map(key).duplicated().any()
    assert df.n_tokens.between(C.MIN_LEN, max_len).all()
    assert set(df[df.group == "ai"].family) == set(C.FAMILY_NAMES)
    native, l2 = df[df.group == "native"], df[df.group == "l2"]
    assert not near_duplicates(native.text, l2.text).any()
    assert not near_duplicates(l2[l2.split == "test"].text, l2[l2.split == "train"].text).any()
    if profile != "smoke":           # the tiny smoke sample is too small to match closely
        means = df.groupby("group").n_tokens.mean()
        assert (means.max() - means.min()) / means.mean() < 0.03   # within 3%


@built
def test_held_out_family_is_absent_from_training(profile):
    from experiments import train_rows
    df, _ = load_profile(profile)
    for fam in C.FAMILY_NAMES:
        rows = df.iloc[train_rows(df, fam, use_l2=False)]
        assert fam not in set(rows.family) and "l2" not in set(rows.group)
        assert set(rows.split) == {"train"}
