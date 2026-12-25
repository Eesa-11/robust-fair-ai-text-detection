"""Metrics from Section 4 of the proposal. Scores: higher = more likely AI."""
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def threshold_at_fpr(human_scores, fpr):
    """Lowest threshold t for which mean(human_scores > t) <= fpr."""
    s = np.sort(np.asarray(human_scores, dtype=float))[::-1]
    return s[int(np.floor(fpr * len(s) + 1e-9))]


def tpr_at_fpr(human_scores, ai_scores, fpr=0.01):
    return float(np.mean(np.asarray(ai_scores) > threshold_at_fpr(human_scores, fpr)))


def rate_above(scores, threshold):
    return float(np.mean(np.asarray(scores) > threshold))


def detection_metrics(human_scores, ai_scores, threshold):
    y = np.r_[np.zeros(len(human_scores)), np.ones(len(ai_scores))]
    s = np.r_[human_scores, ai_scores]
    return dict(
        f1=float(f1_score(y, s > threshold)),
        auroc=float(roc_auc_score(y, s)),
        tpr_at_1fpr=tpr_at_fpr(human_scores, ai_scores),
        recall=rate_above(ai_scores, threshold),
    )


def bootstrap_gap(l2_flags, native_flags, n=5000, seed=0):
    """95% bootstrap interval for FPR(L2) - FPR(native), resampling essays.

    Flags may be fractions (an essay's flag rate averaged over seeds)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(l2_flags, float), np.asarray(native_flags, float)
    ga = a[rng.integers(0, len(a), (n, len(a)))].mean(1)
    gb = b[rng.integers(0, len(b), (n, len(b)))].mean(1)
    lo, hi = np.percentile(ga - gb, [2.5, 97.5])
    return float(a.mean() - b.mean()), float(lo), float(hi)
