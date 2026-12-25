"""Step 4: metrics, tables and figures from the saved scores.

    python src/evaluate.py

Operating point: every detector's threshold is set on VALIDATION native essays so
that 1% of them are flagged. This is how a detector is deployed when its vendor
has only checked it on native writers, so it is the setting in which bias matters.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from experiments import PREDS, path_for
from metrics import bootstrap_gap, detection_metrics, rate_above, threshold_at_fpr, tpr_at_fpr
from sklearn.metrics import roc_auc_score

METHODS = {
    "perplexity": "GPT-2 perplexity (zero-shot)",
    "style_lr": "Stylometric LR",
    "tfidf": "TF-IDF + LR",
    "roberta": "RoBERTa",
    "roberta_style": "RoBERTa + style",
    "roberta_style_l2": "RoBERTa + style + L2 data",
    "proposed": "Proposed (+ Group DRO)",
}


def scores_for(df, method, held, seed):
    path = path_for(method, held, seed)
    if not path.exists():
        return None
    return df.merge(pd.read_csv(path), on="id", validate="one_to_one")


def pick(d, split, group):
    return d.score[(d.split == split) & (d.group == group)].to_numpy()


def in_distribution(df):
    """E1 and E3/E4: models trained on all generator families."""
    rows, flags = [], []
    for m in METHODS:
        for s in C.SEEDS:
            d = scores_for(df, m, None, s)
            if d is None:
                continue
            val = pick(d, "val", "native")
            t1, t5 = threshold_at_fpr(val, 0.01), threshold_at_fpr(val, 0.05)
            native, l2, ai = (pick(d, "test", g) for g in ("native", "l2", "ai"))
            rows.append(dict(method=m, seed=s, **detection_metrics(native, ai, t1),
                             fpr_native=rate_above(native, t1), fpr_l2=rate_above(l2, t1),
                             gap=rate_above(l2, t1) - rate_above(native, t1),
                             fpr_native_5=rate_above(native, t5), fpr_l2_5=rate_above(l2, t5),
                             gap_5=rate_above(l2, t5) - rate_above(native, t5),
                             auroc_l2_vs_ai=roc_auc_score(
                                 np.r_[np.zeros(len(l2)), np.ones(len(ai))], np.r_[l2, ai])))
            human = d[(d.split == "test") & (d.group != "ai")]
            flags.append(human.assign(method=m, seed=s, flag=human.score > t1, flag5=human.score > t5))
    return pd.DataFrame(rows), pd.concat(flags)


def cross_generator(df):
    """E2: same test essays, scored by a model that has / has not seen the family."""
    rows = []
    for m in METHODS:
        for s in C.SEEDS:
            full = scores_for(df, m, None, s)
            for fam in C.HOLD_OUT:
                held = scores_for(df, m, fam, s)
                if held is None or full is None:
                    continue
                row = dict(method=m, seed=s, family=fam)
                for name, d in (("seen", full), ("unseen", held)):
                    native = pick(d, "test", "native")
                    ai = d.score[(d.split == "test") & (d.family == fam)].to_numpy()
                    t = threshold_at_fpr(pick(d, "val", "native"), 0.01)
                    y = np.r_[np.zeros(len(native)), np.ones(len(ai))]
                    row[f"auroc_{name}"] = roc_auc_score(y, np.r_[native, ai])
                    row[f"tpr_{name}"] = tpr_at_fpr(native, ai)
                    row[f"recall_{name}"] = rate_above(ai, t)
                    row[f"fpr_l2_{name}"] = rate_above(pick(d, "test", "l2"), t)
                rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        raise SystemExit("No held-out (E2) runs found: run `experiments.py transformer` first.")
    for k in ("auroc", "tpr", "recall"):
        out[f"{k}_drop"] = out[f"{k}_seen"] - out[f"{k}_unseen"]
    return out


def bias_table(flags):
    """L2 - native FPR gap with bootstrap intervals; also on shared prompts only."""
    shared = set(flags.prompt[flags.group == "l2"]) & set(flags.prompt[flags.group == "native"])
    rows = []
    for m in METHODS:
        f = flags[flags.method == m]
        if f.empty:
            continue
        for scope, part in (("all prompts", f), ("shared prompts", f[f.prompt.isin(shared)])):
            for level, col in (("1%", "flag"), ("5%", "flag5")):
                e = part.groupby(["id", "group"])[col].mean().reset_index()
                l2, nat = e[col][e.group == "l2"], e[col][e.group == "native"]
                gap, lo, hi = bootstrap_gap(l2, nat)
                rows.append(dict(method=m, scope=scope, threshold=level, n_l2=len(l2),
                                 n_native=len(nat), fpr_l2=l2.mean(), fpr_native=nat.mean(),
                                 gap=gap, ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)


def proficiency_table(flags):
    f = flags[flags.group == "l2"].copy()
    f["level"] = pd.cut(f.proficiency, [0, 2.5, 3, 3.5, 5], labels=["<=2.5", "3.0", "3.5", ">=4.0"])
    out = f.groupby(["method", "level"], observed=True).agg(
        n=("id", "nunique"), fpr=("flag", "mean"), fpr5=("flag5", "mean")).reset_index()
    return out


def summary(table, keys, columns):
    return table.groupby(keys, sort=False)[columns].agg(["mean", "std"])


# ---- figures ---------------------------------------------------------------
INK, MUTED, GRID = "#1f2328", "#626a73", "#e3e6ea"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "text.color": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "axes.titlesize": 11, "savefig.dpi": 200})


def paired_bars(ax, labels, a, b, a_err, b_err, names, fmt="{:.1f}"):
    y = np.arange(len(labels))[::-1]
    for offset, v, err, color, name in ((0.19, a, a_err, BLUE, names[0]),
                                        (-0.19, b, b_err, ORANGE, names[1])):
        ax.barh(y + offset, v, 0.34, color=color, label=name, xerr=err,
                error_kw=dict(ecolor=MUTED, lw=1, capsize=2))
        for yy, vv, ee in zip(y + offset, v, err):
            ax.annotate(fmt.format(vv), (vv + ee, yy), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, labels)
    ax.tick_params(length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.margins(x=0.12)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)


def figures(e1, e2, prof):
    out = C.RESULTS / "figures"
    out.mkdir(parents=True, exist_ok=True)

    g = e1.groupby("method", sort=False)
    mean, sd = g[["fpr_native", "fpr_l2"]].mean() * 100, g[["fpr_native", "fpr_l2"]].std() * 100
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    paired_bars(ax, [METHODS[m] for m in mean.index], mean.fpr_native, mean.fpr_l2,
                sd.fpr_native, sd.fpr_l2, ("Native essays", "L2 essays"))
    ax.set_xlabel("False-positive rate (%), threshold set for 1% on native validation essays")
    fig.savefig(out / "e3_fpr.png", bbox_inches="tight")
    plt.close(fig)

    per_seed = e2.groupby(["method", "seed"], sort=False)[["tpr_seen", "tpr_unseen"]].mean() * 100
    mean = per_seed.groupby("method", sort=False).mean()
    sd = per_seed.groupby("method", sort=False).std()
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    paired_bars(ax, [METHODS[m] for m in mean.index], mean.tpr_seen, mean.tpr_unseen,
                sd.tpr_seen, sd.tpr_unseen, ("Family seen in training", "Family held out"))
    ax.set_xlabel(f"True-positive rate at 1% FPR (%), mean over {e2.family.nunique()} generator families")
    fig.savefig(out / "e2_seen_unseen.png", bbox_inches="tight")
    plt.close(fig)

    m = e2.groupby(["method", "family"], sort=False).tpr_unseen.mean().unstack()[C.HOLD_OUT] * 100
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.imshow(m, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m.iat[i, j]:.0f}", ha="center", va="center",
                    color="white" if m.iat[i, j] > 60 else INK)
    ax.set_xticks(range(m.shape[1]), m.columns)
    ax.set_yticks(range(m.shape[0]), [METHODS[x] for x in m.index])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Held-out generator family")
    fig.savefig(out / "e2_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    show = [x for x in ("perplexity", "style_lr", "tfidf", "roberta", "proposed") if x in set(prof.method)]
    fig, axes = plt.subplots(1, len(show), figsize=(1.75 * len(show) + 0.6, 2.7), sharey=True)
    for ax, x in zip(np.atleast_1d(axes), show):
        p = prof[prof.method == x]
        ax.plot(range(len(p)), p.fpr5 * 100, color=ORANGE, lw=2, marker="o", ms=5)
        ax.set_xticks(range(len(p)), p.level)
        ax.set_title(METHODS[x].split(" (")[0], fontsize=9)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.tick_params(length=0, labelsize=8.5)
        ax.set_ylim(bottom=0)
    fig.supxlabel("ELLIPSE overall proficiency score", fontsize=9, color=MUTED, y=-0.04)
    np.atleast_1d(axes)[0].set_ylabel("L2 FPR (%), 5% threshold")
    fig.tight_layout()
    fig.savefig(out / "e3_proficiency.png", bbox_inches="tight")
    plt.close(fig)


def main():
    df = pd.read_csv(C.PROCESSED / "dataset.csv")
    e1, flags = in_distribution(df)
    e2 = cross_generator(df)
    bias, prof = bias_table(flags), proficiency_table(flags)
    for name, t in (("e1_e3_per_seed", e1), ("e2_per_run", e2), ("e3_bias", bias),
                    ("e3_proficiency", prof)):
        t.to_csv(C.RESULTS / f"{name}.csv", index=False)

    # Human test essays flagged by at least one method (share of seeds), for error analysis
    counts = flags.groupby(["method", "id"]).flag.mean().unstack(0)
    human = df.set_index("id").loc[counts.index]
    human.join(counts)[lambda d: d[list(counts.columns)].max(axis=1) > 0].to_csv(
        C.RESULTS / "flagged_human_essays.csv")

    figures(e1, e2, prof)
    pd.set_option("display.width", 220, "display.max_columns", 40)
    cols = ["f1", "auroc", "tpr_at_1fpr", "recall", "fpr_native", "fpr_l2", "gap",
            "fpr_l2_5", "gap_5", "auroc_l2_vs_ai"]
    print("runs per method:", e1.groupby("method").size().to_dict(), e2.groupby("method").size().to_dict())
    print(summary(e1, "method", cols).mul(100).round(1).to_string())
    per_seed = e2.groupby(["method", "seed"], sort=False).mean(numeric_only=True).reset_index()
    print(summary(per_seed, "method", ["auroc_seen", "auroc_unseen", "auroc_drop", "tpr_seen",
          "tpr_unseen", "tpr_drop", "recall_drop", "fpr_l2_unseen"]).mul(100).round(1).to_string())
    print((e2.groupby(["method", "family"], sort=False).tpr_drop.mean().unstack() * 100).round(1).to_string())
    print(bias.round(3).to_string())
    print(prof.round(3).to_string())


if __name__ == "__main__":
    main()
