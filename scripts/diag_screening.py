"""Why is screening with vCDR weak? Analysis of a SAVED run only (default results/drishti_final); nothing is run or tuned.
  (1) regression of predicted vCDR on the mean expert vCDR (slope, intercept, r) for train and test + scatter plot with identity line
  (2) mean and SD of predicted and expert vCDR per class on test, and the spread (SD, range) of predicted vs expert vCDR
  (3) ROC curves on test of the pipeline vCDR, the expert vCDR and the vCDR of the expert masks, AUC with a bootstrap 95 % CI
The threshold T is the one stored in the run (chosen on train with the Youden index); no new threshold is chosen here.
  python scripts/diag_screening.py
"""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # make "import odoc" work
import matplotlib
matplotlib.use("Agg")                                    # no window, just files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
from odoc import metrics as M
from odoc.config import PROJECT_ROOT


def boot_auc(y, scores, n_boot=2000, seed=0):
    """AUC with a percentile bootstrap CI (images resampled with replacement; resamples with one class only are skipped)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            vals.append(roc_auc_score(y[i], scores[i]))
    return roc_auc_score(y, scores), *np.percentile(vals, [2.5, 97.5])


def boot_auc_diff(y, a, b, n_boot=2000, seed=0):
    """AUC(a) - AUC(b) on the same resampled images."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            vals.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    d = roc_auc_score(y, a) - roc_auc_score(y, b)
    return d, *np.percentile(vals, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="drishti_final")
    a = ap.parse_args()
    run = PROJECT_ROOT / "results" / a.run
    out = PROJECT_ROOT / "results" / "diag"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(run / "per_image.csv").dropna(subset=["vcdr_pred", "vcdr_expert"])
    T = json.load(open(run / "summary.json"))["screening"]["pipeline_vcdr"]["threshold"]
    lines = [f"run: {a.run}   threshold T from the run (train, Youden): {T:.4f}", ""]

    # (1) regression predicted ~ expert
    lines += ["### (1) predicted vCDR regressed on the mean expert vCDR", "| split | n | slope | intercept | r | SD pred | SD expert | SD ratio | range pred | range expert |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharex=True, sharey=True)
    for ax, sp in zip(axes, ("train", "test")):
        x = df[df.split == sp]
        res = stats.linregress(x.vcdr_expert, x.vcdr_pred)
        sd_p, sd_e = x.vcdr_pred.std(ddof=1), x.vcdr_expert.std(ddof=1)
        lines.append(f"| {sp} | {len(x)} | {res.slope:.3f} | {res.intercept:+.3f} | {res.rvalue:.3f} | {sd_p:.3f} | {sd_e:.3f} | {sd_p / sd_e:.2f} "
                     f"| {x.vcdr_pred.min():.2f}-{x.vcdr_pred.max():.2f} | {x.vcdr_expert.min():.2f}-{x.vcdr_expert.max():.2f} |")
        for lab, col, name in ((0, "#3b6ea5", "normal"), (1, "#c8742b", "glaucoma")):
            y = x[x.label == lab]
            ax.scatter(y.vcdr_expert, y.vcdr_pred, s=22, color=col, label=name)
        lim = np.array([0.15, 1.0])
        ax.plot(lim, lim, color="k", lw=1, label="identity")
        ax.plot(lim, res.intercept + res.slope * lim, color="k", lw=1, ls="--", label=f"fit: slope {res.slope:.2f}")
        ax.axhline(T, color="0.6", lw=0.8, ls=":")
        ax.set_title(f"{sp} (n = {len(x)})")
        ax.set_xlabel("mean expert vCDR")
    axes[0].set_ylabel("predicted vCDR")
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle(f"Predicted vs. expert vCDR, {a.run} (dotted = threshold T)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "screening_scatter.png", dpi=150)
    plt.close(fig)

    # (2) per class on test
    te = df[df.split == "test"]
    lines += ["", "### (2) vCDR per class, test (mean +- SD)", "| class | n | predicted | expert (mean of 4) | predicted - expert | vCDR of expert masks |", "|---|---|---|---|---|---|"]
    for lab, name in ((1, "glaucoma"), (0, "normal")):
        x = te[te.label == lab]
        lines.append(f"| {name} | {len(x)} | {x.vcdr_pred.mean():.3f} +- {x.vcdr_pred.std(ddof=1):.3f} | {x.vcdr_expert.mean():.3f} +- {x.vcdr_expert.std(ddof=1):.3f} "
                     f"| {(x.vcdr_pred - x.vcdr_expert).mean():+.3f} | {x.vcdr_gt_mask.mean():.3f} +- {x.vcdr_gt_mask.std(ddof=1):.3f} |")
    g, n = te[te.label == 1], te[te.label == 0]
    for col, name in (("vcdr_pred", "predicted"), ("vcdr_expert", "expert"), ("vcdr_gt_mask", "expert masks")):
        pooled = np.sqrt(((len(g) - 1) * g[col].var(ddof=1) + (len(n) - 1) * n[col].var(ddof=1)) / (len(g) + len(n) - 2))
        lines.append(f"class separation ({name}): mean difference glaucoma - normal = {g[col].mean() - n[col].mean():+.3f}, "
                     f"standardised (Cohen d) = {(g[col].mean() - n[col].mean()) / pooled:.2f}")

    # (3) ROC on test
    y = te.label.to_numpy().astype(int)
    scores = {"pipeline vCDR": te.vcdr_pred.to_numpy(), "expert vCDR (mean of 4)": te.vcdr_expert.to_numpy(), "vCDR of expert masks": te.vcdr_gt_mask.to_numpy()}
    lines += ["", f"### (3) ROC on test (n = {len(y)}, {int(y.sum())} glaucoma), AUC with bootstrap 95 % CI (2000 resamples of the images)", "| score | AUC [95 % CI] |", "|---|---|"]
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    cols = ["#c8742b", "#3b6ea5", "#6a8f4e"]
    for (name, sc), col in zip(scores.items(), cols):
        auc, lo, hi = boot_auc(y, sc)
        fpr, tpr, _ = roc_curve(y, sc)
        ax.plot(fpr, tpr, color=col, lw=1.8, label=f"{name}: AUC {auc:.2f}")
        lines.append(f"| {name} | {auc:.3f} [{lo:.3f}, {hi:.3f}] |")
    d, lo, hi = boot_auc_diff(y, scores["expert vCDR (mean of 4)"], scores["pipeline vCDR"])
    lines.append(f"\nAUC difference expert vCDR - pipeline vCDR (paired): {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    ax.plot([0, 1], [0, 1], color="0.6", lw=0.8, ls="--")
    ax.set_xlabel("1 - specificity"); ax.set_ylabel("sensitivity"); ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("ROC, test split")
    fig.tight_layout()
    fig.savefig(out / "screening_roc_test.png", dpi=150)
    text = "\n".join(lines)
    (out / "screening.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
