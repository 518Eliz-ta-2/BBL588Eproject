"""Diagnostic B: signed vCDR error (pred - expert mean) of saved oracle-disc runs, with Bland-Altman plots.
Runs needed first (TRAIN, oracle disc):
  scripts/run_pipeline.py --dataset drishti --split train --name base_oracle --set pipeline.disc_source=gt
  scripts/run_pipeline.py --dataset drishti --split train --name kmeans_noellipse_oracle --set pipeline.disc_source=gt --set cup.method=kmeans --set cup.use_ellipse=false
  python scripts/diag_bias.py
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # make "import odoc" work
import matplotlib
matplotlib.use("Agg")                                    # no window, just files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from odoc import metrics as M
from odoc.config import PROJECT_ROOT

RUNS = {"otsu + ellipse": "drishti_base_oracle", "kmeans k=2, no ellipse": "drishti_kmeans_noellipse_oracle"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="drishti")
    a = ap.parse_args()
    out = PROJECT_ROOT / "results" / "diag"
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(RUNS), figsize=(5.5 * len(RUNS), 4.6), sharey=True)
    lines = ["| cup method (oracle disc) | n | bias (pred - expert) [95% CI] | SD | LoA low | LoA high | MAE | Pearson r |", "|---|---|---|---|---|---|---|---|"]
    for ax, (label, run) in zip(axes, RUNS.items()):
        df = pd.read_csv(PROJECT_ROOT / "results" / run / "per_image.csv")
        pred, ref = df["vcdr_pred"].to_numpy(float), df["vcdr_expert"].to_numpy(float)
        ag = M.agreement(pred, ref)                      # MAE, Pearson r, bias, SD, limits of agreement
        diff = pred - ref
        lo, hi = M.bootstrap_ci(diff)
        lines.append(f"| {label} | {ag['n']} | {ag['bias']:+.4f} [{lo:+.4f}, {hi:+.4f}] | {ag['sd']:.4f} | {ag['loa_low']:+.4f} "
                     f"| {ag['loa_high']:+.4f} | {ag['mae']:.4f} | {ag['pearson_r']:.3f} |")
        ax.scatter((pred + ref) / 2, diff, s=18, color="#3b6ea5")
        ax.axhline(ag["bias"], color="k", lw=1.2, label=f"bias {ag['bias']:+.3f}")
        for v in (ag["loa_low"], ag["loa_high"]):
            ax.axhline(v, color="k", lw=1, ls="--")
        ax.axhline(0, color="0.7", lw=0.8)
        ax.set_title(label)
        ax.set_xlabel("mean of prediction and expert vCDR")
        ax.legend(loc="lower right", frameon=False)
    axes[0].set_ylabel("vCDR error (prediction - expert mean)")
    fig.suptitle("Bland-Altman, Drishti-GS1 train, expert disc (dashed = 95% limits of agreement)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "bland_altman_otsu_vs_kmeans_noellipse.png", dpi=150)
    text = "\n".join(lines)
    (out / "bias.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
