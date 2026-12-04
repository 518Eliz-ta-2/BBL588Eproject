"""Diagnostic A: how good can a single threshold on one channel be? (analysis only, never a reported result)

For every image the threshold that maximises the cup Dice against the expert cup is picked WITH the ground truth,
so the numbers are an upper bound for "threshold inside the disc, no morphology, no ellipse".
Uses the expert disc (pipeline.disc_source=gt) so the disc does not add noise. TRAIN split only.
  python scripts/diag_upper_bound.py --dataset drishti --split train
"""
import argparse                 # read command-line options
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # make "import odoc" work
import numpy as np
import pandas as pd
from odoc import metrics as M
from odoc.config import PROJECT_ROOT, data_root, load_config, with_overrides
from odoc.datasets import load_samples
from odoc.measure import vcdr
from odoc.pipeline import run_image

CHANNELS = ["green", "red", "gray"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="drishti")
    ap.add_argument("--split", default="train", choices=["train"])      # diagnostics are allowed on train only
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cfg = with_overrides(load_config(), {"pipeline.disc_source": "gt"})   # expert disc
    samples = load_samples(a.dataset, data_root(cfg, a.data_root), a.split, cfg)
    if a.limit:
        samples = samples[:a.limit]
    rows = []
    for s in samples:
        gd, gc = s.load_gt()
        res = run_image(s.load_image(), cfg, gt_disc=gd)
        d = res.disc
        inside = d.mask
        disc_full = res.disc_full
        row = {"id": s.id, "vcdr_expert": s.vcdr_expert, "otsu_dice": M.dice(res.cup_full, gc)}   # placeholder cup for reference
        for ch in CHANNELS:
            g = d.roi_channels[ch]
            best = (-1.0, None, None)                    # (dice, threshold, mask)
            for t in np.unique(g[inside])[:-1]:          # every grey level inside the disc except the largest
                cup_full = d.to_full((g > t) & inside) & disc_full
                dc = M.dice(cup_full, gc)
                if dc > best[0]:
                    best = (dc, int(t), cup_full)
            row[f"{ch}_dice"], row[f"{ch}_thr"] = best[0], best[1]
            row[f"{ch}_vcdr"] = vcdr(best[2], disc_full)
        rows.append(row)
        print(s.id, {k: round(v, 3) for k, v in row.items() if k.endswith("_dice")}, flush=True)
    df = pd.DataFrame(rows)
    out = PROJECT_ROOT / "results" / "diag"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "upper_bound_per_image.csv", index=False)
    lines = ["| channel | cup Dice mean (95% CI) | median | min | vCDR MAE (95% CI) | vCDR bias (pred - expert) |", "|---|---|---|---|---|---|"]
    for ch in ["otsu"] + CHANNELS:
        dc = df[f"{ch}_dice"]
        if ch == "otsu":
            lines.append(f"| placeholder otsu (reference, with morphology + ellipse) | {dc.mean():.4f} | {dc.median():.4f} | {dc.min():.4f} | - | - |")
            continue
        err = df[f"{ch}_vcdr"] - df["vcdr_expert"]
        lo, hi = M.bootstrap_ci(dc)
        elo, ehi = M.bootstrap_ci(err.abs())
        lines.append(f"| best threshold, {ch} | {dc.mean():.4f} [{lo:.4f}, {hi:.4f}] | {dc.median():.4f} | {dc.min():.4f} "
                     f"| {err.abs().mean():.4f} [{elo:.4f}, {ehi:.4f}] | {err.mean():+.4f} |")
    text = "\n".join(lines)
    (out / "upper_bound.md").write_text(text + "\n", encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
