"""Diagnostic D (numbers): green-channel contrast of the expert cup against the rest of the disc, per image (TRAIN, expert disc).
Pairs with the panels from scripts/inspect_images.py. Contrast = mean green inside the expert cup - mean green in the rest of the disc
(rim), in grey levels of disc.roi_channels["green"]. Also reports the area share of the cup in the disc and the predicted cup (otsu).
  python scripts/diag_cases.py --ids drishtiGS_101 drishtiGS_094 drishtiGS_090 drishtiGS_089 drishtiGS_051
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # make "import odoc" work
import cv2
import numpy as np
import pandas as pd
from odoc import metrics as M
from odoc.config import PROJECT_ROOT, data_root, load_config, with_overrides
from odoc.datasets import load_samples
from odoc.geometry import resize_mask
from odoc.pipeline import run_image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="drishti")
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--data-root", default=None)
    a = ap.parse_args()
    cfg = with_overrides(load_config(), {"pipeline.disc_source": "gt"})
    samples = load_samples(a.dataset, data_root(cfg, a.data_root), "train", cfg)
    rows = []
    for s in samples:                                    # all train images, so the chosen ones can be compared with the rest
        gd, gc = s.load_gt()
        res = run_image(s.load_image(), cfg, gt_disc=gd)
        d = res.disc
        x0, y0, x1, y1 = d.box
        gt_cup = resize_mask(gc, d.work_shape)[y0:y1, x0:x1] & d.mask      # expert cup in ROI coordinates
        g = d.roi_channels["green"].astype(float)
        rim = d.mask & ~gt_cup
        if s.id in a.ids:                                # green ROI channel, plain and with outlines (disc cyan, expert cup green, predicted cup yellow)
            g8 = d.roi_channels["green"]
            plain = cv2.cvtColor(g8, cv2.COLOR_GRAY2BGR)
            marked = plain.copy()
            for m, col in ((d.mask, (255, 255, 0)), (gt_cup, (0, 255, 0)), (res.cup.mask, (0, 255, 255))):   # BGR colours
                cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(marked, cs, -1, col, 1)
            (out_dir := PROJECT_ROOT / "results" / "diag" / "green").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_dir / f"{s.id}_green.png"), cv2.resize(np.hstack([plain, marked]), None, fx=1.6, fy=1.6))
        rows.append({"id": s.id, "cup_dice": M.dice(res.cup_full, gc), "vcdr_pred": res.vcdr, "vcdr_expert": s.vcdr_expert,
                     "gt_cup_area_share": gt_cup.sum() / d.mask.sum(), "pred_cup_area_share": (res.cup.mask & d.mask).sum() / d.mask.sum(),
                     "green_cup": g[gt_cup].mean(), "green_rim": g[rim].mean(), "contrast": g[gt_cup].mean() - g[rim].mean(),
                     "green_rim_std": g[rim].std(), "green_disc_p95": np.percentile(g[d.mask], 95)})
    df = pd.DataFrame(rows).set_index("id")
    out = PROJECT_ROOT / "results" / "diag"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "cases_all_images.csv")
    rest = df.drop(index=a.ids)
    pd.set_option("display.width", 220)
    print(df.loc[a.ids].round(3).to_string())
    print("\nmedian of the other", len(rest), "train images:")
    print(rest.median().round(3).to_string())
    print("\ncorrelation over all 50 images, contrast vs cup_dice: %.3f" % df["contrast"].corr(df["cup_dice"]))


if __name__ == "__main__":
    main()
