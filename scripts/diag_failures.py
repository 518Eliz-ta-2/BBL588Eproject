"""Failure analysis of the saved final setting: for chosen images, the red cup channel inside the ROI with the outlines, and a few numbers.
Uses the frozen default config and our predicted disc (the same code path as the final run); analysis only, nothing is tuned.
Panels: raw ROI colours | red cup channel (as the cup stage sees it) | red cup channel with outlines
Outlines: cyan = our disc, yellow = our cup, green = expert disc and expert cup (expert cup drawn thicker).
Numbers per image: disc Dice, cup Dice, vCDR (predicted / expert), cup area share of the disc (expert / ours) and the red contrast
(mean in expert cup - mean in expert rim) / SD of red over our disc.
  python scripts/diag_failures.py --ids drishtiGS_100 drishtiGS_101 --out results/diag/failures_final
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # make "import odoc" work
import cv2
import numpy as np
import pandas as pd
from odoc import metrics as M
from odoc.config import PROJECT_ROOT, data_root, load_config
from odoc.cup import cup_channel
from odoc.datasets import load_samples
from odoc.geometry import resize_mask
from odoc.pipeline import run_image


def draw(img, mask, col, th):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, col, th)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "results" / "diag" / "failures_final"))
    ap.add_argument("--data-root", default=None)
    a = ap.parse_args()
    cfg = load_config()
    samples = {s.id: s for s in load_samples("drishti", data_root(cfg, a.data_root), "all", cfg)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in a.ids:
        s = samples[i]
        gd, gc = s.load_gt()
        res = run_image(s.load_image(), cfg)             # our own disc, final setting
        d = res.disc
        x0, y0, x1, y1 = d.box
        e_disc = resize_mask(gd, d.work_shape)[y0:y1, x0:x1]
        e_cup = resize_mask(gc, d.work_shape)[y0:y1, x0:x1] & e_disc
        red = cup_channel(d, cfg)
        r = red.astype(float)
        rim = e_disc & ~e_cup
        rows.append({"id": i, "split": s.split, "label": s.label, "disc_dice": M.dice(res.disc_full, gd), "cup_dice": M.dice(res.cup_full, gc),
                     "vcdr_pred": res.vcdr, "vcdr_expert": s.vcdr_expert,
                     "cup_share_expert": e_cup.sum() / max(1, e_disc.sum()), "cup_share_ours": (res.cup.mask & d.mask).sum() / max(1, d.mask.sum()),
                     "red_contrast": (r[e_cup].mean() - r[rim].mean()) / r[d.mask].std() if e_cup.any() and rim.any() else np.nan})
        plain = cv2.cvtColor(red, cv2.COLOR_GRAY2BGR)
        marked = plain.copy()
        draw(marked, e_disc, (0, 255, 0), 1); draw(marked, e_cup, (0, 255, 0), 2)
        draw(marked, d.mask, (255, 255, 0), 1); draw(marked, res.cup.mask, (0, 255, 255), 1)
        rgb = cv2.cvtColor(d.roi_rgb, cv2.COLOR_RGB2BGR)
        strip = np.hstack([rgb, plain, marked])
        strip = cv2.resize(strip, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LINEAR)
        cv2.putText(strip, f"{i} ({s.split})  cup Dice {rows[-1]['cup_dice']:.2f}  vCDR {res.vcdr:.2f} / expert {s.vcdr_expert:.2f}",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(out / f"{i}_red.png"), strip)
        print(i, f"disc Dice {rows[-1]['disc_dice']:.3f} cup Dice {rows[-1]['cup_dice']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "failures.csv", index=False)
    pd.set_option("display.width", 220)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
