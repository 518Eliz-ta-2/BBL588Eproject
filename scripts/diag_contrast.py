"""Diagnostic: cup-vs-rim contrast per channel (analysis only, TRAIN, expert disc).
Contrast of one image = (mean of the channel in the expert cup - mean in the expert rim) / SD of the channel over the disc,
where rim = expert disc minus expert cup. Reported as the mean over the images, for the ready-made ROI channels
(red/gray closed at 0.05, green at 0.15) and for channels closed by the cup stage at the same size (cup.closing_frac).
  python scripts/diag_contrast.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # make "import odoc" work
import numpy as np
import pandas as pd
from odoc import metrics as M
from odoc.config import PROJECT_ROOT, data_root, load_config, with_overrides
from odoc.cup import cup_channel
from odoc.datasets import load_samples
from odoc.geometry import resize_mask
from odoc.preprocess import preprocess
from odoc.disc import disc_from_mask

CHANNELS = ("red", "green", "gray")
SETTINGS = {"ready-made": None, "closing 0.05": 0.05, "closing 0.15": 0.15}


def main():
    cfg = load_config()
    samples = load_samples("drishti", data_root(cfg, None), "train", cfg)
    rows = []
    for s in samples:
        gd, gc = s.load_gt()
        pre = preprocess(s.load_image(), cfg)
        d = disc_from_mask(pre, gd, cfg)                 # expert disc, ROI prepared as in the pipeline
        x0, y0, x1, y1 = d.box
        cup = resize_mask(gc, d.work_shape)[y0:y1, x0:x1] & d.mask
        rim = d.mask & ~cup
        for sname, frac in SETTINGS.items():
            c2 = with_overrides(cfg, {"cup.closing_frac": frac})
            for ch in CHANNELS:
                g = cup_channel(d, c2, ch).astype(float)
                rows.append({"id": s.id, "setting": sname, "channel": ch,
                             "contrast": (g[cup].mean() - g[rim].mean()) / g[d.mask].std()})
    df = pd.DataFrame(rows)
    out = PROJECT_ROOT / "results" / "diag"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "contrast_per_image.csv", index=False)
    lines = ["| channel setting | channel | mean contrast [95% CI] | SD over images | median |", "|---|---|---|---|---|"]
    for sname in SETTINGS:
        for ch in CHANNELS:
            v = df[(df.setting == sname) & (df.channel == ch)]["contrast"].to_numpy()
            lo, hi = M.bootstrap_ci(v)
            lines.append(f"| {sname} | {ch} | {v.mean():.3f} [{lo:.3f}, {hi:.3f}] | {v.std(ddof=1):.3f} | {np.median(v):.3f} |")
    wide = df[df.setting == "ready-made"].pivot(index="id", columns="channel", values="contrast")
    lines.append("")
    for a, b in (("red", "green"), ("red", "gray")):
        dd = (wide[a] - wide[b]).to_numpy()
        lo, hi = M.bootstrap_ci(dd)
        lines.append(f"paired difference {a} - {b} (ready-made): {dd.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], {a} larger in {(dd > 0).sum()}/{len(dd)} images")
    text = "\n".join(lines)
    (out / "contrast.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
