"""Diagnostic C: different ways to measure vCDR on the SAME saved masks (oracle-disc runs, TRAIN).
Mask extent (measure.vcdr), ellipse-based (ellipse fitted to the saved mask outline), row-projection with min_frac 0.05 / 0.1.
Each cell: MAE and signed bias against the mean expert vCDR, with a 95% bootstrap CI (images resampled).
  python scripts/diag_measure.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # make "import odoc" work
import cv2
import numpy as np
import pandas as pd
from odoc import metrics as M
from odoc.config import PROJECT_ROOT
from odoc.geometry import contour_points, fit_ellipse
from odoc.measure import vcdr, vcdr_ellipse, vcdr_projection

RUNS = {"otsu + ellipse": "drishti_base_oracle", "kmeans k=2 + ellipse": "drishti_kmeans_oracle",
        "kmeans k=2, no ellipse": "drishti_kmeans_noellipse_oracle"}
MEASURES = {"mask extent (existing)": lambda c, d, ce, de: vcdr(c, d),
            "ellipse": lambda c, d, ce, de: vcdr_ellipse(ce, de),
            "projection 0.05": lambda c, d, ce, de: vcdr_projection(c, d, 0.05),
            "projection 0.10": lambda c, d, ce, de: vcdr_projection(c, d, 0.10)}


def main():
    root = PROJECT_ROOT / "results"
    lines = ["| cup method | measure | n | MAE [95% CI] | bias (pred - expert) [95% CI] |", "|---|---|---|---|---|"]
    for label, run in RUNS.items():
        df = pd.read_csv(root / run / "per_image.csv")
        vals = {m: [] for m in MEASURES}
        for _, r in df.iterrows():
            c = cv2.imread(str(root / run / "masks" / f"{r['id']}_cup.png"), cv2.IMREAD_GRAYSCALE) > 0
            d = cv2.imread(str(root / run / "masks" / f"{r['id']}_disc.png"), cv2.IMREAD_GRAYSCALE) > 0
            ce, de = fit_ellipse(contour_points(c)), fit_ellipse(contour_points(d))   # ellipse of the saved outline
            for m, f in MEASURES.items():
                vals[m].append(f(c, d, ce, de))
        ref = df["vcdr_expert"].to_numpy(float)
        # sanity: the "existing" measure must reproduce the vcdr_pred column of the run
        assert np.allclose(vals["mask extent (existing)"], df["vcdr_pred"], equal_nan=True), run
        for m in MEASURES:
            err = np.asarray(vals[m], float) - ref
            err = err[np.isfinite(err)]
            lo, hi = M.bootstrap_ci(np.abs(err)); blo, bhi = M.bootstrap_ci(err)
            lines.append(f"| {label} | {m} | {len(err)} | {np.abs(err).mean():.4f} [{lo:.4f}, {hi:.4f}] | {err.mean():+.4f} [{blo:+.4f}, {bhi:+.4f}] |")
    text = "\n".join(lines)
    out = PROJECT_ROOT / "results" / "diag"
    out.mkdir(parents=True, exist_ok=True)
    (out / "measure.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
