"""Stage 5 - Optic cup segmentation (owner: member B).

!!! PLACEHOLDER !!!  A minimal Otsu baseline so the whole pipeline and the evaluation already run.
Member B replaces / extends this: Otsu vs k-means (k = 2-3), morphology, ellipse constrained inside the disc.

How to add a method:
  1. write a function  my_method(disc: DiscResult, cfg: dict) -> CupResult
  2. register it in METHODS below
  3. select it with  cup.method: my_method  in configs/default.yaml  (or --set cup.method=my_method)

Input (all in ROI coordinates, see types.DiscResult):
  disc.roi_channels["green"]  green channel, vessels removed (closing), contrast-stretched, smoothed
  disc.mask                   disc mask from stage 4
  disc.radius                 estimated disc radius in work-scale pixels (use it to size structuring elements)
Output: CupResult with a mask in the SAME ROI coordinates.
"""
from __future__ import annotations  # allows modern type-hint syntax

import cv2            # OpenCV: Otsu, morphology
import numpy as np    # arrays

from .geometry import contour_points, disk_se, ellipse_mask, fill_holes, fit_ellipse, select_component  # shape helpers
from .types import CupResult, DiscResult   # input (stage 4) and output (stage 5)


def cup_otsu(disc: DiscResult, cfg: dict) -> CupResult:
    """Baseline: Otsu threshold of the green channel inside the disc, opening, largest component, ellipse."""
    c = cfg["cup"]                                       # stage-5 parameters
    g = disc.roi_channels["green"]                       # green: best cup contrast (cup = brightest part of the disc)
    inside = disc.mask                                   # only search inside the disc
    if inside.sum() < 50:                                # disc too small to contain a cup
        return CupResult(mask=np.zeros_like(inside), ellipse=None, method="empty", flags=["disc_too_small"])
    thr, _ = cv2.threshold(g[inside].reshape(1, -1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)  # Otsu from disc pixels only
    m = (g > thr) & inside                               # brighter part of the disc = cup candidate
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, disk_se(c["open_diameter_frac"] * 2 * disc.radius)) > 0  # remove small bits
    m = fill_holes(select_component(m, None, None, "largest"))   # biggest blob, holes filled
    e = fit_ellipse(contour_points(m))                   # smooth it with an ellipse
    if e is not None:
        m = ellipse_mask(e, m.shape) & inside          # ellipse kept inside the disc
    return CupResult(mask=m, ellipse=e, method="otsu_placeholder", debug={"cup_threshold": float(thr)})


METHODS = {"otsu": cup_otsu}                             # cup.method name -> function


def segment_cup(disc: DiscResult, cfg: dict) -> CupResult:
    """Run the cup method chosen in the config."""
    method = cfg["cup"]["method"]
    if method not in METHODS:
        raise ValueError(f"unknown cup method {method!r}; available: {list(METHODS)}")
    return METHODS[method](disc, cfg)
