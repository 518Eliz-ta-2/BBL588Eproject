"""Figures: result overlays and step-by-step stage panels (for slides and the report)."""
from __future__ import annotations  # allows modern type-hint syntax

from pathlib import Path

import cv2            # OpenCV drawing / resize
import numpy as np    # arrays

GT_COLOR = (0, 255, 0)          # ground truth: green
DISC_COLOR = (0, 255, 255)      # predicted disc: cyan
CUP_COLOR = (255, 255, 0)       # predicted cup: yellow


def _draw(img, mask, color, thickness):
    """Draw the outline of `mask` on `img` (in place)."""
    if mask is None or not mask.any():                   # nothing to draw
        return
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # outlines
    cv2.drawContours(img, cs, -1, color, thickness)      # -1 = draw all outlines


def overlay(rgb, disc_pred, cup_pred, disc_gt=None, cup_gt=None, size=600, text=None) -> np.ndarray:
    """Crop around the disc and draw GT (green) and predicted (cyan disc, yellow cup) contours.
    Either the prediction or the ground truth may be None (e.g. GT-only figures of the dataset)."""
    masks = [m for m in (disc_gt, disc_pred) if m is not None]
    ref = np.logical_or.reduce(masks) if masks else np.zeros(rgb.shape[:2], bool)   # union of the discs
    ys, xs = np.nonzero(ref)
    H, W = rgb.shape[:2]
    if len(xs):
        cx, cy = xs.mean(), ys.mean()                    # crop centre = centre of the disc(s)
        half = 0.8 * max(xs.max() - xs.min(), ys.max() - ys.min())   # crop a bit larger than the disc
    else:
        cx, cy, half = W / 2, H / 2, min(H, W) / 4       # no disc -> centre of the image
    x0, x1 = int(max(0, cx - half)), int(min(W, cx + half))   # crop limits, clipped to the image
    y0, y1 = int(max(0, cy - half)), int(min(H, cy + half))
    crop = np.ascontiguousarray(rgb[y0:y1, x0:x1]).copy()     # copy so the original image is not drawn on
    th = max(1, int(round(crop.shape[0] / 200)))         # line thickness grows with the crop size
    for m, col in ((disc_gt, GT_COLOR), (cup_gt, GT_COLOR), (disc_pred, DISC_COLOR), (cup_pred, CUP_COLOR)):
        if m is not None:
            _draw(crop, m[y0:y1, x0:x1], col, th)        # crop the mask the same way, then draw
    s = size / max(crop.shape[:2])                       # scale so the longer side = `size` px
    crop = cv2.resize(crop, (round(crop.shape[1] * s), round(crop.shape[0] * s)), interpolation=cv2.INTER_AREA)
    if text:                                             # optional caption (e.g. Dice value), one line per '\n'
        for i, line in enumerate(text.split("\n")):
            cv2.putText(crop, line, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return crop


PANEL_ORDER = [   # (debug-image key, panel title) in the order shown in the step-by-step figure
    ("pre_work_rgb", "1. input (scale-normalised)"), ("pre_fov", "1. FOV mask"),
    ("pre_enh_gray", "1. enhanced gray"), ("loc_brightness_map", "2. brightness map"),
    ("loc_ncc_map", "2. template NCC map"), ("loc_score_map", "2. combined score"),
    ("roi_rgb", "2. ROI"), ("roi_red_raw", "3. ROI red (raw)"), ("roi_red_vessels", "3. removed vessels"),
    ("roi_red_closed", "3. after closing"), ("roi_red", "4. enhanced + smoothed"),
    ("background_corrected", "4. background corrected"), ("otsu_region", "4. Otsu region (prior)"),
    ("otsu_binary", "4. Otsu"), ("otsu_mask", "4. open + fill + component"),
    ("canny_edges", "4. Canny edges"), ("edge_points", "4. edges kept for fit"), ("final", "4. disc result"),
]


def stage_panel(disc, path: str | Path, cup_mask=None, title: str = "") -> None:
    """Save a grid with every intermediate step of stages 1-4 for one image."""
    import matplotlib
    matplotlib.use("Agg")                                # draw to files only (no window)
    import matplotlib.pyplot as plt

    dbg = dict(disc.debug)                               # all intermediate images saved by the stages
    final = np.ascontiguousarray(disc.roi_rgb).copy()
    _draw(final, disc.mask, DISC_COLOR, 2)               # final disc outline on the ROI
    if cup_mask is not None:
        _draw(final, cup_mask, CUP_COLOR, 2)
    dbg["final"] = final
    if "pre_work_rgb" in dbg:                            # mark the ROI box on the full image
        marked = np.ascontiguousarray(dbg["pre_work_rgb"]).copy()
        x0, y0, x1, y1 = disc.box
        cv2.rectangle(marked, (x0, y0), (x1 - 1, y1 - 1), (255, 255, 0), 3)
        dbg["pre_work_rgb"] = marked
    items = [(k, t) for k, t in PANEL_ORDER if k in dbg] # only steps that exist in this run
    ncol = 4                                             # 4 panels per row
    nrow = int(np.ceil(len(items) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.6 * nrow))
    for ax in np.ravel(axes):
        ax.axis("off")                                   # no axes / ticks
    for ax, (k, t) in zip(np.ravel(axes), items):
        im = dbg[k]
        ax.imshow(im, cmap=None if im.ndim == 3 else "gray")   # colour or gray image
        ax.set_title(t, fontsize=10)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)                                       # free memory
