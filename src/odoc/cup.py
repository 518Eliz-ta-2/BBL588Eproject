"""Stage 5 - Optic cup segmentation (owner: member B).

Final method (settings chosen on the Drishti TRAIN split, see the comments under cup: in configs/default.yaml):
  1. take the raw RED channel of the ROI and close it (grayscale closing, disk of 0.05 x disc diameter) to remove vessels,
     then stretch the contrast and smooth it like the other ROI channels (cup_channel)
  2. Otsu threshold from the pixels inside the disc only; the brighter part is the cup candidate (cup_otsu)
  3. opening (0.08 x disc diameter), largest component, fill holes
  4. fit an ellipse to the outline and keep it inside the disc
Red is used because the cup is brighter than the rim by more in red than in green or gray (see the diagnostics in scripts/diag_*.py).

Alternatives, kept registered in METHODS and selected with cup.method:
  otsu       the final method above (cup.channel, cup.closing_frac and cup.use_ellipse change one part of it)
  kmeans     k-means (k = cup.kmeans_k) on the values of one channel inside the disc, cup = brightest cluster, same steps 3-4.
             With k = 2 it gives the same cup as Otsu (1-D data); k = 3 is worse.
  kmeans_rg  k-means on standardised (red, green) values, cup = cluster with the higher mean red, same steps 3-4 (worse on TRAIN)

How to add a method:
  1. write a function  my_method(disc: DiscResult, cfg: dict) -> CupResult
  2. register it in METHODS below
  3. select it with  cup.method: my_method  in configs/default.yaml  (or --set cup.method=my_method)

Input (all in ROI coordinates, see types.DiscResult):
  disc.roi_rgb                raw ROI colours (cup_channel builds the cup channel from it when cup.closing_frac is set)
  disc.roi_fov                field-of-view mask of the ROI
  disc.roi_channels[...]      ready-made red / green / gray channels of stage 3-4 (used when cup.closing_frac is null)
  disc.mask                   disc mask from stage 4
  disc.radius                 estimated disc radius in work-scale pixels (use it to size structuring elements)
Output: CupResult with a mask in the SAME ROI coordinates.
"""
from __future__ import annotations  # allows modern type-hint syntax

import cv2            # OpenCV: Otsu, morphology
import numpy as np    # arrays

from .geometry import contour_points, disk_se, ellipse_mask, fill_holes, fit_ellipse, select_component  # shape helpers
from .preprocess import enhance, smooth, split_channels   # same contrast / smoothing helpers as the ROI channels
from .types import CupResult, DiscResult   # input (stage 4) and output (stage 5)
from .vessels import remove_vessels        # grayscale closing


def cup_channel(disc: DiscResult, cfg: dict, channel: str | None = None) -> np.ndarray:
    """Channel the cup is searched in (cup.channel: green | red | gray; `channel` overrides it).

    cup.closing_frac null: the ready-made ROI channel of stage 3-4 (red/gray closed with vessels.se_diameter_frac_disc,
    green with vessels.se_diameter_frac_cup).
    cup.closing_frac = f: rebuild the channel from the raw ROI colours with a closing of f * disc diameter (at least 3 px),
    then the same contrast stretch and smoothing as the ROI channels, so channels can be compared with the same closing size.
    f = 0: no closing at all (stretch and smoothing only).
    """
    c, r = cfg["cup"], cfg["roi"]
    name = channel or c["channel"]
    if c["closing_frac"] is None:
        return disc.roi_channels[name]
    raw = split_channels(disc.roi_rgb)[name]
    closed = remove_vessels(raw, max(3.0, c["closing_frac"] * 2.0 * disc.radius)) if c["closing_frac"] > 0 else raw
    return smooth(enhance(closed, disc.roi_fov, r["enhance"], r["stretch_percentiles"]), r["smooth"], r["smooth_ksize"])


def cup_otsu(disc: DiscResult, cfg: dict) -> CupResult:
    """Otsu threshold of the cup channel inside the disc, opening, largest component, ellipse (cup.use_ellipse)."""
    c = cfg["cup"]                                       # stage-5 parameters
    g = cup_channel(disc, cfg)                           # red by default (cup = brightest part of the disc)
    inside = disc.mask                                   # only search inside the disc
    if inside.sum() < 50:                                # disc too small to contain a cup
        return CupResult(mask=np.zeros_like(inside), ellipse=None, method="empty", flags=["disc_too_small"])
    thr, _ = cv2.threshold(g[inside].reshape(1, -1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)  # Otsu from disc pixels only
    m = (g > thr) & inside                               # brighter part of the disc = cup candidate
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, disk_se(c["open_diameter_frac"] * 2 * disc.radius)) > 0  # remove small bits
    m = fill_holes(select_component(m, None, None, "largest"))   # biggest blob, holes filled
    e = fit_ellipse(contour_points(m)) if c["use_ellipse"] else None   # smooth it with an ellipse (cup.use_ellipse)
    if e is not None:
        m = ellipse_mask(e, m.shape) & inside          # ellipse kept inside the disc
    return CupResult(mask=m, ellipse=e, method="otsu", debug={"cup_threshold": float(thr)})


def cup_kmeans(disc: DiscResult, cfg: dict) -> CupResult:
    """k-means (k = cup.kmeans_k) on the green-channel values of the disc pixels only; cup = brightest cluster.

    Then: opening, fill holes, largest component, ellipse (optional) kept inside the disc.
    Degenerate cases never raise: they return a mask plus a flag in CupResult.flags.
    """
    from sklearn.cluster import KMeans                   # imported here: only this method needs scikit-learn
    c = cfg["cup"]                                       # stage-5 parameters
    k = int(c["kmeans_k"])
    g = cup_channel(disc, cfg)
    inside = disc.mask
    empty = np.zeros_like(inside)
    if inside.sum() < c["min_disc_pixels"]:              # disc too small to contain a cup
        return CupResult(mask=empty, ellipse=None, method="kmeans", flags=["disc_too_small"])
    vals = g[inside].astype(np.float64).reshape(-1, 1)   # 1-D feature: green intensity
    if len(np.unique(vals)) < k:                         # fewer distinct values than clusters -> k-means undefined
        return CupResult(mask=empty, ellipse=None, method="kmeans", flags=["fewer_levels_than_k"])
    km = KMeans(n_clusters=k, n_init=int(c["kmeans_n_init"]), random_state=int(c["kmeans_seed"])).fit(vals)
    centers = km.cluster_centers_.ravel()
    flags: list[str] = []
    if len(np.unique(km.labels_)) < k:                   # one cluster ended up empty
        flags.append("empty_cluster")
    bright = int(np.argmax(centers))                     # cup = brightest cluster
    m = np.zeros_like(inside)
    m[inside] = km.labels_ == bright
    raw = m
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, disk_se(c["open_diameter_frac"] * 2 * disc.radius)) > 0
    if not m.any():                                      # opening removed everything -> fall back to the raw cluster
        if raw.any():
            flags.append("opening_removed_cup")
            m = raw
        else:
            return CupResult(mask=empty, ellipse=None, method="kmeans", flags=flags + ["empty_cup"])
    m = fill_holes(select_component(m, None, None, "largest"))
    e = None
    if c["use_ellipse"]:
        e = fit_ellipse(contour_points(m))
        if e is None:
            flags.append("ellipse_fit_failed")
        else:
            m = ellipse_mask(e, m.shape) & inside        # ellipse kept inside the disc
    return CupResult(mask=m, ellipse=e, method="kmeans", flags=flags,
                     debug={"cluster_centers": [float(x) for x in np.sort(centers)]})


def cup_kmeans_rg(disc: DiscResult, cfg: dict) -> CupResult:
    """k-means (k = cup.kmeans_k) on standardised (red, green) values of the disc pixels; cup = cluster with the higher mean red.

    Both channels come from cup_channel (same cup.closing_frac for both). Each channel is standardised (zero mean, unit SD)
    over the disc pixels. Then: opening, fill holes, largest component, ellipse (cup.use_ellipse) kept inside the disc.
    Degenerate cases never raise: they return a mask plus a flag in CupResult.flags.
    """
    from sklearn.cluster import KMeans                   # imported here: only the k-means methods need scikit-learn
    c = cfg["cup"]
    k = int(c["kmeans_k"])
    red, green = cup_channel(disc, cfg, "red"), cup_channel(disc, cfg, "green")
    inside = disc.mask
    empty = np.zeros_like(inside)
    if inside.sum() < c["min_disc_pixels"]:
        return CupResult(mask=empty, ellipse=None, method="kmeans_rg", flags=["disc_too_small"])
    flags: list[str] = []
    cols = []
    for ch in (red, green):                              # standardise each channel over the disc
        v = ch[inside].astype(np.float64)
        sd = v.std()
        if sd < 1e-9:                                    # flat channel: keep it as zeros instead of dividing by 0
            flags.append("flat_channel")
            sd = 1.0
        cols.append((v - v.mean()) / sd)
    feats = np.stack(cols, axis=1)
    if len(np.unique(feats, axis=0)) < k:                # fewer distinct points than clusters -> k-means undefined
        return CupResult(mask=empty, ellipse=None, method="kmeans_rg", flags=flags + ["fewer_levels_than_k"])
    km = KMeans(n_clusters=k, n_init=int(c["kmeans_n_init"]), random_state=int(c["kmeans_seed"])).fit(feats)
    if len(np.unique(km.labels_)) < k:
        flags.append("empty_cluster")
    red_vals = red[inside].astype(np.float64)
    means = [red_vals[km.labels_ == j].mean() if (km.labels_ == j).any() else -np.inf for j in range(k)]
    bright = int(np.argmax(means))                       # cup = cluster with the higher mean red
    m = np.zeros_like(inside)
    m[inside] = km.labels_ == bright
    raw = m
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, disk_se(c["open_diameter_frac"] * 2 * disc.radius)) > 0
    if not m.any():                                      # opening removed everything -> fall back to the raw cluster
        if raw.any():
            flags.append("opening_removed_cup")
            m = raw
        else:
            return CupResult(mask=empty, ellipse=None, method="kmeans_rg", flags=flags + ["empty_cup"])
    m = fill_holes(select_component(m, None, None, "largest"))
    e = None
    if c["use_ellipse"]:
        e = fit_ellipse(contour_points(m))
        if e is None:
            flags.append("ellipse_fit_failed")
        else:
            m = ellipse_mask(e, m.shape) & inside
    return CupResult(mask=m, ellipse=e, method="kmeans_rg", flags=flags,
                     debug={"cluster_mean_red": [float(x) for x in means]})


METHODS = {"otsu": cup_otsu, "kmeans": cup_kmeans, "kmeans_rg": cup_kmeans_rg}       # cup.method name -> function


def segment_cup(disc: DiscResult, cfg: dict) -> CupResult:
    """Run the cup method chosen in the config."""
    method = cfg["cup"]["method"]
    if method not in METHODS:
        raise ValueError(f"unknown cup method {method!r}; available: {list(METHODS)}")
    return METHODS[method](disc, cfg)
