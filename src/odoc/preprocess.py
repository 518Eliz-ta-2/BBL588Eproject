"""Stage 1 - Preprocessing (owner: member A).

1. Field-of-view (FOV) mask: threshold the red channel, keep the largest component, fill holes.
2. Scale normalisation: resize so the FOV has a fixed width -> all later sizes (disc radius,
   structuring elements) are comparable across datasets and cameras.
3. Contrast enhancement inside the FOV (percentile stretch / histogram equalisation / CLAHE).
4. Smoothing (Gaussian or median).
Red channel -> disc, green channel -> cup, gray -> localisation.
"""
from __future__ import annotations  # allows modern type-hint syntax

import cv2            # OpenCV: image processing (morphology, resize, blur, contours)
import numpy as np    # arrays / maths

from .geometry import disk_se, fill_holes   # disk-shaped structuring element, hole filling
from .types import Preprocessed             # container for the stage-1 output


def fov_mask(rgb: np.ndarray, threshold: float, convex_hull: bool = True) -> np.ndarray:
    """Threshold the red channel, keep the largest component, fill holes.

    The field of view is a convex shape (a circle, sometimes cut at top/bottom), so its convex hull
    also recovers dark retina at the FOV edge (e.g. a dark macula) that falls below the threshold.
    """
    red = rgb[..., 0]                                     # red channel: retina is bright, black border is ~0
    m = (red > threshold).astype(np.uint8)                # 1 = retina, 0 = black camera border
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, disk_se(7))   # opening removes small noisy specks
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)  # label connected regions
    if n <= 1:                                   # no dark border at all: whole image is FOV
        return np.ones(red.shape, bool)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))  # label of the largest region (label 0 = background)
    m = fill_holes(lab == k)                              # keep only that region, fill dark holes inside
    if convex_hull:
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)  # outline
        hull = np.zeros(m.shape, np.uint8)                                  # empty image
        cv2.fillConvexPoly(hull, cv2.convexHull(np.vstack(cs)), 1)   # hull of the outline = hull of the region
        m = hull.astype(bool)
    return m


def fov_diameter(mask: np.ndarray) -> float:
    """FOV diameter = largest of horizontal / vertical extent (FOV is often cut at top and bottom)."""
    cols = np.flatnonzero(mask.any(0))           # columns that contain FOV pixels
    rows = np.flatnonzero(mask.any(1))           # rows that contain FOV pixels
    if len(cols) == 0:                           # empty mask -> use the image size
        return float(max(mask.shape))
    return float(max(cols[-1] - cols[0] + 1, rows[-1] - rows[0] + 1))  # width or height, whichever is larger


def enhance(ch: np.ndarray, mask: np.ndarray, method: str, percentiles=(1, 99)) -> np.ndarray:
    """Contrast enhancement computed from pixels inside `mask` only. Pixels outside mask -> 0."""
    vals = ch[mask] if mask.any() else ch.ravel()  # statistics only from inside the FOV (ignore black border)
    if method == "none":
        out = ch.copy()                            # no enhancement
    elif method == "stretch":                      # percentile contrast stretch (our choice)
        lo, hi = np.percentile(vals, percentiles)  # 1st and 99th percentile intensities
        if hi <= lo:                               # flat image -> nothing to stretch
            out = ch.copy()
        else:
            out = np.clip((ch.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)  # map lo..hi to 0..255
    elif method == "equalize":                     # histogram equalisation (inside FOV only)
        hist = np.bincount(vals.ravel(), minlength=256).astype(np.float64)  # histogram of 256 grey levels
        cdf = hist.cumsum()                        # cumulative histogram
        cdf_min = cdf[cdf > 0][0]                  # first non-zero value
        lut = np.round((cdf - cdf_min) / max(cdf[-1] - cdf_min, 1.0) * 255.0)  # look-up table old -> new level
        out = np.clip(lut, 0, 255).astype(np.uint8)[ch]                        # apply the table to every pixel
    elif method == "clahe":                        # local (tile-based) equalisation with a clip limit
        out = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(ch)
    else:
        raise ValueError(f"unknown enhance method {method!r}")
    out = out.copy()
    out[~mask] = 0                                 # outside the FOV -> black
    return out


def smooth(ch: np.ndarray, method: str, ksize: int) -> np.ndarray:
    """Noise reduction with a Gaussian or median filter."""
    if method == "none" or ksize <= 1:           # no smoothing
        return ch
    k = int(ksize) | 1                           # force an odd kernel size (OpenCV needs odd)
    if method == "gaussian":
        return cv2.GaussianBlur(ch, (k, k), 0)   # sigma computed automatically from k
    if method == "median":
        return cv2.medianBlur(ch, k)
    raise ValueError(f"unknown smoothing method {method!r}")


def split_channels(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Red (best disc contrast), green (best cup/vessel contrast), gray (for localisation)."""
    return {"red": rgb[..., 0], "green": rgb[..., 1], "gray": cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)}


def preprocess(rgb: np.ndarray, cfg: dict) -> Preprocessed:
    """Full stage 1: FOV mask -> resize to a fixed FOV width -> enhance + smooth each channel."""
    p = cfg["preprocess"]                                          # stage-1 parameters from default.yaml
    H, W = rgb.shape[:2]                                           # original height, width
    fov0 = fov_mask(rgb, p["fov_threshold"], p.get("fov_convex_hull", True))  # FOV at original size
    d0 = fov_diameter(fov0)                                        # FOV diameter in original pixels
    scale = p["work_fov_diameter"] / d0                            # e.g. 800 / 1900 -> every image gets FOV 800 px
    size = (max(1, round(W * scale)), max(1, round(H * scale)))    # new (width, height)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR     # INTER_AREA is best for shrinking
    work = cv2.resize(rgb, size, interpolation=interp)             # the "work" image used by all later stages
    fov = cv2.resize(fov0.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)  # resize mask (nearest keeps it binary)
    if p["fov_erode_px"] > 0:                                      # optionally shrink the FOV a little
        fov = cv2.erode(fov.astype(np.uint8), disk_se(2 * p["fov_erode_px"] + 1)).astype(bool)  # removes the bright rim at the FOV edge

    channels = {name: smooth(enhance(ch, fov, p["enhance"], p["stretch_percentiles"]), p["smooth"], p["smooth_ksize"])
                for name, ch in split_channels(work).items()}      # enhance then smooth red, green, gray
    return Preprocessed(rgb=work, fov=fov, channels=channels, scale=scale, orig_shape=(H, W),
                        fov_diameter=d0 * scale,                   # FOV diameter in work pixels
                        debug={"work_rgb": work, "fov": fov, "enh_gray": channels["gray"],
                               "enh_red": channels["red"], "enh_green": channels["green"]})  # kept for figures
