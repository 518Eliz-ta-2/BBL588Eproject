"""Small geometric helpers shared by several stages (masks, ellipses, structuring elements)."""
from __future__ import annotations  # allows modern type-hint syntax

import cv2                          # OpenCV: ellipse fitting/drawing, connected components, resize
import numpy as np                  # arrays / maths
from scipy import ndimage as ndi    # SciPy: binary hole filling

from .types import Box, Ellipse     # type names: ROI box and OpenCV ellipse


def disk_se(diameter: float) -> np.ndarray:
    """Disk-shaped structuring element with an odd diameter >= 3."""
    d = max(3, int(round(diameter)))     # round to whole pixels, minimum 3
    d += (d + 1) % 2                     # even -> add 1 (odd size has a clear centre pixel)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))  # filled circle of 1s


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill background regions fully enclosed by the mask (e.g. dark vessel gaps inside the disc)."""
    return ndi.binary_fill_holes(mask)


def select_component(mask: np.ndarray, center: tuple[float, float] | None, max_dist: float | None,
                     mode: str = "near_center") -> np.ndarray:
    """Keep one connected component.

    near_center: the largest component whose centroid is within `max_dist` of `center`
                 (falls back to the largest component if none is close).
    largest:     the largest component.
    """
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)  # label regions, get areas + centroids
    if n <= 1:                                       # only background -> empty result
        return np.zeros(mask.shape, bool)
    ids = list(range(1, n))                          # all region labels (0 = background)
    if mode == "near_center" and center is not None and max_dist is not None:
        near = [i for i in ids if np.hypot(cents[i][0] - center[0], cents[i][1] - center[1]) <= max_dist]  # regions close to the localised centre
        if near:                                     # if none is close, keep all candidates
            ids = near
    best = max(ids, key=lambda i: stats[i, cv2.CC_STAT_AREA])   # largest remaining region
    return lab == best                               # mask of that region only


def contour_points(mask: np.ndarray) -> np.ndarray | None:
    """Points (N, 2) float32 of the largest external contour, or None."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)  # outer outlines, every pixel
    if not cs:                                       # no region -> no outline
        return None
    c = max(cs, key=cv2.contourArea)                 # biggest outline
    return c.reshape(-1, 2).astype(np.float32)       # as an (N, 2) list of (x, y)


def fit_ellipse(points: np.ndarray) -> Ellipse | None:
    """Direct least-squares ellipse fit (Fitzgibbon et al.); needs >= 6 points."""
    if points is None or len(points) < 6:            # an ellipse has 5 parameters -> need enough points
        return None
    e = cv2.fitEllipseDirect(points.reshape(-1, 1, 2).astype(np.float32))  # Fitzgibbon fit: always returns an ellipse
    (cx, cy), (w, h), ang = e                        # centre, full axis lengths, rotation (degrees)
    if not np.all(np.isfinite([cx, cy, w, h, ang])) or w <= 1 or h <= 1:  # reject broken / degenerate fits
        return None
    return (float(cx), float(cy)), (float(w), float(h)), float(ang)


def ellipse_residual(points: np.ndarray, e: Ellipse) -> np.ndarray:
    """Approximate distance (px) of each point from the ellipse boundary."""
    (cx, cy), (w, h), ang = e
    a, b = w / 2.0, h / 2.0                          # semi-axes
    t = np.deg2rad(ang)                              # rotation in radians
    dx, dy = points[:, 0] - cx, points[:, 1] - cy    # points relative to the centre
    xr = dx * np.cos(t) + dy * np.sin(t)             # rotate points into the ellipse's own axes
    yr = -dx * np.sin(t) + dy * np.cos(t)
    rho = np.sqrt((xr / a) ** 2 + (yr / b) ** 2)     # = 1 exactly on the ellipse, <1 inside, >1 outside
    return np.abs(rho - 1.0) * np.sqrt(a * b)        # turn into an approximate pixel distance


def fit_ellipse_robust(points: np.ndarray, init: Ellipse | None = None, init_tol: float | None = None,
                       iters: int = 5, k: float = 2.5) -> tuple[Ellipse | None, np.ndarray]:
    """Ellipse fit with iterative rejection of outlier points (median + k * MAD of residuals).

    If an initial ellipse is given, the first fit only uses points within `init_tol` px of it,
    so clusters of spurious edges cannot pull the first estimate away.
    """
    keep = np.ones(len(points), bool)                # start: use every point
    if init is not None and init_tol is not None:
        keep = ellipse_residual(points, init) <= init_tol   # only points close to the initial (Otsu) ellipse
    e = None
    for _ in range(iters):                           # at most `iters` fit / reject rounds
        if keep.sum() < 6:                           # too few points left to fit
            break
        e_new = fit_ellipse(points[keep])            # fit using the current inliers
        if e_new is None:
            break
        e = e_new
        res = ellipse_residual(points, e)            # distance of every point to the new ellipse
        med = np.median(res[keep])                   # typical residual
        mad = np.median(np.abs(res[keep] - med)) * 1.4826 + 1e-6   # robust spread (MAD scaled like a std)
        new_keep = res <= med + k * mad              # inliers = residual below median + 2.5 * MAD
        if np.array_equal(new_keep, keep):           # inlier set stopped changing -> converged
            break
        keep = new_keep
    return e, keep                                   # final ellipse and which points were inliers


def ellipse_mask(e: Ellipse, shape: tuple[int, int]) -> np.ndarray:
    """Filled ellipse as a boolean mask of the given size."""
    canvas = np.zeros(shape[:2], np.uint8)           # black image
    cv2.ellipse(canvas, e, 1, -1)                    # draw the ellipse filled (thickness -1) with value 1
    return canvas.astype(bool)


def axis_ratio(e: Ellipse) -> float:
    """Major / minor axis (1 = circle). Used to reject very elongated fits."""
    w, h = e[1]
    return max(w, h) / max(1e-6, min(w, h))          # 1e-6 avoids division by zero


def crop_box(center: tuple[float, float], half: float, shape: tuple[int, int]) -> Box:
    """Square box of half side `half` around `center`, clipped to the image borders."""
    H, W = shape[:2]
    cx, cy = center
    x0 = int(max(0, np.floor(cx - half)))            # left, not below 0
    y0 = int(max(0, np.floor(cy - half)))            # top, not below 0
    x1 = int(min(W, np.ceil(cx + half)))             # right, not past the image width
    y1 = int(min(H, np.ceil(cy + half)))             # bottom, not past the image height
    return x0, y0, x1, y1


def roi_to_full(mask_roi: np.ndarray, box: Box, work_shape: tuple[int, int],
                orig_shape: tuple[int, int]) -> np.ndarray:
    """Paste a ROI mask into the work image, then resize to the original resolution."""
    x0, y0, x1, y1 = box
    canvas = np.zeros(work_shape[:2], np.float32)    # empty work-size image
    canvas[y0:y1, x0:x1] = mask_roi.astype(np.float32)   # put the ROI mask back in its place
    H, W = orig_shape[:2]
    full = cv2.resize(canvas, (W, H), interpolation=cv2.INTER_LINEAR)   # upscale to original size (smooth)
    return full >= 0.5                               # threshold back to a binary mask


def resize_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Resize a binary mask to (H, W) with smooth interpolation + 0.5 threshold (cleaner edges than nearest)."""
    H, W = shape[:2]
    return cv2.resize(mask.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) >= 0.5
