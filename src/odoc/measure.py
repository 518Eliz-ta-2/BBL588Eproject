"""Stage 6 - vCDR measurement (owner: member B).

vCDR = D_cup / D_disc, D = vertical diameter (vertical extent of the mask, in pixels).
The same function is used for predictions AND for ground-truth masks, so the definition is identical.
Member B may add the ellipse-based diameter and the vertical-projection cross-check here.
"""
from __future__ import annotations  # allows modern type-hint syntax

import numpy as np    # arrays


def vertical_diameter(mask: np.ndarray) -> int:
    """Height of the mask in pixels = last row - first row that contains the mask."""
    rows = np.flatnonzero(mask.any(axis=1))              # indices of rows with at least one mask pixel
    return 0 if len(rows) == 0 else int(rows[-1] - rows[0] + 1)   # empty mask -> 0


def vcdr(cup: np.ndarray, disc: np.ndarray) -> float:
    """Vertical cup-to-disc ratio (glaucoma indicator: larger = more suspicious)."""
    d = vertical_diameter(disc)
    return float("nan") if d == 0 else vertical_diameter(cup) / d   # no disc -> undefined


# ---- cross-checks (added; the functions above are unchanged) ----

def ellipse_vertical_diameter(e) -> float:
    """Vertical extent (px) of an OpenCV ellipse ((cx, cy), (w, h), angle_deg).

    With semi-axes a = w/2, b = h/2 and rotation t: y(s) = a sin(t) cos(s) + b cos(t) sin(s),
    so the half-height is sqrt(a^2 sin^2 t + b^2 cos^2 t). Returns 0 for None.
    """
    if e is None:
        return 0.0
    (_, _), (w, h), ang = e
    a, b, t = w / 2.0, h / 2.0, np.deg2rad(ang)
    return float(2.0 * np.sqrt((a * np.sin(t)) ** 2 + (b * np.cos(t)) ** 2))


def vertical_projection_diameter(mask: np.ndarray, min_frac: float = 0.05) -> int:
    """Height (rows) of the mask from its row projection, ignoring thin spurs.

    Row profile p[r] = number of mask pixels in row r. A row counts if p[r] >= min_frac * max(p).
    Result = last counted row - first counted row + 1. min_frac = 0 gives the plain extent.
    """
    p = mask.sum(axis=1)
    if p.max() == 0:
        return 0
    rows = np.flatnonzero((p > 0) & (p >= min_frac * p.max()))
    return int(rows[-1] - rows[0] + 1)


def vcdr_ellipse(cup_ellipse, disc_ellipse) -> float:
    """vCDR from two fitted ellipses (nan if the disc ellipse is missing or the cup ellipse is None)."""
    d = ellipse_vertical_diameter(disc_ellipse)
    return float("nan") if d == 0 or cup_ellipse is None else ellipse_vertical_diameter(cup_ellipse) / d


def vcdr_projection(cup: np.ndarray, disc: np.ndarray, min_frac: float = 0.05) -> float:
    """vCDR using the vertical-projection diameter for both masks."""
    d = vertical_projection_diameter(disc, min_frac)
    return float("nan") if d == 0 else vertical_projection_diameter(cup, min_frac) / d
