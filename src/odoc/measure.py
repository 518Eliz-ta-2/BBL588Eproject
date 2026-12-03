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
