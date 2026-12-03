"""Stage 3 - Vessel removal (owner: member A).

Vessels are thin DARK structures on the bright disc. A grayscale morphological closing
(dilation then erosion) with a disk wider than the vessels fills them with the surrounding
brightness while keeping large structures (disc, cup) almost unchanged.
The removed part (closing - original = black top-hat) is a vessel map, useful for figures.
"""
from __future__ import annotations  # allows modern type-hint syntax

import cv2            # OpenCV morphology
import numpy as np    # arrays

from .geometry import disk_se   # disk-shaped structuring element (SE)


def remove_vessels(ch: np.ndarray, se_diameter: float) -> np.ndarray:
    """Grayscale closing: fills dark structures narrower than the structuring element."""
    return cv2.morphologyEx(ch, cv2.MORPH_CLOSE, disk_se(se_diameter))  # closing = dilation, then erosion


def vessel_map(original: np.ndarray, closed: np.ndarray) -> np.ndarray:
    """What the closing removed (= black top-hat): bright where vessels were. Only for figures."""
    return cv2.subtract(closed, original)        # saturating subtraction (no negative values)


def se_diameter_for(radius: float, cfg: dict, channel: str = "red") -> float:
    """SE diameter scales with the estimated disc size, so it works at any image resolution.

    Green (cup channel) and red/gray (disc channels) get separate sizes: vessels are high-contrast in
    green, while a large closing on red widens the bright disc into the dark vessels leaving it.
    """
    v = cfg["vessels"]                                   # stage-3 parameters
    frac = v["se_diameter_frac_cup"] if channel == "green" else v["se_diameter_frac_disc"]  # 0.15 cup / 0.05 disc
    return max(3.0, frac * 2.0 * radius)                 # fraction of the disc DIAMETER, at least 3 px
