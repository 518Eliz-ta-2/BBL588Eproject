"""Data structures shared by all stages.

THIS FILE IS THE CONTRACT BETWEEN TEAM MEMBERS.
Stages 1-4 (member A) produce a `DiscResult`; stages 5-6 (member B) consume it.
Change field names/meanings only after agreeing with each other.

Coordinate conventions
- "original" = pixel grid of the image file on disk (ground-truth masks live here).
- "work"     = image resized so its field of view is `preprocess.work_fov_diameter` px wide.
               work = original * scale
- "roi"      = crop of the work image given by `box = (x0, y0, x1, y1)` (x1, y1 exclusive).
- Points are (x, y). Arrays are indexed [row, col] = [y, x].
- Images are RGB uint8. Masks are bool.
"""
from __future__ import annotations  # allows modern type-hint syntax

from dataclasses import dataclass, field   # @dataclass = class that is just a bundle of named fields
from typing import Callable, Optional      # Optional[X] = "X or None"; Callable = a function

import numpy as np                          # images and masks are numpy arrays

Box = tuple[int, int, int, int]             # ROI rectangle (x0, y0, x1, y1)
Ellipse = tuple[tuple[float, float], tuple[float, float], float]  # OpenCV RotatedRect ((cx, cy), (w, h), angle)


@dataclass
class Sample:
    """One image of a dataset with lazy access to pixels and ground truth."""
    id: str                          # image name, e.g. "drishtiGS_001"
    dataset: str                     # "drishti", ...
    split: str                       # "train" | "test"
    image_path: str                  # file on disk (pixels are read only when needed = "lazy")
    label: Optional[int]             # 1 = glaucoma, 0 = normal, None = unknown/excluded
    vcdr_expert: Optional[float]     # reference vCDR = mean of the experts' values (Drishti), else None
    gt_loader: Callable[[], tuple[np.ndarray, np.ndarray]] = field(repr=False)  # function that reads the GT masks
    vcdr_experts: Optional[tuple[float, ...]] = None   # each expert's own vCDR (Drishti: 4 values)

    def load_image(self) -> np.ndarray:
        from .io_utils import imread_rgb     # imported here to avoid a circular import
        return imread_rgb(self.image_path)   # read the fundus image as RGB

    def load_gt(self) -> tuple[np.ndarray, np.ndarray]:
        """(disc_mask, cup_mask) in original coordinates, bool."""
        return self.gt_loader()              # call the stored loader function


@dataclass
class Preprocessed:
    """Output of stage 1."""
    rgb: np.ndarray                  # work-scale RGB uint8
    fov: np.ndarray                  # work-scale field-of-view mask
    channels: dict[str, np.ndarray]  # work-scale enhanced + smoothed uint8: "red", "green", "gray"
    scale: float                     # work = original * scale
    orig_shape: tuple[int, int]      # (H, W) of the original image
    fov_diameter: float              # FOV diameter in work px
    debug: dict = field(default_factory=dict)   # intermediate images kept for figures

    @property
    def work_shape(self) -> tuple[int, int]:
        return self.rgb.shape[:2]    # (H, W) of the resized "work" image


@dataclass
class Localization:
    """Output of stage 2 (work coordinates)."""
    center: tuple[float, float]      # chosen disc centre (x, y)
    radius: float                    # estimated disc radius (from the best-matching template)
    score: float                     # score of the chosen point (higher = more confident)
    method: str                      # "brightest" | "template" | "combined"
    brightest: tuple[float, float]   # where the brightness-only method would have put the disc
    template_best: tuple[float, float]  # where template-matching-only would have put it
    debug: dict = field(default_factory=dict)   # score maps for figures


@dataclass
class DiscResult:
    """Output of stages 2-4. Input for stage 5 (cup)."""
    box: Box                         # ROI in work coordinates
    scale: float                     # work = original * scale
    orig_shape: tuple[int, int]      # (H, W) of the original image
    work_shape: tuple[int, int]      # (H, W) of the work image
    center: tuple[float, float]      # localised disc centre (work coordinates)
    radius: float                    # estimated disc radius (work px)
    roi_rgb: np.ndarray              # raw ROI, RGB uint8
    roi_fov: np.ndarray              # FOV mask inside the ROI
    roi_channels: dict[str, np.ndarray]  # ROI channels after vessel removal + ROI enhancement + smoothing:
                                         # "red", "green", "gray"  (uint8)  <-- member B uses "green"
    mask: np.ndarray                 # disc mask, ROI coordinates
    ellipse: Optional[Ellipse]       # fitted disc ellipse/circle, ROI coordinates (None if not fitted)
    method: str                      # which refinement actually produced `mask`
    flags: list[str] = field(default_factory=list)   # warnings / fallbacks used (for failure analysis)
    debug: dict = field(default_factory=dict)        # intermediate images for figures

    def to_full(self, mask_roi: np.ndarray) -> np.ndarray:
        """Map a ROI-coordinate mask (disc or cup) back to an original-resolution mask."""
        from .geometry import roi_to_full    # imported here to avoid a circular import
        return roi_to_full(mask_roi, self.box, self.work_shape, self.orig_shape)

    def center_original(self) -> tuple[float, float]:
        return self.center[0] / self.scale, self.center[1] / self.scale   # work -> original pixels


@dataclass
class CupResult:
    """Output of stage 5 (ROI coordinates, same ROI as the DiscResult)."""
    mask: np.ndarray                 # cup mask in ROI coordinates
    ellipse: Optional[Ellipse]       # fitted cup ellipse (None if not fitted)
    method: str                      # which cup method produced the mask
    flags: list[str] = field(default_factory=list)   # warnings / fallbacks
    debug: dict = field(default_factory=dict)        # intermediate images


@dataclass
class PipelineOutput:
    disc: DiscResult                 # everything from stages 1-4
    cup: CupResult                   # everything from stage 5
    disc_full: np.ndarray            # original resolution
    cup_full: np.ndarray             # original resolution
    vcdr: float                      # vertical cup-to-disc ratio (stage 6)
    timings: dict[str, float]        # seconds spent in each stage
