"""Stage 2 - Optic disc localisation (owner: member A).

Two cues, both classical:
  (a) brightness: the disc is the brightest large blob -> strong Gaussian smoothing, then maximum.
  (b) shape: normalised cross-correlation (NCC) with a synthetic bright-disc template at several
      radii (multi-scale template matching). The best radius also gives a disc-size estimate,
      which sets the ROI size and the structuring-element sizes of stages 3-4.
"combined" maximises  NCC + w * brightness  so a bright artefact without disc shape (or a
disc-shaped dark-surround region that is not bright) does not win alone.
"""
from __future__ import annotations  # allows modern type-hint syntax

import cv2            # OpenCV: template matching, blur, resize
import numpy as np    # arrays / maths

from .geometry import disk_se                  # disk-shaped structuring element
from .types import Localization, Preprocessed  # input (stage 1) and output (stage 2) containers


def disc_template(radius: float, edge_frac: float = 0.15, pad_frac: float = 1.6) -> np.ndarray:
    """Bright disc (1) on dark background (0) with a blurred edge; square side ~ 2 * pad_frac * radius."""
    half = int(np.ceil(pad_frac * radius))              # half side of the square template
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]   # pixel coordinates relative to the centre
    t = (np.hypot(xx, yy) <= radius).astype(np.float32)  # 1 inside the circle, 0 outside
    sigma = max(1.0, edge_frac * radius)                 # blur width, grows with the radius
    return cv2.GaussianBlur(t, (0, 0), sigma)            # soft edge, like a real disc boundary


def ncc_map(img: np.ndarray, template: np.ndarray) -> np.ndarray:
    """NCC (TM_CCOEFF_NORMED) map with the same size as `img`; value at (y, x) = template centred at (x, y)."""
    th, tw = template.shape                          # template height, width
    py, px = th // 2, tw // 2                        # half sizes
    padded = cv2.copyMakeBorder(img, py, th - 1 - py, px, tw - 1 - px, cv2.BORDER_REPLICATE)  # pad so output = input size
    res = cv2.matchTemplate(padded, template, cv2.TM_CCOEFF_NORMED)  # NCC in [-1, 1]; 1 = perfect match
    return np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)    # flat areas give NaN -> treat as worst score


def multiscale_ncc(img: np.ndarray, radii: np.ndarray, downscale: float, edge_frac: float):
    """Per-pixel best NCC over all radii and the index of the radius that gave it."""
    H, W = img.shape
    small = img
    if downscale < 1:                                # shrink the image first: template matching is slow
        small = cv2.resize(img, (max(1, round(W * downscale)), max(1, round(H * downscale))),
                           interpolation=cv2.INTER_AREA)
    best = np.full(small.shape, -1.0, np.float32)    # best NCC so far at every pixel
    idx = np.zeros(small.shape, np.float32)          # which radius gave it
    for i, r in enumerate(radii):                    # try every template size
        t = disc_template(r * downscale, edge_frac)  # template for this radius (in the small image)
        if t.shape[0] >= min(small.shape):           # template larger than the image -> skip
            continue
        m = ncc_map(small, t)                        # NCC map for this radius
        upd = m > best                               # pixels where this radius is better
        best[upd] = m[upd]                           # keep the better score
        idx[upd] = i                                 # remember the radius
    if downscale < 1:                                # back to work resolution
        best = cv2.resize(best, (W, H), interpolation=cv2.INTER_LINEAR)
        idx = cv2.resize(idx, (W, H), interpolation=cv2.INTER_NEAREST)  # nearest keeps whole index numbers
    return best, idx.astype(np.int32)


def _normalise(a: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Rescale values inside `mask` to 0..1 (so brightness and NCC can be added)."""
    lo, hi = float(a[mask].min()), float(a[mask].max())
    return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)   # 1e-6 avoids division by zero


def _argmax(score: np.ndarray, valid: np.ndarray) -> tuple[int, int]:
    """(x, y) of the highest score among the valid pixels."""
    s = np.where(valid, score, -np.inf)                       # invalid pixels can never win
    y, x = np.unravel_index(int(np.argmax(s)), s.shape)       # flat index -> (row, col)
    return int(x), int(y)


def localize(pre: Preprocessed, cfg: dict) -> Localization:
    """Full stage 2: find the disc centre and estimate its radius."""
    c = cfg["localize"]                                  # stage-2 parameters
    fov = pre.fov
    ch = pre.channels[c["channel"]].astype(np.float32)   # channel used for localisation (gray by default)
    filled = ch.copy()
    filled[~fov] = ch[fov].mean()               # hide the FOV border (a strong false edge)

    D = pre.fov_diameter                                 # FOV diameter in work px (~800)
    radii = np.linspace(c["radius_frac"][0] * D, c["radius_frac"][1] * D, int(c["n_scales"]))  # candidate disc radii, as fractions of the FOV
    r_mid = float(radii.mean())                          # typical radius

    # (a) brightness cue
    bright = cv2.GaussianBlur(filled, (0, 0), c["bright_sigma_frac"] * r_mid)  # strong blur: keeps only large bright blobs
    bright_n = _normalise(bright, fov)                   # scale to 0..1

    # (b) shape cue: multi-scale template matching
    ncc, scale_idx = multiscale_ncc(filled, radii, float(c["match_downscale"]), float(c["template_edge_frac"]))

    # the disc centre must be at least one minimum radius inside the FOV
    valid = cv2.erode(fov.astype(np.uint8), disk_se(2 * radii[0] + 1)).astype(bool)  # shrink FOV by the smallest radius
    if not valid.any():                                  # FOV too small -> fall back to the whole FOV
        valid = fov

    method = c["method"]                                 # which cue(s) decide
    if method == "brightest":
        score = bright_n                                 # brightness only
    elif method == "template":
        score = ncc                                      # shape only
    elif method == "combined":
        score = ncc + float(c["brightness_weight"]) * bright_n   # our choice: shape + weighted brightness
    else:
        raise ValueError(f"unknown localisation method {method!r}")

    x, y = _argmax(score, valid)                         # chosen disc centre
    bx, by = _argmax(bright_n, valid)                    # brightness-only answer (for ablation / figures)
    tx, ty = _argmax(ncc, valid)                         # template-only answer (for ablation / figures)
    # size estimate = radius of the best-matching template at the chosen point (used for the ROI and the
    # structuring elements in every mode, so the localisation variants differ only in WHERE the disc is)
    radius = float(radii[scale_idx[y, x]])
    return Localization(center=(float(x), float(y)), radius=radius, score=float(score[y, x]), method=method,
                        brightest=(float(bx), float(by)), template_best=(float(tx), float(ty)),
                        debug={"brightness_map": bright_n, "ncc_map": ncc, "score_map": np.where(valid, score, np.nan)})
