"""Stage 4 - Optic disc segmentation (owner: member A).

Inside the ROI (around the localised disc):
  1. vessel removal (stage 3) on each channel, ROI-level contrast stretch, smoothing
  2. Otsu threshold of the disc channel (red by default)
  3. morphological opening -> hole filling -> one connected component (near the localised centre)
  4. boundary refinement, one of:
       canny_ellipse   : Canny edges lying in a band around the Otsu boundary and whose intensity
                         drops outward, robust direct least-squares ellipse fit (outliers rejected)
       contour_ellipse : ellipse fit to the Otsu contour
       hough           : circular Hough transform restricted to plausible radii
       none            : Otsu mask as is
     A refined shape that is implausible (area or axis ratio) falls back to contour_ellipse,
     and the fallback is recorded in `flags`.
"""
from __future__ import annotations  # allows modern type-hint syntax

import cv2            # OpenCV: Otsu, Sobel, Canny, Hough, morphology
import numpy as np    # arrays / maths

from .geometry import (axis_ratio, contour_points, crop_box, disk_se, ellipse_mask, fill_holes, fit_ellipse,
                       fit_ellipse_robust, resize_mask, select_component)   # shape helpers
from .preprocess import enhance, smooth, split_channels              # reused stage-1 tools, now inside the ROI
from .types import DiscResult, Localization, Preprocessed            # data containers
from .vessels import remove_vessels, se_diameter_for, vessel_map     # stage 3


# ----------------------------------------------------------------------------- ROI preparation
def prepare_roi(pre: Preprocessed, center: tuple[float, float], radius: float, cfg: dict) -> dict:
    """Crop the ROI and build the ROI channels used by stages 4 and 5."""
    r = cfg["roi"]                                                       # ROI parameters
    half = max(r["half_size_factor"] * radius, r["min_half_frac"] * pre.fov_diameter)  # half side = 2 x radius (but not too small)
    box = crop_box(center, half, pre.work_shape)                         # square around the localised centre
    x0, y0, x1, y1 = box
    roi_rgb = pre.rgb[y0:y1, x0:x1]                                      # crop the RGB work image
    roi_fov = pre.fov[y0:y1, x0:x1]                                      # crop the FOV mask
    if not roi_fov.any():                                                # ROI fully outside FOV (should not happen)
        roi_fov = np.ones(roi_fov.shape, bool)                           # -> treat the whole ROI as valid

    channels, debug = {}, {"roi_rgb": roi_rgb}
    for name, raw in split_channels(roi_rgb).items():                    # red, green, gray of the RAW crop
        se_d = se_diameter_for(radius, cfg, name)                        # SE size: 0.05 x disc diam (red/gray), 0.15 (green)
        closed = remove_vessels(raw, se_d) if cfg["vessels"]["enabled"] else raw   # stage 3: closing removes vessels
        enh = smooth(enhance(closed, roi_fov, r["enhance"], r["stretch_percentiles"]), r["smooth"], r["smooth_ksize"])  # re-stretch contrast using ROI pixels only, then smooth
        channels[name] = enh                                             # final channel used by Otsu (disc) / member B (cup)
        debug[f"roi_{name}_raw"] = raw                                   # kept for figures
        debug[f"roi_{name}_closed"] = closed
        if cfg["vessels"]["enabled"]:
            debug[f"roi_{name}_vessels"] = vessel_map(raw, closed)       # what the closing removed
        debug[f"roi_{name}"] = enh
    return {"box": box, "rgb": roi_rgb, "fov": roi_fov, "channels": channels, "debug": debug,
            "center": (center[0] - x0, center[1] - y0)}                  # centre converted to ROI coordinates


# ----------------------------------------------------------------------------- refinement helpers
def _canny(img: np.ndarray, mask: np.ndarray, high_pct: float, low_ratio: float):
    """Canny edges with thresholds set automatically from the gradient strength in this ROI."""
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)       # horizontal gradient
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)       # vertical gradient
    mag = np.hypot(gx, gy)                               # gradient magnitude
    vals = mag[mask] if mask.any() else mag.ravel()      # only pixels inside the FOV
    high = float(np.percentile(vals, high_pct))          # high threshold = high_pct-th percentile of the magnitude
    high = max(high, 1.0)                                # never 0 (flat image)
    edges = cv2.Canny(img, low_ratio * high, high, L2gradient=True) > 0   # low threshold = 0.4 x high (hysteresis)
    return edges, gx, gy, high


def _plausible(shape_mask: np.ndarray, ref: np.ndarray, e, d: dict) -> bool:
    """Sanity check of a refined shape against the Otsu mask (area and elongation)."""
    a, b = shape_mask.sum(), ref.sum()                   # areas in pixels
    if a == 0 or b == 0:                                 # empty shape -> not plausible
        return False
    ratio = a / b                                        # refined area / Otsu area
    if not (1.0 / d["max_area_ratio"] <= ratio <= d["max_area_ratio"]):   # more than 2x bigger or smaller -> reject
        return False
    return e is None or axis_ratio(e) <= d["max_axis_ratio"]             # too elongated (> 1.8) -> reject


def refine_canny_ellipse(img, otsu_mask, roi_fov, center, radius, d, debug):
    """Our final refinement: fit an ellipse to Canny edges found near the Otsu boundary."""
    edges, gx, gy, _ = _canny(img, roi_fov, d["canny_high_percentile"], d["canny_low_ratio"])
    # band around the Otsu boundary
    boundary = otsu_mask & ~cv2.erode(otsu_mask.astype(np.uint8), disk_se(3)).astype(bool)  # 1-px outline of the Otsu mask
    dist = cv2.distanceTransform((~boundary).astype(np.uint8), cv2.DIST_L2, 3)   # distance of every pixel to that outline
    band = dist <= d["band_frac"] * radius                # pixels within band_frac x radius of the outline
    keep = edges & band & roi_fov                         # edges in the band, inside the FOV
    if d["outward_gradient_only"]:
        # intensity must decrease when moving away from the disc centre: grad . (p - c) < 0
        cy_, cx_ = np.nonzero(otsu_mask)
        c = (cx_.mean(), cy_.mean()) if len(cx_) else center   # centre = centroid of the Otsu mask
        yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]      # pixel coordinates
        keep &= (gx * (xx - c[0]) + gy * (yy - c[1])) < 0      # dot product < 0 -> bright inside, dark outside (rejects vessel edges)
    ys, xs = np.nonzero(keep)                             # coordinates of the kept edge pixels
    debug["canny_edges"] = edges                          # for figures
    debug["edge_points"] = keep
    if len(xs) < d["min_edge_points"]:                    # fewer than 30 edge points -> not reliable
        return None, None, "too_few_edge_points"
    pts = np.stack([xs, ys], 1).astype(np.float32)        # (N, 2) points for the fit
    init = fit_ellipse(contour_points(otsu_mask))          # start from the Otsu boundary ...
    e, inl = fit_ellipse_robust(pts, init=init, init_tol=0.5 * d["band_frac"] * radius)  # ... pulled onto edges
    debug["edge_inliers"] = (pts[inl] if e is not None else pts)   # points used by the final fit (for figures)
    if e is None:                                         # fit failed
        return None, None, "ellipse_fit_failed"
    return e, ellipse_mask(e, img.shape), None            # ellipse, its filled mask, no error


def refine_hough(img, otsu_mask, center, radius, d, debug):
    """Alternative (ablation only): circular Hough transform, circle closest to the Otsu centroid."""
    _, _, _, high = _canny(img, np.ones(img.shape, bool), d["canny_high_percentile"], d["canny_low_ratio"])  # same edge threshold as Canny
    lo, hi = d["hough_radius_range"]                      # allowed radii: 0.6 .. 1.4 x estimated radius
    circles = cv2.HoughCircles(img, cv2.HOUGH_GRADIENT, dp=1.5, minDist=max(1.0, 0.5 * radius),
                               param1=high, param2=d["hough_param2"],
                               minRadius=int(lo * radius), maxRadius=int(np.ceil(hi * radius)))  # candidate circles (x, y, r)
    if circles is None:                                   # nothing found
        return None, None, "hough_no_circle"
    cands = circles[0][:5]                                # 5 strongest candidates
    ys, xs = np.nonzero(otsu_mask)
    ref = (xs.mean(), ys.mean()) if len(xs) else center   # reference point = Otsu centroid
    cx, cy, r = min(cands, key=lambda c: np.hypot(c[0] - ref[0], c[1] - ref[1]))   # candidate closest to it
    debug["hough_candidates"] = cands
    e = ((float(cx), float(cy)), (float(2 * r), float(2 * r)), 0.0)   # circle written as an ellipse (w = h = 2r)
    return e, ellipse_mask(e, img.shape), None


# ----------------------------------------------------------------------------- main entry points
def segment_disc_in_roi(roi: dict, radius: float, cfg: dict):
    """Stage 4 inside the ROI: Otsu -> opening -> fill -> component -> refinement (+ fallbacks)."""
    d = cfg["disc"]                                       # stage-4 parameters
    img = roi["channels"][d["channel"]]                   # red channel (vessel-free, stretched, smoothed)
    fov = roi["fov"]
    center = roi["center"]                                # localised centre in ROI coordinates
    debug, flags = {}, []                                 # flags = warnings for failure analysis

    if d.get("background_correction", "none") == "subtract":   # off in the final setting (ablation only)
        # flat-field correction: subtract a heavily blurred copy (slow illumination change), re-stretch
        f = img.astype(np.float32)
        bg = cv2.GaussianBlur(f, (0, 0), d["background_sigma_frac"] * radius)   # background estimate
        img = enhance(np.clip(f - bg + 128, 0, 255).astype(np.uint8), fov, "stretch", (1, 99))  # subtract, re-centre at 128, stretch
        debug["background_corrected"] = img

    region = fov                                          # where Otsu is computed (default: whole ROI FOV)
    if d.get("otsu_region_frac"):
        # spatial prior: disc lies near the localised centre, at most ~frac * estimated radius away
        yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
        region = fov & (np.hypot(xx - center[0], yy - center[1]) <= d["otsu_region_frac"] * radius)  # circle of 2 x radius
        debug["otsu_region"] = region
    thr, _ = cv2.threshold(img[region].reshape(1, -1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)  # Otsu threshold from region pixels only
    binary = (img > thr) & region                         # bright pixels = disc candidates
    opened = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_OPEN,
                              disk_se(d["open_diameter_frac"] * 2 * radius)).astype(bool)   # opening removes thin bright bits / bridges
    filled = fill_holes(opened)                           # close holes left by vessels
    otsu_mask = fill_holes(select_component(filled, center, radius, d["component"]))   # keep the blob near the centre
    debug.update(otsu_threshold=float(thr), otsu_binary=binary, otsu_opened=opened, otsu_mask=otsu_mask)

    if not otsu_mask.any():                               # Otsu found nothing -> last-resort circle
        flags.append("otsu_empty_fallback_circle")
        e = (center, (2 * radius, 2 * radius), 0.0)       # circle with the template radius
        return ellipse_mask(e, img.shape), e, "fallback_circle", flags, debug

    method = d["refine"]                                  # canny_ellipse in the final setting
    e, mask, err = None, None, None
    if method == "none":                                  # Otsu mask as the result
        return otsu_mask, fit_ellipse(contour_points(otsu_mask)), "otsu", flags, debug
    if method == "canny_ellipse":
        e, mask, err = refine_canny_ellipse(img, otsu_mask, fov, center, radius, d, debug)
    elif method == "hough":
        e, mask, err = refine_hough(img, otsu_mask, center, radius, d, debug)
    elif method != "contour_ellipse":
        raise ValueError(f"unknown disc refinement {method!r}")

    if method != "contour_ellipse":
        if err is None and not _plausible(mask, otsu_mask, e, d):   # refinement ran but looks wrong
            err = "implausible_refined_shape"
        if err is None:                                   # refinement OK -> use it
            return mask, e, method, flags, debug
        flags.append(f"{method}:{err}->contour_ellipse")  # record why we fell back

    e = fit_ellipse(contour_points(otsu_mask))            # fallback: ellipse fitted to the Otsu outline
    if e is None:                                         # even that failed -> raw Otsu mask
        flags.append("contour_ellipse_failed->otsu")
        return otsu_mask, None, "otsu", flags, debug
    return ellipse_mask(e, img.shape), e, "contour_ellipse", flags, debug


def _result(pre: Preprocessed, roi: dict, center, radius, mask, e, method, flags, debug) -> DiscResult:
    """Pack everything into the DiscResult handed to member B."""
    return DiscResult(box=roi["box"], scale=pre.scale, orig_shape=pre.orig_shape, work_shape=pre.work_shape,
                      center=center, radius=radius, roi_rgb=roi["rgb"], roi_fov=roi["fov"],
                      roi_channels=roi["channels"], mask=mask, ellipse=e, method=method, flags=flags,
                      debug={**roi["debug"], **debug})   # merge ROI and segmentation debug images


def segment_disc(pre: Preprocessed, loc: Localization, cfg: dict) -> DiscResult:
    """Stages 3-4 for one image, given the stage-2 localisation."""
    roi = prepare_roi(pre, loc.center, loc.radius, cfg)                  # crop + vessel removal + ROI enhancement
    mask, e, method, flags, debug = segment_disc_in_roi(roi, loc.radius, cfg)   # segmentation
    if np.hypot(loc.brightest[0] - loc.template_best[0], loc.brightest[1] - loc.template_best[1]) > loc.radius:
        flags.append("brightest_and_template_disagree")                 # the two cues point to different places (warning)
    return _result(pre, roi, loc.center, loc.radius, mask, e, method, flags, debug)


def disc_from_mask(pre: Preprocessed, disc_full: np.ndarray, cfg: dict) -> DiscResult:
    """'Oracle' disc built from a ground-truth mask (original resolution).

    Lets the cup stage be developed and evaluated independently of stages 1-4, and separates
    cup errors from disc errors in the analysis.
    """
    work = resize_mask(disc_full, pre.work_shape)        # GT disc at work resolution
    ys, xs = np.nonzero(work)
    if len(xs) == 0:
        raise ValueError("empty ground-truth disc")
    center = (float(xs.mean()), float(ys.mean()))        # centre = centroid of the GT disc
    radius = float(np.sqrt(work.sum() / np.pi))          # radius of a circle with the same area
    roi = prepare_roi(pre, center, radius, cfg)          # same ROI preparation as the real pipeline
    x0, y0, x1, y1 = roi["box"]
    mask = work[y0:y1, x0:x1]                            # GT disc cropped to the ROI
    return _result(pre, roi, center, radius, mask, fit_ellipse(contour_points(mask)), "ground_truth", [], {})
