"""Evaluation metrics (shared). All masks bool, same shape, original resolution."""
from __future__ import annotations  # allows modern type-hint syntax

import cv2            # OpenCV: erosion, distance transform
import numpy as np    # arrays / maths


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Dice = 2|A∩B| / (|A|+|B|); 1 = perfect overlap. Same as the F-score in the Drishti paper."""
    s = a.sum() + b.sum()                                # total pixels of both masks
    return float("nan") if s == 0 else 2.0 * np.logical_and(a, b).sum() / s   # both empty -> undefined


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU (Jaccard) = |A∩B| / |A∪B|."""
    u = np.logical_or(a, b).sum()                        # union
    return float("nan") if u == 0 else np.logical_and(a, b).sum() / u


def _boundary(m: np.ndarray) -> np.ndarray:
    """1-pixel outline of a mask = mask minus its erosion."""
    er = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return m & ~er


def mean_boundary_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric mean distance (px) between the boundaries of a and b; nan if either is empty."""
    if not a.any() or not b.any():
        return float("nan")
    ba, bb = _boundary(a), _boundary(b)                  # the two outlines
    da = cv2.distanceTransform((~ba).astype(np.uint8), cv2.DIST_L2, 5)   # distance to a's boundary
    db = cv2.distanceTransform((~bb).astype(np.uint8), cv2.DIST_L2, 5)   # distance to b's boundary
    return float((db[ba].sum() + da[bb].sum()) / (ba.sum() + bb.sum()))  # average over both outlines (symmetric)


def _ray_extent(mask: np.ndarray, cx: float, cy: float, angle: float, step: float = 0.5) -> float:
    """Distance from (cx, cy) to the OUTERMOST mask pixel along one ray; 0 if the ray never meets the mask."""
    h, w = mask.shape
    t_max = float(np.hypot(h, w))                        # longest possible ray = image diagonal
    t = np.arange(0.0, t_max, step)                      # sample points every 0.5 px along the ray
    x = np.rint(cx + t * np.cos(angle)).astype(int)      # pixel column of each sample
    y = np.rint(cy - t * np.sin(angle)).astype(int)          # image y axis points down; 90 deg = up
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)         # samples inside the image
    hit = np.zeros_like(ok)
    hit[ok] = mask[y[ok], x[ok]]                         # which samples fall on the mask
    return float(t[hit][-1]) if hit.any() else 0.0       # distance of the last (outermost) hit


def radial_boundary_distance(pred: np.ndarray, gt: np.ndarray, n_directions: int = 8,
                             center: tuple[float, float] | None = None) -> float:
    """Radial boundary error: from a centre, measure the distance to the GT boundary and to the predicted boundary
    in n equally spaced directions and average |d_gt - d_pred| (pixels; nan if GT empty).
    - Drishti-GS official (Sivaswamy et al., ISBI 2014, Sec. 4.2): centre = experts' disk centre, n = 24.
      The paper prints sqrt((d_g)^2 - (d_o)^2); we use sqrt((d_g - d_o)^2) = |d_g - d_o|, the reading under which
      D is a distance in pixels and 0 for a perfect result (the printed form is undefined when d_o > d_g).
    - Gao et al. 2019 (n = 4) and Zhou et al. 2019 (n = 8) use the centroid of the GT curve (center=None)."""
    if not gt.any():
        return float("nan")
    if center is None:                                   # no centre given -> centroid of the GT mask
        gy, gx = np.nonzero(gt)
        cx, cy = float(gx.mean()), float(gy.mean())
    else:
        cx, cy = center                                  # e.g. the experts' disk centre (official)
    angles = np.arange(n_directions) * 2 * np.pi / n_directions   # equally spaced directions (24 -> every 15 deg)
    return float(np.mean([abs(_ray_extent(gt, cx, cy, a) - _ray_extent(pred, cx, cy, a)) for a in angles]))  # mean |d_gt - d_pred|


def bland_altman(pred: np.ndarray, ref: np.ndarray) -> dict:
    """Bland-Altman agreement: mean difference (bias) and 95% limits of agreement."""
    diff = np.asarray(pred, float) - np.asarray(ref, float)   # ours - experts, per image
    bias = float(np.mean(diff))                               # systematic over/under-estimation
    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else float("nan")   # sample standard deviation
    return {"bias": bias, "sd": sd, "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd}  # 95% limits


def agreement(pred, ref) -> dict:
    """MAE, Pearson r and Bland-Altman for paired values (NaNs dropped)."""
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    ok = np.isfinite(pred) & np.isfinite(ref)            # drop images where either value is missing
    pred, ref = pred[ok], ref[ok]
    out = {"n": int(ok.sum())}                           # number of image pairs used
    if len(pred) == 0:
        return out
    out["mae"] = float(np.mean(np.abs(pred - ref)))      # mean absolute error
    if len(pred) >= 3 and np.std(pred) > 0 and np.std(ref) > 0:   # correlation needs >= 3 non-constant values
        from scipy.stats import pearsonr
        r, p = pearsonr(pred, ref)                       # linear correlation and its p-value
        out.update(pearson_r=float(r), pearson_p=float(p))
    out.update(bland_altman(pred, ref))
    return out


def bootstrap_ci(values, stat=np.mean, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of a statistic (resampling images with replacement)."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]                                # ignore NaNs
    if len(v) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)                    # fixed seed -> same CI every run (reproducible)
    boots = np.array([stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n_boot)])   # 2000 resampled means
    return float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))  # 2.5% and 97.5% -> 95% CI


def inter_expert_abs_errors(expert_values) -> np.ndarray:
    """For one image: |expert_k - mean(other experts)| for each expert k (human disagreement reference)."""
    e = np.asarray(expert_values, float)
    if len(e) < 2:
        return np.array([])
    others = (e.sum() - e) / (len(e) - 1)                # mean of the OTHER experts, for each expert
    return np.abs(e - others)


def youden_threshold(scores, labels) -> float:
    """Threshold maximising sensitivity + specificity - 1 (chosen on the TRAINING split only)."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(labels, scores)            # every possible threshold
    j = tpr - fpr                                        # Youden's J = sens + spec - 1
    return float(thr[int(np.argmax(j))])                 # threshold with the best J


def screening(scores, labels, threshold: float) -> dict:
    """Glaucoma flag: vCDR >= threshold -> 'glaucoma'; confusion matrix, sensitivity, specificity, AUC."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    pred = scores >= threshold                           # predicted glaucoma
    tp = int(np.sum(pred & (labels == 1))); tn = int(np.sum(~pred & (labels == 0)))   # true positives / negatives
    fp = int(np.sum(pred & (labels == 0))); fn = int(np.sum(~pred & (labels == 1)))   # false positives / negatives
    out = {"threshold": float(threshold), "TP": tp, "TN": tn, "FP": fp, "FN": fn,
           "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),   # glaucoma found / all glaucoma
           "specificity": tn / (tn + fp) if tn + fp else float("nan"),   # normal found / all normal
           "accuracy": (tp + tn) / len(labels) if len(labels) else float("nan")}
    if len(set(labels.tolist())) == 2:                   # AUC needs both classes present
        from sklearn.metrics import roc_auc_score
        out["auc"] = float(roc_auc_score(labels, scores))   # threshold-free ranking quality
    return out
