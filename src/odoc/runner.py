"""Run the pipeline over a dataset and evaluate a run folder.

A run folder contains:
  config.yaml        exact parameters used
  meta.json          date, git commit, library versions, options
  predictions.csv    one row per image (vCDR, centre, timings, flags, errors)
  masks/<id>_disc.png, masks/<id>_cup.png   predicted masks, original resolution
  overlays/, panels/ optional figures
After evaluation:
  per_image.csv, summary.json, summary.md, plots/
Evaluation only reads masks + predictions.csv, so ANY method (e.g. member B's cup variants, or
masks from another method) can be evaluated the same way.
"""
from __future__ import annotations  # allows modern type-hint syntax

import datetime       # time stamps in meta.json / summary.json
import json           # write meta.json / summary.json
import os             # cpu_count for the "computational resources" record
import platform       # Python version, OS, processor
import subprocess     # call git to record the code version
import time           # wall-clock timing
import traceback      # full error text for errors.log
from pathlib import Path

import cv2            # OpenCV (version recorded)
import numpy as np    # arrays
import pandas as pd   # tables (CSV files)
import yaml           # save the exact config used

from . import metrics as M                       # Dice, IoU, boundary distances, statistics
from .io_utils import imwrite, read_mask         # save / load mask images
from .measure import vcdr as vcdr_fn             # vCDR from two masks
from .pipeline import run_image                  # stages 1-6 on one image
from .types import Sample
from .viz import overlay, stage_panel            # figures


def _git_commit() -> str:
    """Short git commit id of the code that produced the run ('unknown' if git is not available)."""
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent, timeout=10).stdout.strip() or "unknown"
    except Exception:                                    # git missing / not a repository
        return "unknown"


def run_dataset(samples: list[Sample], cfg: dict, out_dir: str | Path, overlays: bool = False,
                panels: int = 0, verbose: bool = True) -> pd.DataFrame:
    """Run the pipeline on every image, save masks + predictions.csv + meta.json in `out_dir`."""
    out = Path(out_dir)
    (out / "masks").mkdir(parents=True, exist_ok=True)   # create the run folder
    with open(out / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)          # exact parameters -> the run can be reproduced
    meta = {"started": datetime.datetime.now().isoformat(timespec="seconds"), "git_commit": _git_commit(),
            "python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__,
            "platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
            "gpu_used": False, "n_images": len(samples)}  # computational resources (teacher requirement)
    rows = []                                            # one dict per image
    t_start = time.perf_counter()
    for i, s in enumerate(samples, 1):                   # i counts from 1 (for the progress print)
        rec = {"id": s.id, "dataset": s.dataset, "split": s.split, "label": s.label, "vcdr_expert": s.vcdr_expert}
        try:
            rgb = s.load_image()                         # read the fundus image
            gt_disc = gt_cup = None
            if cfg["pipeline"]["disc_source"] == "gt" or overlays:   # GT only needed for oracle mode or figures
                gt_disc, gt_cup = s.load_gt()
            res = run_image(rgb, cfg, gt_disc=gt_disc)   # stages 1-6 (the method NEVER sees the GT in normal mode)
            imwrite(out / "masks" / f"{s.id}_disc.png", res.disc_full)   # save predicted masks
            imwrite(out / "masks" / f"{s.id}_cup.png", res.cup_full)
            cx, cy = res.disc.center_original()          # localised centre in original pixels
            rec.update(ok=True, vcdr_pred=res.vcdr, center_x=cx, center_y=cy,
                       radius_est_orig=res.disc.radius / res.disc.scale, disc_method=res.disc.method,
                       cup_method=res.cup.method, flags=";".join(res.disc.flags + res.cup.flags), **res.timings)
            if overlays:                                 # optional: picture with GT vs prediction outlines
                txt = f"{s.id}  vCDR pred {res.vcdr:.2f}" + (f" / expert {s.vcdr_expert:.2f}" if s.vcdr_expert else "")
                imwrite(out / "overlays" / f"{s.id}.png",
                        overlay(rgb, res.disc_full, res.cup_full, gt_disc, gt_cup, text=txt))
            if i <= panels:                              # optional: step-by-step panel for the first N images
                stage_panel(res.disc, out / "panels" / f"{s.id}.png", res.cup.mask, title=s.id)
        except Exception as e:  # a failure is recorded and later scored as an empty prediction
            rec.update(ok=False, error=f"{type(e).__name__}: {e}")
            with open(out / "errors.log", "a", encoding="utf-8") as f:
                f.write(f"--- {s.id}\n{traceback.format_exc()}\n")   # full error for debugging
        rows.append(rec)
        if verbose:                                      # progress line
            status = f"vCDR={rec['vcdr_pred']:.3f} t={rec['t_total']:.2f}s" if rec.get("ok") else rec["error"]
            print(f"[{i:4d}/{len(samples)}] {s.id}: {status}", flush=True)
    df = pd.DataFrame(rows)                              # list of dicts -> table
    df.to_csv(out / "predictions.csv", index=False)
    meta["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    meta["wall_time_s"] = time.perf_counter() - t_start  # total run time
    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return df


# ----------------------------------------------------------------------------- evaluation
SEG_METRICS = ["disc_dice", "disc_iou", "disc_mbd", "cup_dice", "cup_iou", "cup_mbd", "loc_hit", "loc_err_px"]  # main metrics
# Extra columns for comparing with papers (same masks, other definitions):
#   *_rbd4 / *_rbd8 : radial boundary distance in 4 / 8 directions (metrics.radial_boundary_distance)
#   *_bloc24        : Drishti-GS official boundary localisation (experts' disk centre, 24 directions)
#   *_gt50 etc.     : scores against the ground truth at another expert-agreement threshold (data.drishti.gt_threshold_extra)
EXTRA_PREFIXES = ("disc_", "cup_")


def _seg_scores(pd_: np.ndarray, pc_: np.ndarray, gd: np.ndarray, gc: np.ndarray, suffix: str = "",
                disk_center: tuple[float, float] | None = None) -> dict:
    """All overlap / boundary scores for one image (pd_/pc_ = predicted disc/cup, gd/gc = GT disc/cup)."""
    out = {}
    for name, p, g in (("disc", pd_, gd), ("cup", pc_, gc)):     # same scores for disc and cup
        out[f"{name}_dice{suffix}"] = M.dice(p, g)
        out[f"{name}_iou{suffix}"] = M.iou(p, g)
        out[f"{name}_mbd{suffix}"] = M.mean_boundary_distance(p, g)        # symmetric mean boundary distance
        out[f"{name}_rbd4{suffix}"] = M.radial_boundary_distance(p, g, 4)  # 4 directions (Gao et al.)
        out[f"{name}_rbd8{suffix}"] = M.radial_boundary_distance(p, g, 8)  # 8 directions (Zhou et al.)
        if disk_center is not None:     # Drishti-GS official boundary localisation: experts' disk centre, 24 directions
            out[f"{name}_bloc24{suffix}"] = M.radial_boundary_distance(p, g, 24, center=disk_center)
    return out


def _metric_columns(df: pd.DataFrame) -> list[str]:
    """SEG_METRICS first, then the extra comparison columns that this run has."""
    extra = [c for c in df.columns if c.startswith(EXTRA_PREFIXES) and c not in SEG_METRICS]
    return SEG_METRICS + extra


def evaluate_run(run_dir: str | Path, samples: list[Sample], fixed_threshold: float | None = None,
                 verbose: bool = True) -> dict:
    """Score a run folder against the ground truth -> per_image.csv, summary.json/.md, plots/."""
    run = Path(run_dir)
    pred = pd.read_csv(run / "predictions.csv")          # what the pipeline produced
    by_id = {s.id: s for s in samples}                   # image id -> Sample (to find its GT)
    rows = []
    for _, p in pred.iterrows():                         # one predicted image at a time
        s = by_id.get(str(p["id"]))
        if s is None:                                    # image not in the requested split
            continue
        gd, gc = s.load_gt()                             # GT disc and cup (official >= 3 of 4 experts)
        dpath, cpath = run / "masks" / f"{s.id}_disc.png", run / "masks" / f"{s.id}_cup.png"
        if bool(p.get("ok", False)) and dpath.exists():
            pd_, pc_ = read_mask(dpath), read_mask(cpath)   # predicted masks
        else:                                   # failed image -> empty prediction (Dice 0), never dropped
            pd_, pc_ = np.zeros_like(gd), np.zeros_like(gc)
        center_fn = getattr(s.gt_loader, "disk_center", None)          # Drishti: experts' disk centre
        center = center_fn() if center_fn is not None else None
        r = {"id": s.id, "split": s.split, "label": s.label, "ok": bool(p.get("ok", False)),
             **_seg_scores(pd_, pc_, gd, gc, disk_center=center),      # Dice, IoU, boundary distances
             "vcdr_pred": vcdr_fn(pc_, pd_), "vcdr_gt_mask": vcdr_fn(gc, gd), "vcdr_expert": s.vcdr_expert,  # our vCDR, GT-mask vCDR, experts' vCDR
             "t_total": p.get("t_total", np.nan), "flags": p.get("flags", "") if isinstance(p.get("flags"), str) else ""}
        alternatives = getattr(s.gt_loader, "alternatives", None)       # Drishti: GT at other thresholds
        if alternatives is not None:
            for tag, (gd2, gc2) in alternatives().items():             # e.g. 'gt50' = >= 2 of 4 experts
                r.update(_seg_scores(pd_, pc_, gd2, gc2, suffix=f"_{tag}", disk_center=center))
        if s.vcdr_experts:                                             # the 4 experts' own vCDR values
            r["inter_expert_mae"] = float(np.mean(M.inter_expert_abs_errors(s.vcdr_experts)))   # how much experts disagree
            for k, e in enumerate(s.vcdr_experts, 1):                   # Drishti-GS Table 2: error vs. EACH expert
                r[f"vcdr_err_expert{k}"] = abs(r["vcdr_pred"] - e) if np.isfinite(r["vcdr_pred"]) else np.nan
        for m in [k for k in r if k.startswith(EXTRA_PREFIXES) and ("_dice" in k or "_iou" in k)]:
            if np.isnan(r[m]):                           # undefined overlap (both empty) counts as 0, not dropped
                r[m] = 0.0
        if p.get("disc_method") == "ground_truth":       # oracle-disc run: localisation was not performed
            r["loc_hit"], r["loc_err_px"] = np.nan, np.nan
        elif "center_x" in p and np.isfinite(p.get("center_x", np.nan)):
            x, y = int(round(p["center_x"])), int(round(p["center_y"]))   # our localised centre
            inside = 0 <= y < gd.shape[0] and 0 <= x < gd.shape[1] and bool(gd[y, x])   # "hit" = centre inside the GT disc
            gy, gx = np.nonzero(gd)
            r["loc_hit"] = float(inside)
            r["loc_err_px"] = float(np.hypot(x - gx.mean(), y - gy.mean())) if len(gx) else np.nan   # distance to GT centroid
        else:                                            # no centre (failed image) -> a miss
            r["loc_hit"], r["loc_err_px"] = 0.0, np.nan
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(run / "per_image.csv", index=False)       # per-image scores (used for failure analysis)

    summary = {"run": str(run), "evaluated": datetime.datetime.now().isoformat(timespec="seconds"), "splits": {}}
    for sp, g in df.groupby("split"):                    # separate summary for train / test
        d = {"n": int(len(g)), "n_failed": int((~g.ok).sum())}
        for m in _metric_columns(df):                    # mean, std, median, 95% bootstrap CI of every metric
            v = g[m].astype(float)
            lo, hi = M.bootstrap_ci(v)
            d[m] = {"mean": float(v.mean()), "std": float(v.std()), "median": float(v.median()),
                    "ci95_low": lo, "ci95_high": hi}
        d["vcdr_vs_gt_mask"] = M.agreement(g.vcdr_pred, g.vcdr_gt_mask)   # vCDR agreement with the GT masks
        if g.vcdr_expert.notna().any():
            d["vcdr_vs_expert"] = M.agreement(g.vcdr_pred, g.vcdr_expert) # vCDR agreement with the experts' values
            err = (g.vcdr_pred.astype(float) - g.vcdr_expert.astype(float)).abs()
            lo, hi = M.bootstrap_ci(err)
            d["vcdr_vs_expert"].update(mae_ci95_low=lo, mae_ci95_high=hi) # CI of the MAE
        if "inter_expert_mae" in g:
            # how far one expert is from the average of the other experts (same images): human reference
            d["inter_expert_vcdr_mae"] = float(g.inter_expert_mae.astype(float).mean())
        cols = sorted(c for c in g.columns if c.startswith("vcdr_err_expert"))
        if cols:
            # Drishti-GS ISBI 2014, Table 2: mean/std of |CDR error| against each expert; "Avg" = mean/std of those means
            per = {c.replace("vcdr_err_", ""): {"mean": float(g[c].astype(float).mean()),
                                                "std": float(g[c].astype(float).std())} for c in cols}
            means = np.array([v["mean"] for v in per.values()])
            d["vcdr_error_per_expert"] = {**per, "avg": {"mean": float(means.mean()), "std": float(means.std(ddof=1))}}
        d["time_s_mean"] = float(g.t_total.astype(float).mean())   # seconds per image
        summary["splits"][sp] = d

    summary["screening"] = _screening(df, fixed_threshold)        # glaucoma flag results
    with open(run / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)          # machine-readable (the slides read this)
    (run / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")   # human-readable
    _plots(df, run / "plots")
    if verbose:
        print(summary_markdown(summary))
    return summary


def _screening(df: pd.DataFrame, fixed_threshold: float | None) -> dict:
    """vCDR >= T -> glaucoma suspect. T from the training split (Youden), applied once to the test split."""
    out = {}
    lab = df[df.label.notna()].copy()                    # only images with a known diagnosis
    if lab.empty:
        return {"note": "no labels"}
    lab["label"] = lab.label.astype(int)
    tr, te = lab[lab.split == "train"], lab[lab.split == "test"]
    scores = {"pipeline_vcdr": "vcdr_pred", "expert_vcdr (reference)": "vcdr_expert", "gt_mask_vcdr (reference)": "vcdr_gt_mask"}  # ours + two references
    for name, col in scores.items():
        trc, tec = tr[tr[col].notna()], te[te[col].notna()]
        if tec.empty:                                    # no test images in this run -> nothing to report
            continue
        if fixed_threshold is not None:
            T, src = fixed_threshold, "fixed (given on command line)"
        elif trc.label.nunique() == 2:                   # need both classes in train to pick T
            T, src = M.youden_threshold(trc[col], trc.label), "Youden on train split"
        else:
            continue
        out[name] = {"threshold_source": src, **M.screening(tec[col], tec.label, T)}   # T applied to the TEST split
    return out


def _plots(df: pd.DataFrame, folder: Path) -> None:
    """vCDR agreement + Bland-Altman plot and ROC curve, per split."""
    import matplotlib
    matplotlib.use("Agg")                                # save to files, no window
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    for sp, g in df.groupby("split"):
        ref_col = "vcdr_expert" if g.vcdr_expert.notna().any() else "vcdr_gt_mask"   # experts' vCDR if available
        ok = g.vcdr_pred.notna() & g[ref_col].notna()
        p, r = g.vcdr_pred[ok].astype(float).values, g[ref_col][ok].astype(float).values
        if len(p) < 2:
            continue
        ba = M.bland_altman(p, r)
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
        ax[0].scatter(r, p, s=18)                        # left: predicted vs reference
        ax[0].plot([0, 1], [0, 1], "k--", lw=1)          # perfect-agreement line
        ax[0].set(xlabel=f"reference vCDR ({ref_col})", ylabel="predicted vCDR", xlim=(0, 1), ylim=(0, 1),
                  title=f"{sp}: agreement")
        mean, diff = (p + r) / 2, p - r
        ax[1].scatter(mean, diff, s=18)                  # right: Bland-Altman (difference vs mean)
        for v, ls in ((ba["bias"], "-"), (ba["loa_low"], "--"), (ba["loa_high"], "--")):
            ax[1].axhline(v, color="k", ls=ls, lw=1)     # bias line and 95% limits of agreement
        ax[1].set(xlabel="mean of predicted and reference", ylabel="predicted - reference",
                  title=f"Bland-Altman: bias {ba['bias']:.3f}, LoA [{ba['loa_low']:.3f}, {ba['loa_high']:.3f}]")
        fig.tight_layout()
        fig.savefig(folder / f"vcdr_agreement_{sp}.png", dpi=120)
        plt.close(fig)

        lab = g[g.label.notna() & g.vcdr_pred.notna()]
        if lab.label.nunique() == 2:                     # ROC needs both glaucoma and normal images
            from sklearn.metrics import roc_curve, roc_auc_score
            fig, ax = plt.subplots(figsize=(4.8, 4.5))
            for col, name in (("vcdr_pred", "pipeline"), (ref_col, "reference")):
                l2 = lab[lab[col].notna()]
                fpr, tpr, _ = roc_curve(l2.label.astype(int), l2[col].astype(float))
                auc = roc_auc_score(l2.label.astype(int), l2[col].astype(float))
                ax.plot(fpr, tpr, label=f"{name} vCDR (AUC {auc:.3f})")
            ax.plot([0, 1], [0, 1], "k:", lw=1)          # chance line
            ax.set(xlabel="1 - specificity", ylabel="sensitivity", title=f"ROC ({sp})")
            ax.legend(loc="lower right")
            fig.tight_layout()
            fig.savefig(folder / f"roc_{sp}.png", dpi=120)
            plt.close(fig)


def summary_markdown(summary: dict) -> str:
    """Turn summary.json into a readable markdown report (summary.md)."""
    lines = [f"# Evaluation of `{summary['run']}`", ""]
    for sp, d in summary["splits"].items():
        lines += [f"## Split: {sp}  (n = {d['n']}, failed = {d['n_failed']}, mean time {d['time_s_mean']:.2f} s/image)", "",
                  "| metric | mean | 95% CI | std | median |", "|---|---|---|---|---|"]
        for m in [k for k, v in d.items() if isinstance(v, dict) and "ci95_low" in v]:   # every metric with a CI
            v = d[m]
            lines.append(f"| {m} | {v['mean']:.4f} | [{v['ci95_low']:.4f}, {v['ci95_high']:.4f}] | "
                         f"{v['std']:.4f} | {v['median']:.4f} |")
        for key in ("vcdr_vs_expert", "vcdr_vs_gt_mask"):
            if key in d and "mae" in d[key]:
                a = d[key]
                ci = f" (95% CI [{a['mae_ci95_low']:.4f}, {a['mae_ci95_high']:.4f}])" if "mae_ci95_low" in a else ""
                lines.append(f"\n**{key}** n={a['n']}: MAE {a['mae']:.4f}{ci}, Pearson r {a.get('pearson_r', float('nan')):.3f}, "
                             f"bias {a['bias']:.4f}, LoA [{a['loa_low']:.4f}, {a['loa_high']:.4f}]")
        if "inter_expert_vcdr_mae" in d:
            lines.append(f"\n**Human reference:** one expert vs. mean of the other experts, vCDR MAE "
                         f"{d['inter_expert_vcdr_mae']:.4f}")
        if "vcdr_error_per_expert" in d:
            per = d["vcdr_error_per_expert"]
            lines.append("\n**vCDR error vs. each expert** (mean/std, as Drishti-GS ISBI 2014 Table 2): " +
                         ", ".join(f"{k} {v['mean']:.3f}/{v['std']:.3f}" for k, v in per.items()))
        lines.append("")
    if summary.get("screening"):
        lines += ["## Screening (vCDR >= T)", "", "| score | T | source | sens | spec | acc | AUC |", "|---|---|---|---|---|---|---|"]
        for name, s in summary["screening"].items():
            if isinstance(s, dict) and "threshold" in s:
                lines.append(f"| {name} | {s['threshold']:.3f} | {s['threshold_source']} | {s['sensitivity']:.3f} | "
                             f"{s['specificity']:.3f} | {s['accuracy']:.3f} | {s.get('auc', float('nan')):.3f} |")
    return "\n".join(lines) + "\n"
