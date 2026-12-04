"""Design-choice comparison (stage 7). Runs each variant on one split and writes one comparison table.
Choose settings on --split train; report the chosen setting once on --split test.
  python scripts/ablate.py --dataset drishti --split train --group disc
"""
import argparse                 # read command-line options
import numpy as np
import sys                      # sys.path: where Python looks for modules
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  
from odoc.config import PROJECT_ROOT, data_root, load_config, with_overrides  
from odoc.datasets import load_samples  
from odoc.measure import vcdr_projection
from odoc import metrics as M
from odoc.runner import evaluate_run, run_dataset  

RED_BASE = {"cup.method": "otsu", "cup.channel": "red", "cup.closing_frac": 0.05}   # base setting of the red-channel groups


def _red(variants, tag):
    """Each variant on the expert disc (_gt) and on the predicted disc (_pred); base settings + the one change."""
    return {f"{tag}_{n}_{src}": {**RED_BASE, **ov, **({"pipeline.disc_source": "gt"} if src == "gt" else {})}
            for src in ("gt", "pred") for n, ov in variants.items()}


GROUPS = {   # group name -> {variant name: config values changed for that variant}
    # member A: stages 1-4
    "localize": {                                        # stage 2: which cue finds the disc
        "loc_combined": {"localize.method": "combined"},
        "loc_brightest": {"localize.method": "brightest"},
        "loc_template": {"localize.method": "template"},
    },
    "disc": {                                            # stage 4: boundary refinement, vessel removal, channel
        "disc_canny_ellipse": {"disc.refine": "canny_ellipse"},
        "disc_contour_ellipse": {"disc.refine": "contour_ellipse"},
        "disc_hough": {"disc.refine": "hough"},
        "disc_otsu_only": {"disc.refine": "none"},
        "disc_no_vessel_removal": {"vessels.enabled": False},
        "disc_channel_gray": {"disc.channel": "gray"},
    },
    "illumination": {                                    # stage 4: uneven lighting (background subtraction / Otsu prior)
        "baseline": {"disc.otsu_region_frac": None},
        "bg_subtract": {"disc.background_correction": "subtract", "disc.otsu_region_frac": None},
        "otsu_prior_1.5": {"disc.otsu_region_frac": 1.5},
        "otsu_prior_2.0": {"disc.otsu_region_frac": 2.0},
        "bg_subtract+prior_1.5": {"disc.background_correction": "subtract", "disc.otsu_region_frac": 1.5},
        "bg_subtract+prior_2.0": {"disc.background_correction": "subtract", "disc.otsu_region_frac": 2.0},
    },
    "vessels": {                                         # stage 3: size of the closing element
        "no_vessel_removal": {"vessels.enabled": False},
        # disc channel SE only (green/cup SE stays at its default)
        "se_disc_0.03": {"vessels.se_diameter_frac_disc": 0.03},
        "se_disc_0.05": {"vessels.se_diameter_frac_disc": 0.05},
        "se_disc_0.08": {"vessels.se_diameter_frac_disc": 0.08},
        "se_disc_0.10": {"vessels.se_diameter_frac_disc": 0.10},
        "se_disc_0.15": {"vessels.se_diameter_frac_disc": 0.15},
        "se_disc_0.20": {"vessels.se_diameter_frac_disc": 0.20},
    },
    "enhance": {                                         # stage 3-4: contrast / smoothing recomputed INSIDE THE ROI
        "enh_stretch": {"roi.enhance": "stretch"},       # (roi.*), not stage 1. Also changes member B's green ROI.
        "enh_equalize": {"roi.enhance": "equalize"},
        "enh_clahe": {"roi.enhance": "clahe"},
        "enh_none": {"roi.enhance": "none"},
        "smooth_median": {"roi.smooth": "median"},
    },
    "preprocess": {                                      # stage 1: global contrast / smoothing (preprocess.*).
        "pre_stretch": {"preprocess.enhance": "stretch"},  # Only the gray channel is used later (localisation),
        "pre_equalize": {"preprocess.enhance": "equalize"},  # so this mainly tests stage 2's input.
        "pre_clahe": {"preprocess.enhance": "clahe"},
        "pre_none": {"preprocess.enhance": "none"},
        "pre_smooth_median": {"preprocess.smooth": "median"},
    },
    "sensitivity": {                                     # hand-set values at about half and double, one at a time.
        "final": {},                                     # Not for retuning: shows the result does not hinge on them.
        "bright_w_0.25": {"localize.brightness_weight": 0.25},
        "bright_w_1.0": {"localize.brightness_weight": 1.0},
        "band_0.075": {"disc.band_frac": 0.075},       # final band 0.15 (chosen 2026-12-02, see edge_grid)
        "band_0.3": {"disc.band_frac": 0.3},
        "area_ratio_1.5": {"disc.max_area_ratio": 1.5},
        "area_ratio_3.0": {"disc.max_area_ratio": 3.0},
        "axis_ratio_1.5": {"disc.max_axis_ratio": 1.5},
        "axis_ratio_2.5": {"disc.max_axis_ratio": 2.5},
        "canny_p90": {"disc.canny_high_percentile": 90},   # final p95
        "canny_p97": {"disc.canny_high_percentile": 97},
        "open_0.05": {"disc.open_diameter_frac": 0.05},
        "open_0.20": {"disc.open_diameter_frac": 0.20},
    },
    "edge_grid": {                                       # follow-up of "sensitivity": band x Canny threshold together
        f"band_{b}_canny_p{c}": {"disc.band_frac": b, "disc.canny_high_percentile": c}
        for b in (0.10, 0.15, 0.20) for c in (90, 95, 97)
    },
    "cup": {                                             # stage 5 (member B). Baseline = otsu (default config).
        "otsu": {},
        "kmeans_k2": {"cup.method": "kmeans"},           # each variant below differs from kmeans_k2 (or otsu) by ONE setting
        "kmeans_k3": {"cup.method": "kmeans", "cup.kmeans_k": 3},
        "kmeans_k2_no_ellipse": {"cup.method": "kmeans", "cup.use_ellipse": False},
        "kmeans_k2_no_vessel_removal": {"cup.method": "kmeans", "vessels.enabled": False},
        "otsu_no_vessel_removal": {"vessels.enabled": False},
        **{f"kmeans_k2_open_{f:.2f}": {"cup.method": "kmeans", "cup.open_diameter_frac": f}
           for f in (0.05, 0.10, 0.15, 0.20)},
        **{f"kmeans_k2_no_ellipse_open_{f:.2f}": {"cup.method": "kmeans", "cup.use_ellipse": False,
                                                  "cup.open_diameter_frac": f}
           for f in (0.05, 0.10, 0.15, 0.20)},
    },
    "cup_vessels": {                                     # stage 3 on the green (cup) channel: closing size, kmeans k=2
        f"kmeans_k2_vclose_{f:.2f}": {"cup.method": "kmeans", "vessels.se_diameter_frac_cup": f}
        for f in (0.05, 0.10, 0.15, 0.20, 0.25)          # 0.15 is the current default
    },
    "cup_vessels_oracle": {                              # same, with the experts' disc (cup stage alone)
        f"oracle_kmeans_k2_vclose_{f:.2f}": {"cup.method": "kmeans", "vessels.se_diameter_frac_cup": f,
                                             "pipeline.disc_source": "gt"}
        for f in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)   # 0.30-0.40: where does Dice stop rising?
    },
    "cup_channel": {                                     # channel the cup is searched in; ready-made ROI channels
        f"{m}_{ch}_gt": {"cup.method": m, "cup.channel": ch, "pipeline.disc_source": "gt"}   # (red/gray closed at 0.05, green at 0.15)
        for m in ("otsu", "kmeans") for ch in ("green", "red", "gray")   # expert disc
    },
    "cup_channel_pred": {                                # same with our own predicted disc
        f"{m}_{ch}_pred": {"cup.method": m, "cup.channel": ch}
        for m in ("otsu", "kmeans") for ch in ("green", "red", "gray")
    },
    # ---- red-channel refinements: base = otsu, red, own closing 0.05, ellipse on, opening 0.08; each variant changes ONE setting.
    # Every group runs on the expert disc (_gt) and on our predicted disc (_pred); the reference of a variant is the base with
    # the same disc source (the first variant of that source).
    "cup_red_closing": _red({"base": {}, "close_none": {"cup.closing_frac": 0.0}, "close_0.02": {"cup.closing_frac": 0.02},
                             "close_0.03": {"cup.closing_frac": 0.03}}, "f1"),
    "cup_red_ellipse": _red({"base": {}, "no_ellipse": {"cup.use_ellipse": False}}, "f2"),
    "cup_red_opening": _red({"base": {}, "open_0.04": {"cup.open_diameter_frac": 0.04},
                             "open_0.12": {"cup.open_diameter_frac": 0.12}}, "f3"),
    "cup_red_green_kmeans": _red({"base": {}, "kmeans_rg": {"cup.method": "kmeans_rg"}}, "f4"),
    "cup_closing": {                                     # same closing size for every channel, applied by the cup stage; expert disc
        f"kmeans_{ch}_close_{f:.2f}": {"cup.method": "kmeans", "cup.channel": ch, "cup.closing_frac": f,
                                       "pipeline.disc_source": "gt"}
        for ch in ("green", "red", "gray") for f in (0.05, 0.15, 0.25)
    },
}


# The cup groups written before the cup defaults were frozen (red, own closing 0.05) were defined against the old defaults:
# ready-made green channel, no cup-stage closing. Pin that explicitly so re-running them gives the same numbers as before.
OLD_CUP_DEFAULTS = {"cup.channel": "green", "cup.closing_frac": None}
for _g in ("cup", "cup_vessels", "cup_vessels_oracle", "cup_channel", "cup_channel_pred"):
    GROUPS[_g] = {n: {**OLD_CUP_DEFAULTS, **ov} for n, ov in GROUPS[_g].items()}   # a variant's own channel still wins


def _per_image(run_dir, split):
    """Per-image cup Dice, signed vCDR error (pred - expert mean) and the same error with the projection(0.05) vCDR."""
    import cv2
    import pandas as pd
    df = pd.read_csv(run_dir / "per_image.csv")
    df = df[df["split"] == split] if split != "all" else df
    proj = []
    for i in df["id"]:                                   # re-measure the saved masks with the projection diameter
        c = cv2.imread(str(run_dir / "masks" / f"{i}_cup.png"), cv2.IMREAD_GRAYSCALE) > 0
        d = cv2.imread(str(run_dir / "masks" / f"{i}_disc.png"), cv2.IMREAD_GRAYSCALE) > 0
        proj.append(vcdr_projection(c, d, 0.05))
    out = pd.DataFrame({"dice": df["cup_dice"].to_numpy(), "err": (df["vcdr_pred"] - df["vcdr_expert"]).to_numpy(),
                        "err_proj": (np.array(proj) - df["vcdr_expert"].to_numpy())}, index=df["id"])
    return out


def main():
    ap = argparse.ArgumentParser()                       # command-line options
    ap.add_argument("--dataset", required=True, choices=["drishti", "papila"])
    ap.add_argument("--split", default="train", choices=["train", "test", "all"])   # tune on train only!
    ap.add_argument("--group", required=True, choices=list(GROUPS))
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--limit", type=int, default=0)      # >0: only the first N images (quick test)
    ap.add_argument("--ref", default=None)               # variant that the paired bootstrap differences are taken against (default: first)
    a = ap.parse_args()

    base = load_config()                                 # default parameters
    samples = load_samples(a.dataset, data_root(base, a.data_root), a.split, base)
    if a.limit:
        samples = samples[:a.limit]
    rows = []                                            # one row per variant
    per = {}                                             # variant -> per-image table (for the paired comparison)
    for name, ov in GROUPS[a.group].items():
        cfg = with_overrides(base, ov)                   # default config with ONE choice changed
        out = PROJECT_ROOT / "results" / "ablations" / f"{a.dataset}_{a.split}_{name}"
        print(f"\n=== {name}: {ov}")
        run_dataset(samples, cfg, out, verbose=False)    # run the pipeline with this variant
        s = evaluate_run(out, samples, verbose=False)    # score it
        per[name] = _per_image(out, a.split)             # per-image errors, incl. the projection vCDR
        for sp, d in s["splits"].items():
            rows.append({"variant": name, "split": sp, "n": d["n"], "failed": d["n_failed"],
                         "loc_hit": d["loc_hit"]["mean"], "disc_dice": d["disc_dice"]["mean"],
                         "disc_iou": d["disc_iou"]["mean"], "disc_mbd": d["disc_mbd"]["mean"],
                         "cup_dice": d["cup_dice"]["mean"],
                         "vcdr_mae": d.get("vcdr_vs_expert", d["vcdr_vs_gt_mask"]).get("mae"),
                         "time_s": d["time_s_mean"]})    # mean scores of this variant
        e = per[name]["err"]
        rows[-1].update(vcdr_bias=e.mean(), vcdr_mae_proj05=per[name]["err_proj"].abs().mean(),
                        vcdr_bias_proj05=per[name]["err_proj"].mean())
    names = list(GROUPS[a.group])
    first = {}                                           # disc source -> first variant of that source (default reference)
    for n in names:
        first.setdefault(GROUPS[a.group][n].get("pipeline.disc_source", "pred"), n)
    for r in rows:                                       # paired bootstrap against the reference (same images, resampled together)
        r["ref"] = a.ref or first[GROUPS[a.group][r["variant"]].get("pipeline.disc_source", "pred")]
        dd = per[r["variant"]]["dice"] - per[r["ref"]]["dice"]
        de = per[r["variant"]]["err"].abs() - per[r["ref"]]["err"].abs()
        (r["d_dice"], r["d_dice_lo"], r["d_dice_hi"]) = (dd.mean(), *M.bootstrap_ci(dd.to_numpy()))
        (r["d_mae"], r["d_mae_lo"], r["d_mae_hi"]) = (de.mean(), *M.bootstrap_ci(de.to_numpy()))
    import pandas as pd
    df = pd.DataFrame(rows)
    df.insert(1, "ref", df.pop("ref"))
    out_csv = PROJECT_ROOT / "results" / "ablations" / f"{a.dataset}_{a.split}_{a.group}.csv"
    df.to_csv(out_csv, index=False)                      # comparison table (the slides read this)
    show = ["variant", "ref", "cup_dice", "vcdr_mae", "vcdr_bias", "vcdr_mae_proj05", "vcdr_bias_proj05", "d_dice", "d_dice_lo", "d_dice_hi",
            "d_mae", "d_mae_lo", "d_mae_hi"]               # d_* = variant - reference, paired bootstrap 95% CI (d_mae < 0 = better)
    print("\nreference = the variant in column 'ref' (see the csv)")
    print(df[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nsaved {out_csv}")


if __name__ == "__main__":   # run main() only when the file is executed, not when imported
    main()
