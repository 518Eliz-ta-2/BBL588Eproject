"""Design-choice comparison (stage 7). Runs each variant on one split and writes one comparison table.
Choose settings on --split train; report the chosen setting once on --split test.
  python scripts/ablate.py --dataset drishti --split train --group disc
"""
import argparse                 # read command-line options
import sys                      # sys.path: where Python looks for modules
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  
from odoc.config import PROJECT_ROOT, data_root, load_config, with_overrides  
from odoc.datasets import load_samples  
from odoc.runner import evaluate_run, run_dataset  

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
    # member B adds a "cup" group here, e.g. {"cup_otsu": {"cup.method": "otsu"}, "cup_kmeans": {...}}
}


def main():
    ap = argparse.ArgumentParser()                       # command-line options
    ap.add_argument("--dataset", required=True, choices=["drishti", "papila"])
    ap.add_argument("--split", default="train", choices=["train", "test", "all"])   # tune on train only!
    ap.add_argument("--group", required=True, choices=list(GROUPS))
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--limit", type=int, default=0)      # >0: only the first N images (quick test)
    a = ap.parse_args()

    base = load_config()                                 # default parameters
    samples = load_samples(a.dataset, data_root(base, a.data_root), a.split, base)
    if a.limit:
        samples = samples[:a.limit]
    rows = []                                            # one row per variant
    for name, ov in GROUPS[a.group].items():
        cfg = with_overrides(base, ov)                   # default config with ONE choice changed
        out = PROJECT_ROOT / "results" / "ablations" / f"{a.dataset}_{a.split}_{name}"
        print(f"\n=== {name}: {ov}")
        run_dataset(samples, cfg, out, verbose=False)    # run the pipeline with this variant
        s = evaluate_run(out, samples, verbose=False)    # score it
        for sp, d in s["splits"].items():
            rows.append({"variant": name, "split": sp, "n": d["n"], "failed": d["n_failed"],
                         "loc_hit": d["loc_hit"]["mean"], "disc_dice": d["disc_dice"]["mean"],
                         "disc_iou": d["disc_iou"]["mean"], "disc_mbd": d["disc_mbd"]["mean"],
                         "cup_dice": d["cup_dice"]["mean"],
                         "vcdr_mae": d.get("vcdr_vs_expert", d["vcdr_vs_gt_mask"]).get("mae"),
                         "time_s": d["time_s_mean"]})    # mean scores of this variant
    import pandas as pd
    df = pd.DataFrame(rows)
    out_csv = PROJECT_ROOT / "results" / "ablations" / f"{a.dataset}_{a.split}_{a.group}.csv"
    df.to_csv(out_csv, index=False)                      # comparison table (the slides read this)
    print("\n" + df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nsaved {out_csv}")


if __name__ == "__main__":   # run main() only when the file is executed, not when imported
    main()
