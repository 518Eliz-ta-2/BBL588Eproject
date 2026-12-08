"""One tidy table of the cup design choices for the slides: results/ablations/drishti_train_cup.csv (TRAIN, our predicted disc).
Reads the per-image files of runs that are already saved in results/ablations/ (nothing is run here). Every row is one saved run;
cup Dice and vCDR error are re-computed from its per_image.csv, and the differences to the final setting are paired over the
same images with a 95 % bootstrap CI. Rows on the expert disc (cup stage alone) go to drishti_train_cup_expert_disc.csv.
The chart in presentation/build_deck.py reads only the columns `variant` and `cup_dice`, so one file holds one disc source.
  python scripts/make_cup_table.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # make "import odoc" work
import numpy as np
import pandas as pd
from odoc import metrics as M
from odoc.config import PROJECT_ROOT

ABL = PROJECT_ROOT / "results" / "ablations"
FINAL = "red, Otsu (final)"
# (variant name on the slide, group, saved run name for the predicted disc, saved run name for the expert disc or None, what changed)
ROWS = [
    (FINAL,                     "final",   "f1_base_pred",         "f1_base_gt",          "final setting: Otsu, red, closing 0.05, ellipse, opening 0.08"),
    ("green, Otsu",             "channel", "otsu_green_pred",      "otsu_green_gt",       "channel green (ready-made, closing 0.15)"),
    ("gray, Otsu",              "channel", "otsu_gray_pred",       "otsu_gray_gt",        "channel gray (ready-made, closing 0.05)"),
    ("red, k-means k=2",        "method",  "kmeans_red_pred",      "kmeans_red_gt",       "k-means k=2 instead of Otsu"),
    ("red+green, k-means",      "method",  "f4_kmeans_rg_pred",    "f4_kmeans_rg_gt",     "k-means on standardised red and green"),
    ("green, k-means k=2",      "method",  "kmeans_green_pred",    "kmeans_green_gt",     "green channel, k-means k=2"),
    ("green, k-means k=3",      "method",  "kmeans_k3",            None,                  "green channel, k-means k=3"),
    ("red, closing none",       "closing", "f1_close_none_pred",   "f1_close_none_gt",    "no closing"),
    ("red, closing 0.02",       "closing", "f1_close_0.02_pred",   "f1_close_0.02_gt",    "closing 0.02 x disc diameter"),
    ("red, closing 0.03",       "closing", "f1_close_0.03_pred",   "f1_close_0.03_gt",    "closing 0.03 x disc diameter"),
    ("red, no ellipse",         "ellipse", "f2_no_ellipse_pred",   "f2_no_ellipse_gt",    "raw mask instead of ellipse"),
    ("red, opening 0.04",       "opening", "f3_open_0.04_pred",    "f3_open_0.04_gt",     "opening 0.04 x disc diameter"),
    ("red, opening 0.12",       "opening", "f3_open_0.12_pred",    "f3_open_0.12_gt",     "opening 0.12 x disc diameter"),
]
EXTRA_EXPERT = [  # closing sizes that were only run on the expert disc (kmeans = Otsu here, red / green / gray at equal closing)
    (f"{ch}, k-means, closing {f:.2f}", "closing", None, f"kmeans_{ch}_close_{f:.2f}", f"{ch}, closing {f:.2f} x disc diameter (k-means k=2)")
    for ch in ("green", "red", "gray") for f in (0.05, 0.15, 0.25)]


def per_image(run):
    d = pd.read_csv(ABL / f"drishti_train_{run}" / "per_image.csv").set_index("id")
    d = d[d["split"] == "train"]
    return pd.DataFrame({"cup_dice": d["cup_dice"], "err": d["vcdr_pred"] - d["vcdr_expert"], "disc_dice": d["disc_dice"]})


def table(rows, col, ref_name):
    ref = per_image(next(r[col] for r in rows if r[0] == ref_name))
    out = []
    for r in rows:
        if r[col] is None:
            continue
        p = per_image(r[col]).loc[ref.index]
        dd, de = (p.cup_dice - ref.cup_dice).to_numpy(), (p.err.abs() - ref.err.abs()).to_numpy()
        out.append({"variant": r[0], "group": r[1], "change": r[4], "n": len(p), "disc_dice": p.disc_dice.mean(),
                    "cup_dice": p.cup_dice.mean(), "cup_dice_ci_lo": M.bootstrap_ci(p.cup_dice.to_numpy())[0],
                    "cup_dice_ci_hi": M.bootstrap_ci(p.cup_dice.to_numpy())[1],
                    "vcdr_mae": p.err.abs().mean(), "vcdr_bias": p.err.mean(),
                    "d_dice_vs_final": dd.mean(), "d_dice_lo": M.bootstrap_ci(dd)[0], "d_dice_hi": M.bootstrap_ci(dd)[1],
                    "d_mae_vs_final": de.mean(), "d_mae_lo": M.bootstrap_ci(de)[0], "d_mae_hi": M.bootstrap_ci(de)[1],
                    "final": r[0] == ref_name, "run": r[col]})
    return pd.DataFrame(out)


def main():
    pred = table(ROWS, 2, FINAL)
    pred["disc_source"] = "predicted"
    pred.to_csv(ABL / "drishti_train_cup.csv", index=False)
    exp = table(ROWS + EXTRA_EXPERT, 3, FINAL)
    exp["disc_source"] = "expert"
    exp.to_csv(ABL / "drishti_train_cup_expert_disc.csv", index=False)
    show = ["variant", "cup_dice", "vcdr_mae", "vcdr_bias", "d_dice_vs_final", "d_dice_lo", "d_dice_hi", "d_mae_vs_final", "d_mae_lo", "d_mae_hi"]
    for name, df in (("predicted disc", pred), ("expert disc", exp)):
        print(f"\n== {name}")
        print(df[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    # the final-setting row must equal the final run's train numbers
    f = pd.read_csv(PROJECT_ROOT / "results" / "drishti_final" / "per_image.csv")
    f = f[f["split"] == "train"]
    print("\ncheck vs results/drishti_final (train): cup Dice %.4f vs %.4f, vCDR MAE %.4f vs %.4f" % (
        pred.loc[pred.final, "cup_dice"].iloc[0], f.cup_dice.mean(), pred.loc[pred.final, "vcdr_mae"].iloc[0],
        (f.vcdr_pred - f.vcdr_expert).abs().mean()))


if __name__ == "__main__":
    main()
