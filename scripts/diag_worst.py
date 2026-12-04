"""The N images with the largest absolute vCDR error of a saved ablation run (TRAIN), with cup Dice, signed error and disc Dice.
  python scripts/diag_worst.py --run f1_base_gt --run f1_base_pred
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # make "import odoc" work
import pandas as pd
from odoc.config import PROJECT_ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True)   # variant name in results/ablations/
    ap.add_argument("--dataset", default="drishti")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    out = PROJECT_ROOT / "results" / "diag"
    out.mkdir(parents=True, exist_ok=True)
    text = []
    for r in a.run:
        df = pd.read_csv(PROJECT_ROOT / "results" / "ablations" / f"{a.dataset}_{a.split}_{r}" / "per_image.csv")
        df["vcdr_error"] = df["vcdr_pred"] - df["vcdr_expert"]
        df["abs_error"] = df["vcdr_error"].abs()
        w = df.sort_values("abs_error", ascending=False).head(a.n)
        share = w["abs_error"].sum() / df["abs_error"].sum()
        text.append(f"### {r}: {a.n} worst of {len(df)} images by |vCDR error| (they carry {share:.0%} of the summed absolute error)\n")
        text.append(w[["id", "cup_dice", "vcdr_pred", "vcdr_expert", "vcdr_error", "disc_dice"]].round(3).to_string(index=False))
        text.append("")
    s = "\n".join(text)
    (out / ("worst_" + "_".join(a.run) + ".txt")).write_text(s + "\n", encoding="utf-8")
    print(s)


if __name__ == "__main__":
    main()
