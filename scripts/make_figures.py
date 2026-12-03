"""Figures for the report/slides that do not depend on a pipeline run.
  dataset   representative Drishti-GS1 images (normal and glaucoma) with the experts' disc/cup outlines
            and the experts' vCDR. Uses TRAINING images only (the test set stays unseen).
  python scripts/make_figures.py dataset --n 3
Output: results/figures/
"""
import argparse                 # read command-line options
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # make "import odoc" work
import cv2  
import numpy as np  
from odoc.config import PROJECT_ROOT, data_root, load_config  
from odoc.datasets import load_samples  
from odoc.viz import overlay  

OUT = PROJECT_ROOT / "results" / "figures"      # where the figure is saved


def dataset_figure(n: int, data_root_arg: str | None) -> Path:
    """Grid: n normal + n glaucoma training images, each as full image + zoom on the disc, GT outlines in green."""
    import matplotlib
    matplotlib.use("Agg")                        # save to file, no window
    import matplotlib.pyplot as plt

    cfg = load_config()
    samples = load_samples("drishti", data_root(cfg, data_root_arg), "train", cfg)   # TRAIN images only
    groups = {"Normal": [s for s in samples if s.label == 0][:n], "Glaucoma": [s for s in samples if s.label == 1][:n]}  # first n of each class
    fig, axes = plt.subplots(2, 2 * n, figsize=(4 * n * 2, 8))   # 2 rows (classes), 2 panels per image
    for row, (name, group) in enumerate(groups.items()):
        for j, s in enumerate(group):
            rgb = s.load_image()
            gd, gc = s.load_gt()                 # experts' disc and cup
            full = rgb.copy()
            for m in (gd, gc):                   # draw both outlines on the full image
                cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(full, cs, -1, (0, 255, 0), 6)
            zoom = overlay(rgb, None, None, gd, gc, size=500)   # crop around the disc with the GT outlines
            for k, (img, sub) in enumerate(((full, "full image"), (zoom, "optic disc region"))):
                ax = axes[row, 2 * j + k]
                ax.imshow(img)
                ax.axis("off")
                ax.set_title(f"{name}: {s.id}\n{sub}" + (f", expert vCDR {s.vcdr_expert:.2f}" if k else ""), fontsize=10)
    n_exp = round(4 * float(cfg["data"]["drishti"]["gt_threshold"]))   # 0.75 -> "3 of 4 experts"
    fig.suptitle(f"Drishti-GS1 (training split): expert disc and cup outlines (green, >= {n_exp} of 4 experts)")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "dataset_examples.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figure", choices=["dataset"])          # which figure to make
    ap.add_argument("--n", type=int, default=2, help="images per class")
    ap.add_argument("--data-root", default=None)
    a = ap.parse_args()
    print("saved", dataset_figure(a.n, a.data_root))


if __name__ == "__main__":
    main()
