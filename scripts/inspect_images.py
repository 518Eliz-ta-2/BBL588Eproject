"""Save step-by-step panels for chosen images (failure analysis).
  python scripts/inspect_images.py --dataset drishti --ids drishtiGS_101 drishtiGS_018 --out results/inspect
"""
import argparse                 # read command-line options
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # make "import odoc" work
from odoc import metrics as M 
from odoc.config import PROJECT_ROOT, data_root, load_config  
from odoc.datasets import load_samples 
from odoc.io_utils import imwrite  
from odoc.pipeline import run_image  
from odoc.viz import overlay, stage_panel  


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="drishti")
    ap.add_argument("--ids", nargs="+", required=True)   # one or more image names
    ap.add_argument("--out", default=str(PROJECT_ROOT / "results" / "inspect"))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")   # optional config changes
    ap.add_argument("--data-root", default=None)
    a = ap.parse_args()
    cfg = load_config(None, a.set)
    samples = {s.id: s for s in load_samples(a.dataset, data_root(cfg, a.data_root), "all", cfg)}   # id -> Sample
    for i in a.ids:
        s = samples[i]
        rgb = s.load_image(); gd, gc = s.load_gt()       # image and its GT
        res = run_image(rgb, cfg, gt_disc=gd)            # run the pipeline (GT only used if disc_source=gt)
        dd = M.dice(res.disc_full, gd)                   # disc Dice of this image
        stage_panel(res.disc, Path(a.out) / f"{i}_panel.png", res.cup.mask,
                    title=f"{i}  disc Dice {dd:.3f}  method {res.disc.method}  flags {res.disc.flags}")   # step-by-step figure
        imwrite(Path(a.out) / f"{i}_overlay.png", overlay(rgb, res.disc_full, res.cup_full, gd, gc, text=f"{i} disc Dice {dd:.3f}"))  # GT vs prediction
        print(i, f"disc Dice {dd:.3f}", res.disc.method, res.disc.flags)


if __name__ == "__main__":
    main()
