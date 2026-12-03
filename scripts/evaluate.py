"""Re-evaluate an existing run folder (e.g. after member B overwrote cup masks, or for masks of another method).
  python scripts/evaluate.py --run results/drishti_baseline --dataset drishti --split all
"""
import argparse                 # read command-line options
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # make "import odoc" work
from odoc.config import data_root, load_config 
from odoc.datasets import load_samples 
from odoc.runner import evaluate_run 


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)              # run folder to score
    ap.add_argument("--dataset", required=True, choices=["drishti", "papila"])
    ap.add_argument("--split", default="all", choices=["train", "test", "all"])
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--threshold", type=float, default=None)   # fixed vCDR screening threshold (optional)
    a = ap.parse_args()
    cfg = load_config(Path(a.run) / "config.yaml")       # use the SAME config the run used
    samples = load_samples(a.dataset, data_root(cfg, a.data_root), a.split, cfg)
    evaluate_run(a.run, samples, fixed_threshold=a.threshold)   # writes per_image.csv, summary.json/.md, plots


if __name__ == "__main__":
    main()
