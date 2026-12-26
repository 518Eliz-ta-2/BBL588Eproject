"""Run the pipeline on a dataset split, then evaluate it.

Examples
  python scripts/run_pipeline.py --dataset drishti --split all --name baseline --overlays --panels 5
  python scripts/run_pipeline.py --dataset drishti --split train --name no_vessel --set vessels.enabled=false
  python scripts/run_pipeline.py --dataset drishti --split all --name oracle_disc --set pipeline.disc_source=gt
  python scripts/run_pipeline.py --dataset papila --split test --name papila_ext --threshold 0.61 
"""
#just an example we use 0.71 -> real final value

import argparse                 # read command-line options
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # make "import odoc" work without installing

from odoc.config import PROJECT_ROOT, data_root, load_config 
from odoc.datasets import load_samples  
from odoc.runner import evaluate_run, run_dataset 


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # --help shows the examples above
    ap.add_argument("--dataset", required=True, choices=["drishti", "papila"])
    ap.add_argument("--split", default="all", choices=["train", "test", "all"])
    ap.add_argument("--name", required=True, help="run name -> results/<dataset>_<name>")
    ap.add_argument("--config", default=None, help="extra YAML merged over configs/default.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (quick tests)")
    ap.add_argument("--overlays", action="store_true", help="save GT/prediction overlay per image")
    ap.add_argument("--panels", type=int, default=0, help="save step-by-step panels for the first N images")
    ap.add_argument("--threshold", type=float, default=None,
                    help="fixed vCDR screening threshold (e.g. the one chosen on Drishti train, for PAPILA)")
    ap.add_argument("--no-eval", action="store_true")    # only run, do not score
    a = ap.parse_args()

    cfg = load_config(a.config, a.set)                   # parameters (+ any overrides)
    samples = load_samples(a.dataset, data_root(cfg, a.data_root), a.split, cfg)   # list of images
    if a.limit:
        samples = samples[:a.limit]
    if not samples:                                      # wrong data folder -> clear error
        raise SystemExit("no samples found - check --data-root and the dataset folder layout")
    out = PROJECT_ROOT / "results" / f"{a.dataset}_{a.name}"   # e.g. results/drishti_final_train
    print(f"{len(samples)} images -> {out}")
    run_dataset(samples, cfg, out, overlays=a.overlays, panels=a.panels)   # 1) run the pipeline
    if not a.no_eval:
        evaluate_run(out, samples, fixed_threshold=a.threshold)            # 2) score against the GT


if __name__ == "__main__":   # run main() only when the file is executed directly
    main()
