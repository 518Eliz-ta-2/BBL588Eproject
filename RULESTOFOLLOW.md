# Handover: stages 1-4 done, stages 5-6 next

Short guide for member B. Details are in `README.md`; every setting and why it was chosen is in
`configs/default.yaml`.

## Start here (about 15 minutes)
- Clone the repo and follow **Setup** in `README.md` (Python 3.13, `pip install -r requirements.txt`).
- Download Drishti-GS1 (Kaggle link in `README.md`) and create your own `configs/local.yaml` with your data path.
- Run the tests: `.\.venv\Scripts\python.exe -m pytest -q tests` (all must pass).
- Run once on train: `.\.venv\Scripts\python.exe scripts\run_pipeline.py --dataset drishti --split train --name first_try`
  and open `results/drishti_first_try/summary.md`.

## What stages 1-4 do (member A, finished, git tag `stages1-4-locked`)
- **1 Preprocessing** (`preprocess.py`): field-of-view mask, resize so the FOV is 800 px wide, contrast stretch
  (1st-99th percentile), Gaussian smoothing. Red channel for the disc, gray for localisation (green kept for cup tests).
- **2 Disc localisation** (`localize.py`): brightness map + bright-disc template matched at 7 sizes (NCC).
  Gives the disc centre **and** its radius; the radius sets the crop size and all later element sizes.
- **3 Vessel removal** (`vessels.py`): grayscale closing with a disk element sized from the disc
  (0.05 x disc diameter on red, 0.15 x on green).
- **4 Disc segmentation** (`disc.py`): Otsu only inside a circle of 2 x radius, opening, hole filling,
  component near the centre, then Canny edges near that boundary fitted with an outlier-robust ellipse.

## Results so far (train split, 50 images, with the final cup)
- Disc found in 50/50 images; disc Dice 0.960 (95 % CI 0.944-0.971); boundary error 7.5 px; about 0.3-0.4 s per image
  (0.35 s in the current run).
- Cup Dice 0.796 (0.756-0.829), vCDR error 0.092 (0.074-0.111). Experts differ from each other by 0.065.
  With the experts' disc the cup gives 0.801 / 0.095, so the remaining vCDR error comes from the cup stage.
- Source: `results/drishti_final_train/summary.md` and `results/drishti_oracle_disc_train/summary.md`
  (commit 6e3c767; you can regenerate them with the commands above).

## What we learned (design-choice tables in `results/ablations/`, `scripts/ablate.py`)
- Template matching finds the disc in 100 % of images; brightness alone only 92 %.
- Otsu inside the 2r circle handles uneven lighting: mean Dice 0.936 -> 0.960, worst image 0.456 -> 0.734.
- Canny + ellipse beats Otsu alone (0.960 vs 0.949) and the Hough circle (0.906).
- Vessel removal (stage 3) changes very little: disc Dice 0.960 with and without, final cup Dice 0.796 with,
  0.793 without (the cup stage closes its own red channel). It is kept as a standard step.- The disc choices also help the vCDR: error 0.092 with Canny + ellipse, 0.107 with Otsu alone, 0.125 with the
  Hough circle.
- Histogram equalisation inside the crop hurts badly (0.766); the plain stretch is kept.
- The two hardest images: drishtiGS_040 and drishtiGS_101 (bright tissue / faint edge around the disc).

## Your part (stages 5-6) — done: final cup = Otsu on the closed red channel (`cup.py`, merged in PRs #1 and #2)
- **Cup:** `src/odoc/cup.py`. Each method is a function in `METHODS`, selected in `configs/default.yaml` under
  `cup: method:`. The box at the top of the file explains the input and output.
- **What you get from stage 4:** `disc.roi_rgb` and `disc.roi_channels[...]`, `disc.mask`, `disc.radius`.
  **Return** a `CupResult` whose mask has the same shape as `disc.mask`.
- **Cup settings:** `cup:` section in `configs/default.yaml`.
- **vCDR:** `src/odoc/measure.py` already works; you can add an ellipse-based check.
- **Your comparison table:** add a `"cup"` group in `scripts/ablate.py`, run with `--split train --group cup`.
- **Your slides:** fill the `member_b:` section in `presentation/deck.yaml`.
- **Work without my disc:** add `--set pipeline.disc_source=gt` (uses the experts' disc). This is also a
  result for the report: cup quality when the disc is perfect.

## Rules we agreed on
- Choose settings on **train only**. We run the test split **once, together**, at the end.
- Every number on slides/report must come from a saved run. Nothing typed by hand or estimated.
- Classical methods only (no neural networks / trained models).
- Put parameters in `configs/default.yaml`, not inside the code.
- Score with the existing scripts, so both stages are measured the same way.
- Please don't change stages 1-4, `types.py`, `metrics.py` or `runner.py` without talking to me first.
- Run the tests before every push. Work on your own branch and open a pull request.
- Never commit data, results, slides, PDFs or `configs/local.yaml`.

## What's left for both of us
- ~~Your cup method + its comparison table (train).~~ Done.
- ~~Re-run the disc tables with your final cup.~~ Done (commit 6e3c767). Next: the single test run, then rebuild the slides.
- PAPILA external check (optional, once, at the very end).
- Split the 10-minute talk and rehearse.
