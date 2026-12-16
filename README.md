# Classical optic disc / cup segmentation and vertical CDR (BBL 588E)

Automatic segmentation of the optic disc (OD) and optic cup (OC) in colour fundus images and
measurement of the vertical cup-to-disc ratio, **vCDR = D_cup / D_disc** (vertical diameters).
Classical image processing only - no learned models: FOV thresholding, contrast stretching,
template matching (NCC), grayscale morphology, Otsu / k-means, Canny, ellipse fitting, Hough transform.

## Pipeline

```
fundus image
 1 preprocess   FOV mask -> resize (FOV = 800 px) -> contrast stretch -> Gaussian smoothing      preprocess.py
 2 localise     brightness map + multi-scale disc template (NCC) -> disc centre + radius -> ROI  localize.py
 3 vessels      grayscale closing (disk SE, size from disc radius) on each ROI channel           vessels.py
 4 disc         Otsu (inside 2r circle) -> opening -> fill -> component -> Canny + ellipse fit   disc.py
 5 cup          closing of the red ROI channel -> Otsu inside the disc -> opening -> ellipse    cup.py
 6 vCDR         vertical extent of cup / vertical extent of disc                                 measure.py
 7 evaluation   Dice, IoU, boundary distance, vCDR MAE, Bland-Altman, ROC/AUC, time, 95% CI     runner.py, metrics.py
```

## Current results (Drishti-GS1 **train** split, 50 images; test split not yet run)

Official Drishti-GS ground truth (soft map >= 0.75). Source: `results/drishti_final_train/summary.md`.
Failed images would count as Dice 0 (none failed).

| Metric | Value (95 % bootstrap CI) |
|---|---|
| Disc localisation hit | 50 / 50 |
| Disc Dice (= F-score) | 0.960 (0.944–0.971), median 0.975 |
| Disc IoU | 0.926 (0.901–0.945) |
| Disc boundary distance, 24 directions | 7.5 px |
| Cup Dice | 0.796 (0.756–0.829) |
| vCDR MAE vs. mean expert | 0.092 (0.074–0.111) |
| Human reference (one expert vs. the others) | 0.065 |

These are optimistic: all parameters, including the edge band and Canny threshold (small grid search), were
chosen on these same 50 images. The test split gives the unbiased numbers.

Design-choice comparisons (one change at a time, train only): `results/ablations/drishti_train_*.csv`, groups
`localize`, `preprocess`, `enhance`, `vessels`, `illumination`, `disc`, `sensitivity` and the `cup_*` groups in
`scripts/ablate.py`. Vessel removal (stage 3) changes very little on train: disc Dice 0.960 with and without, final
cup Dice 0.796 vs 0.793 without (the cup stage closes its own red channel), vCDR MAE 0.092 vs 0.090. It is kept as a
standard step.
How the edge band and Canny threshold were chosen: `drishti_train_sensitivity_before_tuning.csv` (first values)
and `drishti_train_edge_grid.csv` (3 × 3 grid; the centre of the plateau was taken, not the best corner).

**Computing resources:** CPU only (AMD64, 32 logical cores), no GPU, no training. Python 3.13, OpenCV 5.1.
0.35 s per image for the whole pipeline in the current train run (earlier runs: 0.30–0.39 s; timing depends on the
computer's load). Exact versions, hardware and times of every run are in its `meta.json`.

## Project map

| Path | What it is |
|---|---|
| `RULESTOFOLLOW.md` | **start here (member B):** short summary of stages 1-4, results so far, where stages 5-6 go, our rules |
| `configs/default.yaml` | every parameter of every stage, with the training-split experiment that chose it |
| `configs/local.yaml` | your own data folder (not shared, not in git) |
| `src/odoc/types.py` | the data structures passed between stages (**the contract between the two members**) |
| `src/odoc/preprocess.py`, `localize.py`, `vessels.py`, `disc.py` | stages 1-4 (member A) |
| `src/odoc/cup.py`, `measure.py` | stages 5-6 (member B) |
| `src/odoc/pipeline.py` | runs stages 1-6 on one image |
| `src/odoc/datasets.py` | reads Drishti-GS1 and PAPILA + ground truth |
| `src/odoc/metrics.py` | Dice, IoU, boundary distance, Bland-Altman, bootstrap CI, ROC threshold |
| `src/odoc/runner.py` | runs a whole dataset, saves masks, evaluates, writes tables and plots |
| `src/odoc/viz.py` | overlays and step-by-step figures |
| `src/odoc/geometry.py`, `io_utils.py`, `config.py` | small helpers (shapes/ellipses, image files, settings) |
| `src/odoc/synthetic.py` | artificial test image for the unit tests (never used for results) |
| `scripts/run_pipeline.py` | **main command**: run + evaluate one setting |
| `scripts/ablate.py` | compare design choices (stage 7) |
| `scripts/evaluate.py` | re-score an existing run |
| `scripts/inspect_images.py` | step-by-step figures for chosen images (failure analysis) |
| `scripts/make_figures.py` | dataset example figure for the report |
| `tests/` | automatic checks; run before every push |
| `data/` | datasets (not in git) |
| `results/` | everything the scripts produce (not in git) |

## Setup (each computer)
Use **Python 3.13**. `requirements.txt` pins the exact package versions used for all reported results.
```powershell
git clone <repo-url>; cd BBL588Eproject
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q tests        # must pass
```
Create `configs/local.yaml`:
```yaml
data:
  root: C:/path/to/data      # folder that contains Drishti-GS1_files/ (and later PAPILA/)
```

## Data (not in git; each member downloads)
- **Drishti-GS1** (main): official site (IIIT Hyderabad) was unreachable; we used the Kaggle mirror
  `lokeshsaipureddi/drishtigs-retina-dataset-for-onh-segmentation`. Extract so that `data/Drishti-GS1_files/Training`
  and `.../Test` exist. Split 50 train / 51 test; 4-expert soft maps; 4 expert CDR values per image.
  Ground truth: pixel belongs to disc/cup if >= 3 of 4 experts marked it (soft map >= 0.75, the official Drishti-GS
  definition, Sivaswamy et al. ISBI 2014 Sec. 4.1). Reference vCDR = mean of the 4 experts.
  Check: GT pixel counts of 10 test images match an independent copy (DP-GlaucomaSegmentation) exactly.
- **PAPILA** (external validation, later): `https://ndownloader.figshare.com/files/35013982` -> `data/PAPILA/`.
  Run only once, after everything is frozen on Drishti.

## Running
```powershell
# whole pipeline + evaluation on the training split, with figures
.\.venv\Scripts\python.exe scripts\run_pipeline.py --dataset drishti --split train --name my_run --overlays --panels 5
# one design variant
.\.venv\Scripts\python.exe scripts\run_pipeline.py --dataset drishti --split train --name hough --set disc.refine=hough
# design-choice tables (TRAIN only)
.\.venv\Scripts\python.exe scripts\ablate.py --dataset drishti --split train --group disc
# FINAL, once: train (to choose the screening threshold T) + test
.\.venv\Scripts\python.exe scripts\run_pipeline.py --dataset drishti --split all --name final --overlays --panels 5
```
Each run writes `results/<dataset>_<name>/`: `summary.md` (read this first), `per_image.csv`, `predictions.csv`,
`masks/`, `overlays/`, `panels/`, `plots/`, `config.yaml` (exact settings) and `meta.json` (git commit, CPU, versions).

Extra columns, for comparing with papers that score differently (same masks, evaluation only):
- **Drishti-GS official protocol** (Sivaswamy et al., ISBI 2014, Sec. 4): ground truth = soft map >= 0.75 (our main
  ground truth), F-score (= Dice), boundary distance `*_bloc24` (24 directions from the experts' disk centre,
  `<id>_diskCenter.txt`), and `vcdr_error_per_expert` (|CDR error| against each of the 4 experts; "avg" = Table 2 "Avg").
  For the official comparison use `disc_dice`, `cup_dice`, `disc_bloc24`, `vcdr_error_per_expert.avg`.
- `*_rbd4`, `*_rbd8`: boundary error from the GT centroid in 4 / 8 directions (Gao et al. 2019, Zhou et al. 2019).
- `*_mbd`: mean distance over all boundary pixels (our own boundary measure).
- `*_gt50`: the same scores against ground truth >= 2 of 4 experts (used by us until 2026-11-29).

## For member B: adding stages 5-6 and the cup comparison
1. Pull the repo, set up as above, run the tests.
2. **Work without waiting for stages 1-4:** `--set pipeline.disc_source=gt` gives your cup code the expert disc
   ("oracle disc"). This run is also a report result: cup quality when the disc is perfect.
3. In `src/odoc/cup.py` write `def my_method(disc, cfg) -> CupResult`, add it to `METHODS`, add its parameters
   under `cup:` in `configs/default.yaml`. Inputs: `disc.roi_rgb` / `disc.roi_channels[...]`, `disc.mask`,
   `disc.radius` (ROI coordinates). The final cup closes the raw red channel itself (`cup.closing_frac`).
4. Add a `"cup"` group to `GROUPS` in `scripts/ablate.py` (e.g. otsu vs kmeans, k=2 vs 3, with/without ellipse) and
   run it on `--split train`.
5. vCDR: `measure.py` uses the vertical extent of the masks; add the ellipse-based diameter as a cross-check there.
6. Do not change `types.py`, `metrics.py` or `runner.py` alone - agree first, they are shared.

## Presentation
`presentation/build_deck.py` builds `presentation/BBL588E_presentation.pptx` **from the saved results** - no number is
typed by hand. Text that cannot come from a run (names, method description, published numbers, references) is in
`presentation/deck.yaml`.
```powershell
.\.venv\Scripts\python.exe presentation\build_deck.py     # prints the slides that are still "TO FILL"
```
- Member B: fill `member_b:` in `deck.yaml`; the cup design-choice chart appears when
  `results/ablations/drishti_train_cup.csv` exists.
- Final talk: after the single `--split all --name final` run set `runs.main: results/drishti_final`; the screening,
  test-set and literature slides then fill in automatically.
- Published numbers go into `literature:` in `deck.yaml`, copied from the paper with table/page.
- Edit the generator or `deck.yaml`, not the .pptx: rebuilding overwrites manual edits in PowerPoint.

## Rules we follow (fair evaluation, no fabrication)
1. Every number in the slides/report comes from a `summary.json` in `results/`, produced by a committed version of the
   code (commit hash in `meta.json`).
2. Parameters are chosen on the **train** split only. The **test** split is run once with the final setting.
3. Failed images are scored as empty predictions (Dice 0) - never silently dropped.
4. The screening threshold T (vCDR >= T -> glaucoma suspect) is chosen on Drishti train (Youden index) and reused
   unchanged on test and PAPILA.
5. Literature comparison: same test set (Drishti-GS1, 51 images) whenever the paper reports it; otherwise clearly
   labelled "different data".

## Working together with git
- One private GitHub repo; `main` always runs and passes tests.
- Work on branches (`disc-...`, `cup-...`), open a pull request, the other member reads it, then merge.
- Results and data are not committed; share final `results/<run>/summary.*` and figures through the shared drive,
  together with the commit hash that produced them.

## Reference code consulted
Ideas (not code) were compared with: Kumar & Kumar (2022) re-implementation in madhur0770/Glaucoma-using-DL
(`scripts/20_classical_baseline.py`), AkosKappel/DP-GlaucomaSegmentation (`ROI/template_matching.py`),
DIP-2026-MINI-PROJECT CDR estimation, NupurBhaisare CDR calculation. Cite any repository whose code is adapted.
