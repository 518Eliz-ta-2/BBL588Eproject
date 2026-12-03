"""Sanity tests on synthetic images (code correctness only, not performance)."""
import sys
from pathlib import Path

import numpy as np
import pytest                   # test framework: run with  python -m pytest tests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # make "import odoc" work

from odoc import metrics as M  
from odoc.config import load_config, with_overrides  
from odoc.localize import localize  
from odoc.measure import vcdr, vertical_diameter 
from odoc.pipeline import run_image  
from odoc.preprocess import preprocess 
from odoc.synthetic import synthetic_fundus  


@pytest.fixture(scope="module")   # fixture = shared input, created once for all tests in this file
def cfg():
    # Synthetic vessels all meet at the disc centre and form a wide dark band there, so the synthetic
    # images need a larger closing element than real fundus images. Tests check code paths, not tuning.
    return with_overrides(load_config(), {"vessels.se_diameter_frac_disc": 0.15})


@pytest.fixture(scope="module")
def synth():
    return synthetic_fundus()     # fake image + its true disc and cup masks


def test_metrics_basic():
    """Dice / IoU / boundary distance / vCDR on hand-made squares with known answers."""
    a = np.zeros((50, 50), bool); a[10:30, 10:30] = True          # 20x20 square = 400 px
    assert M.dice(a, a) == pytest.approx(1.0)                      # identical masks -> 1
    assert M.iou(a, a) == pytest.approx(1.0)
    assert M.mean_boundary_distance(a, a) == pytest.approx(0.0)
    b = np.zeros_like(a); b[10:30, 20:40] = True                   # shifted square, overlap 200 px
    assert M.dice(a, b) == pytest.approx(2 * 200 / 800)
    assert M.iou(a, b) == pytest.approx(200 / 600)
    assert vertical_diameter(a) == 20
    c = np.zeros_like(a); c[15:25, 15:25] = True                   # 10 px high "cup" in a 20 px "disc"
    assert vcdr(c, a) == pytest.approx(0.5)


def test_radial_boundary_distance():
    """Circle of radius 55 vs radius 50 -> boundary error about 5 px in every direction."""
    yy, xx = np.mgrid[:200, :200]
    gt = (xx - 100) ** 2 + (yy - 100) ** 2 <= 50 ** 2
    bigger = (xx - 100) ** 2 + (yy - 100) ** 2 <= 55 ** 2
    assert M.radial_boundary_distance(gt, gt, 4) == pytest.approx(0.0)
    assert M.radial_boundary_distance(bigger, gt, 4) == pytest.approx(5.0, abs=1.0)
    assert M.radial_boundary_distance(bigger, gt, 8) == pytest.approx(5.0, abs=1.0)
    assert M.radial_boundary_distance(np.zeros_like(gt), gt, 4) == pytest.approx(50.0, abs=1.0)  # empty prediction
    # official Drishti-GS form: 24 directions from a given disk centre
    assert M.radial_boundary_distance(bigger, gt, 24, center=(100.0, 100.0)) == pytest.approx(5.0, abs=1.0)


def test_drishti_gt_thresholds(tmp_path):
    """Soft map -> binary GT: 0.5 keeps >= 2 of 4 experts, 0.75 keeps >= 3 of 4."""
    import cv2
    from odoc.datasets import _DrishtiGT
    soft = np.zeros((10, 10), np.uint8)
    soft[:, 0:3], soft[:, 3:6], soft[:, 6:8] = 255, 191, 128      # 4/4, 3/4, 2/4 experts
    cv2.imwrite(str(tmp_path / "od.png"), soft)                   # tmp_path = temporary folder from pytest
    cv2.imwrite(str(tmp_path / "cup.png"), soft)
    gt = _DrishtiGT(str(tmp_path / "od.png"), str(tmp_path / "cup.png"), 0.5, (0.75,))
    od, _ = gt()
    assert od[0].sum() == 8                                       # >= 2 of 4
    od75, _ = gt.alternatives()["gt75"]
    assert od75[0].sum() == 6                                     # >= 3 of 4


def test_bland_altman():
    ba = M.bland_altman(np.array([0.5, 0.6, 0.7]), np.array([0.4, 0.5, 0.6]))   # always 0.1 too high
    assert ba["bias"] == pytest.approx(0.1)


def test_inter_expert_and_bootstrap():
    # experts 0.5, 0.6, 0.7, 0.8 -> expert 0.5 vs mean(0.6,0.7,0.8)=0.7 -> 0.2, etc.
    err = M.inter_expert_abs_errors([0.5, 0.6, 0.7, 0.8])
    assert err == pytest.approx([0.2, 0.0667, 0.0667, 0.2], abs=1e-3)
    lo, hi = M.bootstrap_ci(np.arange(100.0))                     # mean of 0..99 is 49.5
    assert lo < 49.5 < hi                                         # the CI must contain it


def test_screening_threshold():
    s = M.screening([0.3, 0.4, 0.7, 0.8], [0, 0, 1, 1], threshold=0.7)   # perfectly separable example
    assert (s["TP"], s["TN"], s["FP"], s["FN"]) == (2, 2, 0, 0)
    assert M.youden_threshold([0.3, 0.4, 0.7, 0.8], [0, 0, 1, 1]) == pytest.approx(0.7)


def test_preprocess_scale(cfg, synth):
    """After stage 1 the FOV must be ~800 px wide (scale normalisation works)."""
    img, _, _ = synth
    pre = preprocess(img, cfg)
    assert abs(pre.fov_diameter - cfg["preprocess"]["work_fov_diameter"]) < 5


@pytest.mark.parametrize("method", ["brightest", "template", "combined"])   # run the test once per method
def test_localisation(cfg, synth, method):
    """Every localisation method must put the centre inside the true disc."""
    img, disc, _ = synth
    c = with_overrides(cfg, {"localize.method": method})
    pre = preprocess(img, c)
    loc = localize(pre, c)
    x, y = loc.center[0] / pre.scale, loc.center[1] / pre.scale   # work -> original coordinates
    assert disc[int(y), int(x)], f"{method} centre outside disc"


@pytest.mark.parametrize("refine", ["canny_ellipse", "contour_ellipse", "hough", "none"])
def test_disc_segmentation(cfg, synth, refine):
    """Every refinement must reach disc Dice > 0.85 on the synthetic image (code works end to end)."""
    img, disc, _ = synth
    out = run_image(img, with_overrides(cfg, {"disc.refine": refine}))
    assert M.dice(out.disc_full, disc) > 0.85, (refine, out.disc.flags)


def test_oracle_disc(cfg, synth):
    """Oracle mode must give back (almost exactly) the GT disc."""
    img, disc, _ = synth
    out = run_image(img, with_overrides(cfg, {"pipeline.disc_source": "gt"}), gt_disc=disc)
    assert M.dice(out.disc_full, disc) > 0.97
