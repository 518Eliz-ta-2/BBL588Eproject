"""Hand-made shapes with known vertical diameters (cross-checks in measure.py)."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # make "import odoc" work

from odoc.geometry import ellipse_mask
from odoc.measure import (ellipse_vertical_diameter, vcdr, vcdr_ellipse, vcdr_projection,
                          vertical_diameter, vertical_projection_diameter)


def test_ellipse_unrotated():
    assert math.isclose(ellipse_vertical_diameter(((50, 50), (40, 60), 0)), 60.0)    # h = vertical axis
    assert math.isclose(ellipse_vertical_diameter(((50, 50), (60, 40), 90)), 60.0)   # rotated by 90 deg


def test_ellipse_rotated_45():
    # a = 30, b = 10, t = 45 deg: half-height = sqrt(900/2 + 100/2) = sqrt(500)
    assert math.isclose(ellipse_vertical_diameter(((0, 0), (60, 20), 45)), 2 * math.sqrt(500))


def test_ellipse_circle_and_none():
    assert math.isclose(ellipse_vertical_diameter(((5, 5), (30, 30), 33)), 30.0)
    assert ellipse_vertical_diameter(None) == 0.0


def test_ellipse_matches_mask_extent():
    for e in [((100, 100), (60, 90), 0), ((100, 100), (90, 60), 30), ((100, 100), (50, 120), 70)]:
        m = ellipse_mask(e, (200, 200))
        assert abs(ellipse_vertical_diameter(e) - vertical_diameter(m)) <= 2   # rasterisation error only


def test_projection_rectangle_and_empty():
    m = np.zeros((50, 50), bool); m[10:30, 5:40] = True                        # 20 rows high
    assert vertical_projection_diameter(m) == 20 == vertical_diameter(m)
    assert vertical_projection_diameter(np.zeros((5, 5), bool)) == 0


def test_projection_ignores_thin_spur_but_extent_does_not():
    m = np.zeros((100, 60), bool); m[30:50, 10:50] = True                      # 20 rows, 40 wide
    m[10:30, 30] = True                                                        # 1-px wide spur going up
    assert vertical_diameter(m) == 40                                          # existing function sees the spur
    assert vertical_projection_diameter(m, 0.05) == 20                         # 1/40 = 0.025 < 0.05 -> ignored
    assert vertical_projection_diameter(m, 0.0) == 40


def test_vcdr_variants_agree_on_ellipses():
    disc_e, cup_e = ((100, 100), (80, 100), 0), ((100, 100), (30, 50), 0)
    d, c = ellipse_mask(disc_e, (200, 200)), ellipse_mask(cup_e, (200, 200))
    assert math.isclose(vcdr_ellipse(cup_e, disc_e), 0.5)
    assert abs(vcdr(c, d) - 0.5) < 0.03 and abs(vcdr_projection(c, d, 0.0) - 0.5) < 0.03


def test_vcdr_nan_cases():
    assert math.isnan(vcdr_ellipse(None, ((1, 1), (4, 4), 0)))
    assert math.isnan(vcdr_ellipse(((1, 1), (4, 4), 0), None))
    assert math.isnan(vcdr_projection(np.ones((3, 3), bool), np.zeros((3, 3), bool)))
