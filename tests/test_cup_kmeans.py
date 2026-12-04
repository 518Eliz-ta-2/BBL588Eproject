"""cup_kmeans: runs, stays inside the disc, and degenerate inputs give flags instead of crashes."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # make "import odoc" work

from odoc.config import load_config, with_overrides
from odoc.cup import METHODS, segment_cup
from odoc.geometry import ellipse_mask
from odoc.types import DiscResult


def _disc(green, mask):
    return DiscResult(box=(0, 0, 100, 100), scale=1.0, orig_shape=(100, 100), work_shape=(100, 100),
                      center=(50, 50), radius=30.0, roi_rgb=np.zeros((100, 100, 3), np.uint8),
                      roi_fov=np.ones((100, 100), bool), roi_channels={"green": green},
                      mask=mask, ellipse=None, method="test")


def _cfg(**kw):
    # these tests build green ROI channels by hand, so they pin the ready-made green channel (the config default is red, own closing)
    return with_overrides(load_config(), {"cup.method": "kmeans", "cup.channel": "green", "cup.closing_frac": None,
                                          **{f"cup.{k}": v for k, v in kw.items()}})


def _two_level():
    disc = ellipse_mask(((50, 50), (60, 60), 0), (100, 100))
    cup = ellipse_mask(((50, 50), (24, 24), 0), (100, 100))
    g = np.full((100, 100), 40, np.uint8); g[disc] = 120; g[cup] = 220
    return _disc(g, disc), cup


def test_registered_and_finds_known_cup():
    assert "kmeans" in METHODS
    d, cup = _two_level()
    r = segment_cup(d, _cfg())
    assert r.flags == [] and (r.mask & ~d.mask).sum() == 0
    assert (r.mask & cup).sum() / (r.mask | cup).sum() > 0.9      # IoU with the true cup


def test_k3_and_no_ellipse_run():
    d, _ = _two_level()
    assert segment_cup(d, _cfg(kmeans_k=3)).flags == ["fewer_levels_than_k"]   # only 2 grey levels inside the disc
    g = d.roi_channels["green"].copy(); g[d.mask & (np.arange(100)[None, :] < 30)] = 80   # add a 3rd level
    assert segment_cup(_disc(g, d.mask), _cfg(kmeans_k=3)).mask.any()
    r = segment_cup(d, _cfg(use_ellipse=False))
    assert r.ellipse is None and r.mask.any()


def test_degenerate_cases_do_not_crash():
    tiny = np.zeros((100, 100), bool); tiny[50, 50:55] = True
    assert segment_cup(_disc(np.full((100, 100), 99, np.uint8), tiny), _cfg()).flags == ["disc_too_small"]
    disc = ellipse_mask(((50, 50), (60, 60), 0), (100, 100))
    r = segment_cup(_disc(np.full((100, 100), 99, np.uint8), disc), _cfg())     # one grey level only
    assert not r.mask.any() and r.flags == ["fewer_levels_than_k"]
    g = np.full((100, 100), 99, np.uint8); g[50, 50] = 200                       # cup = 1 pixel, removed by opening
    r = segment_cup(_disc(g, disc), _cfg())
    assert isinstance(r.flags, list) and (r.mask & ~disc).sum() == 0


def test_cup_channel_choice_and_own_closing():
    from odoc.cup import cup_channel
    d, _ = _two_level()
    rgb = np.zeros((100, 100, 3), np.uint8); rgb[..., 0] = 200; rgb[..., 1] = 100; rgb[40:60, 40:60, 1] = 30   # dark vessel-like spot in green
    d.roi_rgb = rgb
    d.roi_channels = {"green": d.roi_channels["green"], "red": np.full((100, 100), 7, np.uint8)}
    assert cup_channel(d, _cfg()) is d.roi_channels["green"]                      # default: ready-made green channel
    assert (cup_channel(d, _cfg(channel="red")) == 7).all()                       # ready-made red channel
    own = cup_channel(d, _cfg(channel="green", closing_frac=0.5))                 # closing fills the 20 px dark spot (SE = 30 px)
    assert own.shape == (100, 100) and own.dtype == np.uint8
    assert own[50, 50] == own[20, 20]
    assert segment_cup(d, _cfg(channel="red", closing_frac=0.15)).method == "kmeans"   # runs end to end


def _rg_disc():
    d, cup = _two_level()
    red = np.full((100, 100), 40, np.uint8); red[d.mask] = 100; red[cup] = 230     # cup brightest in red
    green = np.full((100, 100), 40, np.uint8); green[d.mask] = 150; green[cup] = 170
    rgb = np.zeros((100, 100, 3), np.uint8); rgb[..., 0], rgb[..., 1] = red, green
    d.roi_rgb = rgb
    d.roi_channels = {"red": red, "green": green}
    return d, cup


def _cfg_rg(**kw):
    return with_overrides(load_config(), {"cup.method": "kmeans_rg", "cup.closing_frac": None,
                                          **{f"cup.{k}": v for k, v in kw.items()}})


def test_kmeans_rg_finds_known_cup():
    assert "kmeans_rg" in METHODS
    d, cup = _rg_disc()
    r = segment_cup(d, _cfg_rg())
    assert r.flags == [] and (r.mask & ~d.mask).sum() == 0
    assert (r.mask & cup).sum() / (r.mask | cup).sum() > 0.9
    r2 = segment_cup(d, _cfg_rg(closing_frac=0.05, use_ellipse=False))              # cup stage builds both channels itself
    assert r2.ellipse is None and r2.mask.any()


def test_kmeans_rg_degenerate_cases_do_not_crash():
    d, _ = _rg_disc()
    tiny = np.zeros((100, 100), bool); tiny[50, 50:55] = True
    d.mask = tiny
    assert segment_cup(d, _cfg_rg()).flags == ["disc_too_small"]
    d, _ = _rg_disc()
    d.roi_channels = {"red": np.full((100, 100), 99, np.uint8), "green": np.full((100, 100), 99, np.uint8)}   # flat channels
    r = segment_cup(d, _cfg_rg())
    assert not r.mask.any() and "fewer_levels_than_k" in r.flags and "flat_channel" in r.flags
    d, _ = _rg_disc()
    d.roi_channels["red"] = d.roi_channels["red"].copy(); d.roi_channels["red"][50, 50] = 255   # one bright pixel: opening removes it
    r = segment_cup(d, _cfg_rg(kmeans_k=3))
    assert isinstance(r.flags, list) and (r.mask & ~d.mask).sum() == 0


def test_otsu_ellipse_switch_and_no_closing():
    from odoc.cup import cup_channel
    d, _ = _two_level()
    base = with_overrides(load_config(), {"cup.channel": "green", "cup.closing_frac": None})
    assert segment_cup(d, base).ellipse is not None                                # default behaviour: ellipse on
    r = segment_cup(d, with_overrides(base, {"cup.use_ellipse": False}))
    assert r.ellipse is None and r.mask.any()
    d.roi_rgb = np.zeros((100, 100, 3), np.uint8); d.roi_rgb[..., 1] = 120; d.roi_rgb[45:55, 45:55, 1] = 10
    raw = cup_channel(d, with_overrides(base, {"cup.closing_frac": 0.0}))
    closed = cup_channel(d, with_overrides(base, {"cup.closing_frac": 0.3}))
    assert raw[50, 50] < raw[10, 10] and closed[50, 50] == closed[10, 10]           # 0 = dark spot kept, 0.3 = filled


def test_frozen_defaults_and_default_path():
    c = load_config()["cup"]
    assert (c["method"], c["channel"], c["closing_frac"], c["use_ellipse"], c["open_diameter_frac"]) == ("otsu", "red", 0.05, True, 0.08)
    d, cup = _rg_disc()                                  # raw ROI colours: cup bright in red
    r = segment_cup(d, load_config())                    # default path: own red channel with closing 0.05
    assert r.method == "otsu" and r.ellipse is not None and (r.mask & ~d.mask).sum() == 0
    assert (r.mask & cup).sum() / (r.mask | cup).sum() > 0.9
