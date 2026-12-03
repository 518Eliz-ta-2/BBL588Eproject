"""Glue: runs stages 1-6 on one image."""
from __future__ import annotations  # allows modern type-hint syntax

import time           # perf_counter: measure how long each stage takes

import numpy as np    # arrays

from .cup import segment_cup                     # stage 5
from .disc import disc_from_mask, segment_disc   # stages 3-4 (and the oracle disc)
from .localize import localize                   # stage 2
from .measure import vcdr                        # stage 6
from .preprocess import preprocess               # stage 1
from .types import PipelineOutput                # output container


def run_image(rgb: np.ndarray, cfg: dict, gt_disc: np.ndarray | None = None) -> PipelineOutput:
    """Run the whole pipeline on one RGB image and time every stage."""
    t = {}                                           # stage name -> seconds
    t0 = time.perf_counter()                         # start time
    pre = preprocess(rgb, cfg)                       # stage 1
    t["t_preprocess"] = time.perf_counter() - t0

    t1 = time.perf_counter()
    if cfg["pipeline"]["disc_source"] == "gt":       # "oracle" mode: use the GT disc (tests the cup alone)
        if gt_disc is None:
            raise ValueError("disc_source=gt needs the ground-truth disc mask")
        disc = disc_from_mask(pre, gt_disc, cfg)
        t["t_localize"] = t["t_disc"] = 0.0          # oracle disc: stages 2-4 are skipped
    else:                                            # normal mode: our own disc
        loc = localize(pre, cfg)                     # stage 2
        t["t_localize"] = time.perf_counter() - t1
        t2 = time.perf_counter()
        disc = segment_disc(pre, loc, cfg)           # stages 3-4
        disc.debug.update({f"loc_{k}": v for k, v in loc.debug.items()})   # keep stage-2 maps for the panels
        t["t_disc"] = time.perf_counter() - t2
    disc.debug.update({f"pre_{k}": v for k, v in pre.debug.items()})       # keep stage-1 images for the panels

    t3 = time.perf_counter()
    cup = segment_cup(disc, cfg)                     # stage 5
    t["t_cup"] = time.perf_counter() - t3

    disc_full = disc.to_full(disc.mask)              # disc mask at original resolution (same grid as the GT)
    cup_full = disc.to_full(cup.mask) & disc_full    # cup at original resolution, forced inside the disc
    t["t_total"] = time.perf_counter() - t0
    return PipelineOutput(disc=disc, cup=cup, disc_full=disc_full, cup_full=cup_full,
                          vcdr=vcdr(cup_full, disc_full), timings=t)        # stage 6: vCDR
