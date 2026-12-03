"""Synthetic fundus-like images with known disc/cup, ONLY for unit tests and debugging the code.
Never report results on these images as performance results."""
from __future__ import annotations  # allows modern type-hint syntax

import cv2            # OpenCV drawing
import numpy as np    # arrays / random numbers


def synthetic_fundus(h=972, w=1448, disc_center=(820, 470), disc_axes=(105, 115), cup_axes=(45, 55),
                     n_vessels=6, seed=0):
    """Fake fundus image + its exact disc and cup masks (so tests know the right answer)."""
    rng = np.random.default_rng(seed)                    # fixed seed -> same image every time
    img = np.zeros((h, w, 3), np.float32)                # empty image
    fov = np.zeros((h, w), np.uint8)
    cv2.circle(fov, (w // 2, h // 2), int(0.47 * w), 1, -1)   # circular field of view
    yy, xx = np.mgrid[0:h, 0:w]                          # pixel coordinates
    shading = 1.0 - 0.35 * (np.hypot(xx - w / 2, yy - h / 2) / (0.47 * w)) ** 2      # vignetting
    for c, v in enumerate((150, 70, 35)):                # reddish retina colour (R, G, B)
        img[..., c] = v * shading
    disc = np.zeros((h, w), np.uint8)
    cv2.ellipse(disc, disc_center, disc_axes, 0, 0, 360, 1, -1)   # true disc (filled ellipse)
    cup = np.zeros((h, w), np.uint8)
    cv2.ellipse(cup, disc_center, cup_axes, 0, 0, 360, 1, -1)     # true cup (smaller, same centre)
    soft_disc = cv2.GaussianBlur(disc.astype(np.float32), (0, 0), 4)   # soft edges like a real image
    soft_cup = cv2.GaussianBlur(cup.astype(np.float32), (0, 0), 6)
    img += soft_disc[..., None] * np.array([90, 90, 70], np.float32)   # disc is brighter
    img += soft_cup[..., None] * np.array([15, 50, 50], np.float32)    # cup is brighter still (mainly green)
    vessels = np.zeros((h, w), np.uint8)
    cx, cy = disc_center
    for k in range(n_vessels):                           # straight dark "vessels" leaving the disc
        ang = rng.uniform(0, 2 * np.pi)                  # random direction
        end = (int(cx + 600 * np.cos(ang)), int(cy + 600 * np.sin(ang)))
        cv2.line(vessels, (cx, cy), end, 1, int(rng.integers(6, 11)))  # 6-10 px wide
    img[vessels > 0] *= 0.55                             # vessels are darker
    img += rng.normal(0, 4, img.shape)                   # camera noise
    img[fov == 0] = 0                                    # black border outside the FOV
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img, disc.astype(bool), cup.astype(bool)
