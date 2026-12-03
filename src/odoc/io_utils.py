"""Image I/O that works with non-ASCII Windows paths."""
from __future__ import annotations  # allows modern type-hint syntax

from pathlib import Path

import cv2            # OpenCV: image decoding / encoding
import numpy as np    # arrays


def imread_rgb(path: str | Path) -> np.ndarray:
    """Read a colour image as RGB uint8 (cv2.imread fails on paths with special characters)."""
    data = np.fromfile(str(path), np.uint8)              # read raw file bytes with numpy (works with any path)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)           # decode the bytes into an image (BGR order)
    if img is None:                                      # not an image / corrupt file
        raise IOError(f"cannot read image {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)          # OpenCV uses BGR; we use RGB everywhere


def imread_gray(path: str | Path) -> np.ndarray:
    """Read an image as a single grayscale channel (used for the GT soft maps)."""
    data = np.fromfile(str(path), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"cannot read image {path}")
    return img


def imwrite(path: str | Path, img: np.ndarray) -> None:
    """Write uint8 gray or RGB image."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)       # create the output folder if needed
    if img.dtype == bool:                                # mask -> black/white image
        img = img.astype(np.uint8) * 255
    if img.ndim == 3:                                    # colour: convert back to OpenCV's BGR order
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(path.suffix or ".png", img)   # encode in memory (format from the file extension)
    if not ok:
        raise IOError(f"cannot encode {path}")
    buf.tofile(str(path))                                # write bytes (works with any path)


def read_mask(path: str | Path) -> np.ndarray:
    return imread_gray(path) > 127                       # black/white image -> bool mask
