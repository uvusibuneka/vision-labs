"""Бинарные маски 0/1: где SUPIR разрешено менять изображение."""

from __future__ import annotations

import numpy as np

MODES = ("full", "zero", "combined")


def make_mask(mode: str, height: int, width: int) -> np.ndarray:
    if mode == "full":
        return np.ones((height, width), np.float32)
    if mode == "zero":
        return np.zeros((height, width), np.float32)
    if mode == "combined":
        mask = np.zeros((height, width), np.float32)
        y0, y1 = round(0.12 * height), round(0.88 * height)
        x0, x1 = round(0.08 * width), round(0.62 * width)
        mask[y0:y1, x0:x1] = 1.0
        yy, xx = np.ogrid[:height, :width]
        cy, cx = round(0.45 * height), round(0.82 * width)
        radius = round(0.16 * min(height, width))
        mask[(yy - cy) ** 2 + (xx - cx) ** 2 <= radius**2] = 1.0
        return mask
    raise ValueError(f"unknown mask mode {mode!r}; expected one of {MODES}")


def coverage(mask: np.ndarray) -> float:
    return float(np.count_nonzero(mask) / mask.size)
