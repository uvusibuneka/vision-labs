"""Искусственное ухудшение HR-изображения для генерации LR-входа."""

from __future__ import annotations

import cv2
import numpy as np

MODES = ("bicubic", "unknown", "realesrgan")


def degrade(image: np.ndarray, mode: str, scale: int = 4, seed: int = 0) -> np.ndarray:
    if mode == "bicubic":
        return _bicubic(image, scale)
    if mode == "unknown":
        return _unknown(image, scale, seed)
    if mode == "realesrgan":
        return _second_order(image, scale, seed)
    raise ValueError(f"unknown degradation {mode!r}; expected one of {MODES}")


def _bicubic(image: np.ndarray, scale: int) -> np.ndarray:
    height, width = image.shape[:2]
    return cv2.resize(
        image,
        (width // scale, height // scale),
        interpolation=cv2.INTER_CUBIC,
    )


def _unknown(image: np.ndarray, scale: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    radius = int(rng.choice([1, 2, 3]))
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=float(radius))
    height, width = blurred.shape[:2]
    small = cv2.resize(
        blurred,
        (width // scale, height // scale),
        interpolation=cv2.INTER_AREA,
    )
    noise = rng.normal(0.0, float(rng.uniform(2.0, 7.0)), small.shape)
    noisy = np.clip(small.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return _jpeg(noisy, int(rng.integers(55, 90)))


def _second_order(image: np.ndarray, scale: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    current = image
    for _ in range(int(np.log2(scale))):
        radius = float(rng.uniform(0.6, 2.2))
        current = cv2.GaussianBlur(current, (0, 0), sigmaX=radius)
        height, width = current.shape[:2]
        current = cv2.resize(
            current,
            (width // 2, height // 2),
            interpolation=cv2.INTER_AREA,
        )
        noise = rng.normal(0.0, float(rng.uniform(1.5, 5.0)), current.shape)
        current = np.clip(current.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        current = _jpeg(current, int(rng.integers(50, 85)))
    return current


def _jpeg(image: np.ndarray, quality: int) -> np.ndarray:
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return image
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)
