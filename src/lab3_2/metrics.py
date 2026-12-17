"""Метрики качества: PSNR и перцептивные LPIPS / CLIP-IQA."""

from __future__ import annotations

import numpy as np


def psnr(reference: np.ndarray, image: np.ndarray, mask: np.ndarray | None = None) -> float:
    """PSNR (dB); при заданной ``mask`` — только по пикселям внутри маски."""
    diff = (reference.astype(np.float64) - image.astype(np.float64)) ** 2
    if mask is not None:
        selected = mask.astype(bool)
        if not selected.any():
            return float("nan")
        diff = diff[selected]
    mse = float(diff.mean())
    return float("inf") if mse == 0.0 else float(10.0 * np.log10(255.0**2 / mse))


class PerceptualMetrics:
    """LPIPS и CLIP-IQA через pyiqa; обёртка над одним тензором изображения."""

    def __init__(self, device: str = "cuda") -> None:
        import pyiqa

        self._lpips = pyiqa.create_metric("lpips", device=device)
        self._clipiqa = pyiqa.create_metric("clipiqa", device=device)
        self._device = device

    def __call__(self, reference: np.ndarray, image: np.ndarray) -> dict[str, float]:
        import torch

        ref = _to_tensor(reference, self._device)
        img = _to_tensor(image, self._device)
        with torch.no_grad():
            return {
                "lpips": float(self._lpips(ref, img).item()),
                "clipiqa": float(self._clipiqa(img).item()),
            }


def _to_tensor(image: np.ndarray, device: str):
    import torch

    tensor = torch.from_numpy(np.ascontiguousarray(image)).float() / 255.0
    return tensor.permute(2, 0, 1).unsqueeze(0).to(device)
