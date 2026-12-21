"""Пересборка сравнительных листов lab3_2 из готовых PNG с читаемыми подписями.

GPU не нужен: берёт images/ + masks/ из results/lab3_2, применяет новый _label
и перерисовывает docs/lab3_2/*_process.jpg и *_sheet.jpg.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lab3_2.degrade import MODES as DEGRADATIONS  # noqa: E402
from lab3_2.degrade import degrade  # noqa: E402
from lab3_2.masks import MODES as MASK_MODES  # noqa: E402
from lab3_2.run import _label, _save_sheet  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
IMAGES = REPO / "results/lab3_2/images"
MASKS = REPO / "results/lab3_2/masks"
DOCS = REPO / "docs/lab3_2"
METRICS = json.loads((REPO / "results/lab3_2/metrics.json").read_text(encoding="utf-8"))

NAMES = ["0801", "0802", "0803", "0804", "0805", "0806"]
HR = REPO / "data/lab3_2/hr_used"
SEED = 1234
SCALE = 4


def load_hr(name: str) -> np.ndarray:
    """Тот же preprocess, что и в run._load_images: центральный квадрат -> 768x768."""
    path = HR / f"{name}.png"
    image = np.asarray(Image.open(path).convert("RGB"))
    height, width = image.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    image = image[top : top + side, left : left + side]
    return cv2.resize(image, (768, 768), interpolation=cv2.INTER_AREA)


def main() -> None:
    image_sheets: dict[str, list[list[np.ndarray]]] = {name: [] for name in NAMES}
    sheets: dict[str, list[list[np.ndarray]]] = {mode: [] for mode in DEGRADATIONS}

    for image_index, name in enumerate(NAMES):
        high = load_hr(name)
        rows = image_sheets[name]
        for degradation in DEGRADATIONS:
            low = degrade(high, degradation, SCALE, SEED + image_index)
            base = np.asarray(
                Image.fromarray(low).resize(
                    (high.shape[1], high.shape[0]), Image.Resampling.BICUBIC
                )
            )
            image_row = [
                _label(high, "HR эталон"),
                _label(base, "bicubic вход (испорченное)"),
            ]
            sheet_row = [_label(base, f"{degradation}: bicubic")]
            for mask_mode in MASK_MODES:
                mask_path = MASKS / f"{name}_{mask_mode}.png"
                mask = np.asarray(Image.open(mask_path).convert("L")) > 127
                pred_path = IMAGES / f"{name}_{degradation}_{mask_mode}.png"
                prediction = np.asarray(Image.open(pred_path).convert("RGB"))
                mask_img = (mask.astype(np.uint8) * 255)[:, :, None].repeat(3, axis=2)
                image_row.extend([
                    _label(mask_img, f"маска {mask_mode}"),
                    _label(prediction, f"результат {mask_mode}"),
                ])
                sheet_row.append(_label(prediction, f"{degradation}: {mask_mode}"))
            image_row.append(_label(high, "HR эталон"))
            sheet_row.append(_label(high, "эталон"))
            rows.append(image_row)
            sheets[degradation].append(sheet_row)

    for name, rows in image_sheets.items():
        _save_sheet(rows, DOCS / f"{name}_process.jpg", tile=320)
        print(f"saved {name}_process.jpg")
    for degradation, rows in sheets.items():
        _save_sheet(rows, DOCS / f"{degradation}_sheet.jpg", tile=320)
        print(f"saved {degradation}_sheet.jpg")


if __name__ == "__main__":
    main()