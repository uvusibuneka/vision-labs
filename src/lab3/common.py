"""Общие утилиты ЛР3: датасет, разметка, фиксирование зерна."""

from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import kagglehub
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

SEED = 42
CLASSES = list(range(6))  # 0..5 — число поднятых пальцев
CLASS_NAMES = [str(c) for c in CLASSES]

# Нормализация: посчитано по выборке 1000 train-изображений, resize 64x64 (см. README).
IMG_MEAN = 0.2507
IMG_STD = 0.1554

IMG_SIZE = 64


@dataclass(frozen=True)
class Config:
    """Конфигурация эксперимента. Любое изменение = новый эксперимент в README."""

    img_size: int = IMG_SIZE
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 25
    early_stop_patience: int = 5  # по val_loss
    val_fraction: float = 0.10
    seed: int = SEED


def set_seed(seed: int = SEED) -> None:
    """Фиксирует зерно во всех источниках случайности."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dataset_root() -> Path:
    """Корень датасета koryakinp/fingers (автозагрузка через kagglehub)."""
    path = Path(kagglehub.dataset_download("koryakinp/fingers"))
    # В пакете версии 2 корневые train/ и test/ дублируются внутри fingers/.
    train_dir = path / "train"
    if train_dir.is_dir():
        return path
    nested = path / "fingers"
    if (nested / "train").is_dir():
        return nested
    raise FileNotFoundError(f"не найден train/ внутри {path}")


def parse_label(filename: str) -> int:
    """Класс (0..5) из имени файла <uuid>_<0-5><L|R>.png."""
    tail = Path(filename).stem.rsplit("_", 1)[-1]
    label = tail[0]
    if label not in "012345":
        raise ValueError(f"не смог разобрать класс из имени {filename!r}")
    return int(label)


class FingerImages(Dataset):
    """Изображения из CSV-манифеста (filename,label,split)."""

    def __init__(self, manifest_rows: list[tuple[str, int]], root: Path, transform=None):
        self.root = Path(root)
        self.paths = [name for name, _ in manifest_rows]
        self.labels = [lbl for _, lbl in manifest_rows]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def class_counts(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for lbl in self.labels:
            counts[lbl] = counts.get(lbl, 0) + 1
        return counts

    def __getitem__(self, idx: int):
        img = Image.open(self.root / "train" / self.paths[idx]).convert("L")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


def sha256(path: Path) -> str:
    """Хэш файла — для метаданных чекпоинта."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def config_dict(cfg: Config) -> dict:
    return asdict(cfg)
