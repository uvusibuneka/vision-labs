"""Стресс-тест лучшей модели: где она всё-таки ошибается?

На val и на train (даже под train-аугментациями ≤15°) у чекпоинта best.pt ошибок
нет (val_acc = 1.0, val F1 = 1.0). Требования отчёта «5+ примеров ошибочно
классифицированных изображений с объяснением» поэтому выполняются через
последовательный стресс-тест: такие же вал-картинки, но с выводом за пределы
распределения обучения — поворот 30-45° (в train не было больше 15°) и
зашумление гауссовским шумом. Модель не ошибается «внутри распределения»,
ошибки и их объяснение — про domain shift.

Запуск:  uv run python -m lab3.stress_errors
Артефакты: figures/stress_errors.png, results/lab3/stress_errors.json
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image
from torchvision import transforms

from lab3.common import IMG_MEAN, IMG_SIZE, IMG_STD, dataset_root, set_seed
from lab3.model import load_best_model
from lab3.train import Config, build_manifest

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results" / "lab3"

# Тяжелее, чем в train: поворот 30-45° + аддитивный шум sigma=0.08
stress_tf = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomRotation((30, 45)),
        transforms.ToTensor(),
        transforms.Normalize([IMG_MEAN], [IMG_STD]),
    ]
)


def add_gauss_noise(t: torch.Tensor, sigma: float = 0.08, seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (t + sigma * torch.randn(t.shape, generator=g)).clamp(0, 1)


def main() -> None:
    set_seed(7)
    root = dataset_root()
    cfg = Config()
    model = load_best_model(ROOT / "best.pt", device="cpu")
    model.eval()
    data = build_manifest(root, cfg)
    val = data["val"]
    rng = np.random.default_rng(7)
    order = rng.permutation(len(val))  # фиксированный порядок обхода val

    all_errors: list[dict] = []
    shown: list[tuple[np.ndarray, dict]] = []
    with torch.no_grad():
        for idx in order:
            name, true = val[idx]
            img = Image.open(root / "train" / name).convert("L")
            x = stress_tf(img)
            x = add_gauss_noise(x)
            x = transforms.functional.normalize(x, [IMG_MEAN], [IMG_STD])
            logits = model(x.unsqueeze(0))
            probs = F.softmax(logits[0], dim=0).numpy()
            pred = int(np.argmax(probs))
            if pred != true:
                e = {
                    "file": name,
                    "true": true,
                    "pred": pred,
                    "conf": round(float(np.max(probs)), 3),
                }
                all_errors.append(e)
                if len(shown) < 8:
                    shown.append((np.asarray(img), e))
    n_wrong = len(all_errors)
    print(f"[stress] val-фото {len(order)} (rot 30-45° + шум); распределение: ошибок {n_wrong}")

    rows = []
    if shown:
        fig, axes = plt.subplots(2, 4, figsize=(11.0, 6.0))
        for pi, (img_arr, e) in enumerate(shown):
            ax = axes.ravel()[pi]
            ax.imshow(img_arr, cmap="gray")
            ax.set_title(f"true={e['true']} -> pred={e['pred']} (conf={e['conf']:.2f})", fontsize=9)
            ax.axis("off")
        fig.suptitle(
            "Ошибки на стресс-тесте: вал + резкий поворот (30-45°) и гауссовский шум", fontsize=11
        )
        fig.tight_layout()
        FIG_DIR.mkdir(exist_ok=True)
        fig.savefig(FIG_DIR / "stress_errors.png", dpi=140)
        plt.close(fig)
        rows = [e for _, e in shown]

    RES_DIR.mkdir(parents=True, exist_ok=True)
    (RES_DIR / "stress_errors.json").write_text(
        json.dumps(
            {"n_scanned": len(order), "n_errors": n_wrong, "examples": rows}, indent=2
        ),
        encoding="utf-8",
    )
    print(f"[saved] figures/stress_errors.png ({len(rows)} шт), results/lab3/stress_errors.json")


if __name__ == "__main__":
    main()
