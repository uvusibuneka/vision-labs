"""Ошибки модели SmallCNN на train-сплите ПОД АУГМЕНТАЦИЯМИ (условия как в train).

На val-сплите у лучшего чекпоинта ошибок нет (val_acc = 1.0), поэтому примеры
ошибок для отчёта берём с train-сплита: каждая картинка проходит train-трансформы
(поворот, джиттер, флип) с фиксированным зерном — модель решает те же задачи,
что и в обучении; на «чистых» val-картинка против неё не ошибается.

Запуск:  uv run python -m lab3.train_errors
Артефакты: figures/train_errors.png, results/lab3/train_errors.json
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
from torch.utils.data import DataLoader

from lab3.common import FingerImages, dataset_root, set_seed
from lab3.model import load_best_model
from lab3.train import TRAIN_TF, Config, build_manifest

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results" / "lab3"

set_seed(42)  # воспроизводимые аугментации, как в train-эпохе


def main() -> None:
    cfg = Config()
    root = dataset_root()
    model = load_best_model(ROOT / "best.pt", device="cpu")
    model.eval()

    data = build_manifest(root, cfg)
    ds = FingerImages(data["train"], root, transform=TRAIN_TF)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=2)

    wrong: list[tuple[int, int, int, np.ndarray]] = []  # (idx, true, pred, probs)
    ptr = 0
    with torch.no_grad():
        for imgs, labels in loader:
            logits = model(imgs)
            preds = logits.argmax(1).numpy()
            probs = F.softmax(logits, dim=1).numpy()
            for k in range(len(preds)):
                if preds[k] != int(labels[k]):
                    wrong.append((ptr + k, int(labels[k]), int(preds[k]), probs[k]))
            ptr += len(preds)
    print(f"[train-errors] аугментированных картинок: {len(ds)}, ошибок: {len(wrong)}")

    shown = wrong[:8]
    rows = []
    if shown:
        cols = 4
        nrows = (len(shown) + cols - 1) // cols
        fig, axes = plt.subplots(nrows, cols, figsize=(2.8 * cols, 3.0 * nrows))
        axes = np.atleast_2d(axes)
        for k, (idx, y, p, probs) in enumerate(shown):
            ax = axes[k // cols, k % cols]
            raw = Image.open(root / "train" / ds.paths[idx]).convert("L")
            ax.imshow(np.asarray(raw), cmap="gray")
            conf = float(np.max(probs))
            ax.set_title(f"true={y} -> pred={p}  (conf={conf:.2f})", fontsize=9)
            ax.axis("off")
            rows.append({"file": ds.paths[idx], "true": y, "pred": p, "conf": round(conf, 3)})
        for empty in range(len(shown), nrows * cols):
            axes[empty // cols, empty % cols].axis("off")
        fig.suptitle("Ошибки лучшей модели на train-сплите под train-аугментациями", fontsize=11)
        fig.tight_layout()
        FIG_DIR.mkdir(exist_ok=True)
        fig.savefig(FIG_DIR / "train_errors.png", dpi=140)
        plt.close(fig)

    RES_DIR.mkdir(parents=True, exist_ok=True)
    (RES_DIR / "train_errors.json").write_text(
        json.dumps({"n_total": len(ds), "n_errors": len(wrong), "examples": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"[saved] figures/train_errors.png ({len(rows)} шт), results/lab3/train_errors.json")


if __name__ == "__main__":
    main()
