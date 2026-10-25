"""SmallCNN для ЛР3: 4 свёрточных блока [Conv3x3 -> BatchNorm -> ReLU -> MaxPool],
затем Flatten -> FC(2048->128) -> Dropout(0.3) -> FC(128->6).

Вход: 1x64x64 (grayscale). Для инференса — predict().
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812 — общепринятая конвенция PyTorch
from PIL import Image
from torchvision import transforms

from lab3.common import CLASS_NAMES, IMG_MEAN, IMG_SIZE, IMG_STD


class SmallCNN(nn.Module):
    """Число параметров ~0.40M (см. README, layer by layer)."""

    def __init__(self, num_classes: int = 6):
        super().__init__()
        self.features = nn.Sequential(
            # блок 1: 1 -> 16, 64x64 -> 32x32
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # блок 2: 16 -> 32, 32x32 -> 16x16
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # блок 3: 32 -> 64, 16x16 -> 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # блок 4: 64 -> 128, 8x8 -> 4x4
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


# Трансформы инференса: только Resize + Normalize (аугментации запрещены).
inference_transform = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([IMG_MEAN], [IMG_STD]),
    ]
)


def predict(
    path: str | Image.Image,
    model: nn.Module | None = None,
    weights_path: str | None = None,
):
    """Инференс одного изображения: predict(path) -> (pred_class, probs).

    Модель не знает имён файлов — только пиксели.
    Если model не передан, загружается best.pt из репозитория.
    """
    if model is None:
        default = Path(__file__).resolve().parents[2] / "best.pt"
        model = load_best_model(weights_path if weights_path else str(default))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        if isinstance(path, Image.Image):
            img = path.convert("L")
        else:
            img = Image.open(path).convert("L")
        x = inference_transform(img).unsqueeze(0)
        logits = model(x)[0]
        probs = F.softmax(logits, dim=0).cpu().numpy()
    if was_training:
        model.train()
    pred = int(np.argmax(probs))
    return CLASS_NAMES[pred], probs


def load_best_model(weights_path, num_classes: int = 6, device=None):
    """Загружает SmallCNN из чекпоинта best.pt."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    model = SmallCNN(num_classes=num_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    return model
