"""Обучение SmallCNN для ЛР3-1 (fingers / koryakinp).

Пайплайн: kagglehub -> манифест 90/10 stratefied (seed=42) -> DataLoader'ы ->
SmallCNN + AdamW + CrossEntropy -> EarlyStopping(patience=5 по val_loss) ->
chekpoint best.pt по val_accuracy -> метрики/графики в figures/ и results/lab3/.

Запуск:
    uv run python -m lab3.train
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision import transforms

from lab3.common import (
    CLASS_NAMES,
    CLASSES,
    Config,
    FingerImages,
    config_dict,
    dataset_root,
    parse_label,
    set_seed,
    sha256,
)
from lab3.model import SmallCNN

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results" / "lab3"
DATA_DIR = ROOT / "data" / "lab3"
BEST_PT = ROOT / "best.pt"

TRAIN_TF = transforms.Compose(
    [
        transforms.Resize((Config.img_size, Config.img_size)),
        transforms.RandomRotation(15),  # случайный поворот <= 15°
        transforms.ColorJitter(brightness=0.2, contrast=0.2),  # лёгкий цветовой джиттер
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.2507], [0.1554]),
    ]
)
EVAL_TF = transforms.Compose(
    [
        transforms.Resize((Config.img_size, Config.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.2507], [0.1554]),
    ]
)


def build_manifest(root: Path, cfg: Config) -> dict[str, list]:
    """Стратифицированное разбиение 90/10 по классам, seed=42. Пишет CSV-манифест."""
    train_dir = root / "train"
    files = sorted(p.name for p in train_dir.glob("*.png"))
    labels = [parse_label(f) for f in files]
    rng = np.random.default_rng(cfg.seed)

    train_idx, val_idx = [], []
    for cls in CLASSES:
        idx = np.array([i for i, y in enumerate(labels) if y == cls])
        order = rng.permutation(len(idx))
        n_val = int(np.floor(cfg.val_fraction * len(idx)))  # floor: портит минимум
        val_idx_idx = idx[order[:n_val]]
        train_idx_idx = idx[order[n_val:]]
        val_idx += val_idx_idx.tolist()
        train_idx += train_idx_idx.tolist()

    data = {
        "train": [(files[i], labels[i]) for i in train_idx],
        "val": [(files[i], labels[i]) for i in val_idx],
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / "splits.csv", "w", encoding="utf-8") as f:
        f.write("filename,label,split\n")
        for name, split in (("train", "train"), ("val", "val")):
            for fname, lbl in data[name]:
                f.write(f"{fname},{lbl},{split}\n")
    print("[manifest] splits.csv записан")
    for split, rows in data.items():
        counts = np.bincount([lbl for _, lbl in rows], minlength=6)
        print(f"[manifest] {split}: {len(rows)} изображений, по классам: {counts.tolist()}")
    return data


def train_epoch(model, loader, crit, opt, device) -> tuple[float, float]:
    """Одна эпоха по train; возвращает (loss, accuracy)."""
    model.train()
    total, correct, sum_loss = 0, 0, 0.0
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = torch.as_tensor(labels, dtype=torch.long).to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        logits = model(imgs)
        loss = crit(logits, labels)
        loss.backward()
        opt.step()
        sum_loss += loss.item() * imgs.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        total += imgs.size(0)
    return sum_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, crit, device):
    """Оценка на val; возвращает (loss, accuracy, macro_f1, logits, labels)."""
    model.eval()
    total, sum_loss = 0, 0.0
    all_logits, all_labels = [], []
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = torch.as_tensor(labels, dtype=torch.long).to(device, non_blocking=True)
        logits = model(imgs)
        loss = crit(logits, labels)
        sum_loss += loss.item() * imgs.size(0)
        total += imgs.size(0)
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())
    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    preds = logits.argmax(1).numpy()
    labels = labels.numpy()
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro")
    return sum_loss / total, acc, f1, preds, labels


def save_training_curves(history: list[dict], path: Path, best_epoch: int) -> None:
    """Кривые loss и accuracy (train/val на одном графике)."""
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, [h["train_loss"] for h in history], "-o", label="train_loss", ms=3)
    ax1.plot(epochs, [h["val_loss"] for h in history], "-s", label="val_loss", ms=3)
    ax1.axvline(best_epoch, color="gray", ls="--", lw=1, label=f"best_epoch={best_epoch}")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax1.set_title("Loss (train/val)")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.plot(epochs, [h["train_acc"] for h in history], "-o", label="train_acc", ms=3)
    ax2.plot(epochs, [h["val_acc"] for h in history], "-s", label="val_acc", ms=3)
    ax2.axvline(best_epoch, color="gray", ls="--", lw=1)
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("accuracy")
    ax2.set_title("Accuracy (train/val)")
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, path: Path, title: str) -> None:
    """Confusion matrix с подписями классов 0..5."""
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if norm[i, j] > 0.5 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=8)
    ax.set_xticks(range(6), CLASS_NAMES)
    ax.set_yticks(range(6), CLASS_NAMES)
    ax.set_xlabel("pred")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="доля от true")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_val_errors(
    root: Path,
    val_rows: list,
    preds: np.ndarray,
    labels: np.ndarray,
    path: Path,
    max_shown: int = 10,
) -> list[str]:
    """Грид примеров ошибок val с подписями true/pred; возвращает имена файлов."""
    from PIL import Image

    wrong = [i for i in range(len(labels)) if preds[i] != labels[i]]
    print(f"[val] ошибок на val: {len(wrong)} из {len(labels)}")
    shown = wrong[:max_shown]
    if shown:
        cols = 5
        rows_n = (len(shown) + cols - 1) // cols
        fig, axes = plt.subplots(rows_n, cols, figsize=(2.2 * cols, 2.5 * rows_n))
        axes = axes.reshape(rows_n, cols) if rows_n > 1 else axes.reshape(1, cols)
        for k, i in enumerate(shown):
            ax = axes[k // cols, k % cols]
            img = Image.open(root / "train" / val_rows[i][0]).convert("L")
            ax.imshow(np.asarray(img), cmap="gray")
            ax.set_title(f"true {labels[i]} → pred {preds[i]}", fontsize=9)
            ax.axis("off")
        for k in range(len(shown), rows_n * cols):
            axes[k // cols, k % cols].axis("off")
        fig.suptitle("Ошибочно классифицированные val-изображения", fontsize=11)
        fig.tight_layout()
        fig.savefig(path, dpi=140)
        plt.close(fig)
    return [val_rows[i][0] for i in wrong[:12]]


def main() -> None:
    cfg = Config()
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(os.cpu_count() or 4)
    print(f"[env] device={device.type}, torch threads={torch.get_num_threads()}")

    root = dataset_root()
    print(f"[data] датасет: {root}")
    data = build_manifest(root, cfg)

    train_ds = FingerImages(data["train"], root, transform=TRAIN_TF)
    val_ds = FingerImages(data["val"], root, transform=EVAL_TF)
    g = torch.Generator().manual_seed(cfg.seed)  # детерминированный шафл
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=4,
        generator=g,
        pin_memory=(device.type == "cuda"),
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        persistent_workers=True,
    )

    model = SmallCNN(num_classes=len(CLASSES)).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] SmallCNN: {n_params} обучаемых параметров")
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    history: list[dict] = []
    best = {"val_acc": -1.0, "val_f1": -1.0, "val_loss": float("inf"), "epoch": -1}
    best_state = None
    bad_epochs = 0
    t0 = time.time()

    for epoch in range(1, cfg.max_epochs + 1):
        t_ep = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, crit, opt, device)
        val_loss, val_acc, val_f1, val_preds, val_labels = evaluate(model, val_loader, crit, device)
        gap = train_acc - val_acc
        rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_acc": round(val_acc, 4),
            "val_f1": round(val_f1, 4),
            "gap": round(gap, 4),
            "sec": round(time.time() - t_ep, 1),
        }
        history.append(rec)
        print(
            f"[epoch {epoch:2d}/{cfg.max_epochs}] train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} train_acc={train_acc:.4f} val_acc={val_acc:.4f} "
            f"val_f1={val_f1:.4f} gap={gap:.4f} ({rec['sec']}s)"
        )
        improved = val_acc > best["val_acc"] or (
            val_acc == best["val_acc"] and val_loss < best["val_loss"]
        )
        if improved:
            bad_epochs = 0
            best = {"val_acc": val_acc, "val_f1": val_f1, "val_loss": val_loss, "epoch": epoch}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_pred = (val_preds, val_labels)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.early_stop_patience:
                # спасаем кривые и историю перед выходом
                history[-1]["early_stop"] = True
                print(f"[early stop] val_loss не улучшался {cfg.early_stop_patience} эпох подряд")
                break

    print(f"[done] обучение заняло {(time.time() - t0) / 60:.1f} мин")

    # --- чекпоинт лучшей эпохи по val_accuracy ---
    model.load_state_dict(best_state)
    model.eval()
    meta = {
        "arch": "SmallCNN(1->16->32->64->128, FC: 2048->128->6)",
        "params": n_params,
        "classes": CLASS_NAMES,
        "config": config_dict(cfg),
        "seed": cfg.seed,
        "checkpoint_epoch": best["epoch"],
        "val_metrics": {
            "accuracy": best["val_acc"],
            "macro_f1": best["val_f1"],
            "loss": round(best["val_loss"], 4),
        },
        "img_size": (cfg.img_size, cfg.img_size),
        "normalize": [0.2507, 0.1554],
        "state_sha256_file": None,  # заполнится ниже
        "date": time.strftime("%Y-%m-%d"),
        "env": {"torch": torch.__version__, "device": device.type},
    }
    ckpt = {"meta": meta, "state_dict": model.state_dict()}
    torch.save(ckpt, BEST_PT)
    meta["state_sha256_file"] = sha256(BEST_PT)
    torch.save(ckpt, BEST_PT)
    print(
        f"[best] эпоха {best['epoch']}: val_acc={best['val_acc']:.4f} "
        f"val_f1={best['val_f1']:.4f} -> {BEST_PT.name}"
    )

    # --- артефакты: история, фигуры, метрики ---
    FIG_DIR.mkdir(exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    save_training_curves(history, FIG_DIR / "training_curves.png", best_epoch=best["epoch"])

    val_preds, val_labels = best_pred
    cm = confusion_matrix(val_labels, val_preds, labels=CLASSES)
    plot_confusion(cm, FIG_DIR / "val_confusion_matrix.png", "Confusion matrix (val, лучшая эпоха)")

    val_rows = list(zip(val_ds.paths, val_ds.labels, strict=False))
    error_files = save_val_errors(root, val_rows, val_preds, val_labels, FIG_DIR / "val_errors.png")

    gap = history[best["epoch"] - 1]["train_acc"] - best["val_acc"]
    metrics = {
        "config": config_dict(cfg),
        "n_params": n_params,
        "best_epoch": best["epoch"],
        "best": {
            "val_acc": best["val_acc"],
            "val_macro_f1": best["val_f1"],
            "train_acc": history[best["epoch"] - 1]["train_acc"],
            "train_val_gap": round(gap, 4),
        },
        "final_epoch": history[-1]["epoch"],
        "early_stop": "early_stop" in history[-1],
        "history": history,
        "val_confusion_matrix": cm.tolist(),
        "class_counts": {"train": train_ds.class_counts(), "val": val_ds.class_counts()},
        "val_error_examples": error_files,
        "checkpoint": {
            "path": "best.pt",
            "sha256": meta["state_sha256_file"],
            "date": meta["date"],
        },
    }
    with open(RES_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=lambda o: int(o))
    (DATA_DIR / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[saved] figures/, {RES_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
