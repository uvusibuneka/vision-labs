"""Оценка обученной модели на СВОЁМ test-сете (фото реальной руки).

Использование:
    uv run python -m lab3.eval_test                     # каталог test/ + test_labels.csv
    uv run python -m lab3.eval_test --test-dir path     # свой каталог
    uv run python -m lab3.eval_test --demo 5            # + демо predict() с вероятностями

Манифест test_labels.csv: столбцы filename,class.
Если манифест отсутствует, класс берётся из префикса имени файла:
class_0_xxx.jpg -> 0 (префикс читает только этот скрипт; модель видит только пиксели).

Test-сет не используется ни при обучении, ни при выборе гиперпараметров.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from lab3.common import CLASS_NAMES, CLASSES, set_seed
from lab3.model import inference_transform, load_best_model, predict

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results" / "lab3"

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")


def load_labels(test_dir: Path, labels_csv: Path | None) -> tuple[list[Path], list[int]]:
    """Возвращает (пути, метки) из CSV-манифеста или из префикса имён файлов."""
    paths: list[Path] = []
    labels: list[int] = []
    if labels_csv and labels_csv.is_file():
        with open(labels_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                p = test_dir / row["filename"]
                if p.is_file():
                    paths.append(p)
                    labels.append(int(row["class"]))
                else:
                    print(f"[warn] нет файла из манифеста: {p.name}")
        return paths, labels

    # fallback: class_N_<имя>.<ext> в корне каталога и/или N/<имя> в подпапках
    for p in sorted(test_dir.iterdir()):
        stem = p.stem
        if p.suffix.lower() in IMG_EXT and stem.startswith("class_"):
            paths.append(p)
            labels.append(int(stem.split("_")[1]))
        elif p.is_dir() and p.name in CLASS_NAMES:
            for img in sorted(p.glob("*")):
                if img.suffix.lower() in IMG_EXT:
                    paths.append(img)
                    labels.append(CLASS_NAMES.index(p.name))
    return paths, labels


@torch.no_grad()
def evaluate_test(model, device, paths, labels) -> dict:
    y_true, y_pred, probs_all = [], [], []
    for p, y in zip(paths, labels, strict=False):
        img = Image.open(p).convert("L")
        x = inference_transform(img).unsqueeze(0).to(device)
        probs = F.softmax(model(x)[0], dim=0).cpu().numpy()
        y_pred.append(int(np.argmax(probs)))
        y_true.append(y)
        probs_all.append(probs)
    acc = float(accuracy_score(y_true, y_pred))
    f1m = float(f1_score(y_true, y_pred, average="macro"))
    f1_cls = f1_score(y_true, y_pred, average=None, labels=CLASSES).tolist()
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES).tolist()
    return {
        "accuracy": acc,
        "macro_f1": f1m,
        "per_class_f1": f1_cls,
        "confusion_matrix": cm,
        "n": len(paths),
    }


def worst_class_report(cm: np.ndarray) -> str:
    """Имя худшего класса по доле верных ответов + типичная путаница."""
    per_cls_ok = np.diag(cm) / cm.sum(axis=1).clip(min=1)
    worst = int(np.argmin(per_cls_ok))
    errors = int(cm[worst].sum() - cm[worst][worst])
    row = cm[worst].copy()
    row[worst] = -1
    conf_j = int(np.argmax(row))
    return (
        f"худший класс: {CLASS_NAMES[worst]} "
        f"(доля верных {per_cls_ok[worst]:.2f}, ошибок {errors}, "
        f"чаще всего путается с {CLASS_NAMES[conf_j]})"
    )


def plot_test_cm(cm: np.ndarray, path: Path) -> None:
    from lab3.train import plot_confusion  # переиспользуем функцию из train

    plot_confusion(cm, path, "Confusion matrix (СВОЙ test-сет)")


def demo_predict(paths, labels, k: int = 5) -> list[dict]:
    """Демо-инференс predict(path) -> (pred_class, probs)."""
    rows = []
    rng = np.random.default_rng(42)
    for i in rng.permutation(len(paths))[:k]:
        name, probs = predict(paths[i])
        rows.append(
            {
                "file": paths[i].name,
                "true": int(labels[i]),
                "predict": name,
                "probs": {n: round(float(p), 3) for n, p in zip(CLASS_NAMES, probs, strict=False)},
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Оценка SmallCNN на своём test-сете")
    ap.add_argument("--test-dir", default=str(ROOT / "test"), help="каталог с фото руки")
    ap.add_argument(
        "--labels",
        default=str(ROOT / "test_labels.csv"),
        help="манифест CSV filename,class",
    )
    ap.add_argument("--demo", type=int, default=5, help="сколько примеров predict() показать")
    ap.add_argument("--weights", default=str(ROOT / "best.pt"))
    args = ap.parse_args()
    if args.weights is None:
        args.weights = str(ROOT / "best.pt")

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_dir = Path(args.test_dir)
    labels_csv = Path(args.labels)
    paths, labels = load_labels(test_dir, labels_csv if labels_csv.is_file() else None)
    if not paths and labels_csv.is_file():
        # манифест есть, но ни одного файла не найдено (шаблон не заполнен) — fallback на префиксы
        print(
            f"[warn] манифест {labels_csv.name} не содержит ни одного найденного файла —\n"
            "       использую классы из имён файлов (префикс class_N_...) или подпапки"
        )
        paths, labels = load_labels(test_dir, None)
    counts = np.bincount(labels, minlength=6).tolist()
    print(f"[test] изображений: {len(paths)}; распределение по классам: {counts}")
    assert len(paths) >= 50, "test-сет должен содержать >= 50 изображений (требование методички)"
    if min(counts) < 8:
        print("[warn] на какой-то класс < 8 фотографий")

    model = load_best_model(args.weights, num_classes=6, device=device)
    t0 = time.time()
    res = evaluate_test(model, device, paths, labels)
    res["seconds_total"] = round(time.time() - t0, 1)
    res["n_images"] = len(paths)
    res["checkpoint"] = Path(args.weights).name
    res["class_distribution"] = counts

    cm = np.array(res["confusion_matrix"], dtype=int)
    res["worst_class"] = worst_class_report(cm)
    res["demo"] = demo_predict(paths, labels, k=args.demo)

    FIG_DIR.mkdir(exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    plot_test_cm(cm, FIG_DIR / "test_confusion_matrix.png")

    print(
        f"[test] accuracy={res['accuracy']:.4f}  macro_f1={res['macro_f1']:.4f}"
        f"  ({res['seconds_total']}c)"
    )
    print("[test]", res["worst_class"])
    for r in res["demo"]:
        print(f"[demo] {r['file']}: predict={r['predict']}, probs={r['probs']}, true={r['true']}")

    with open(RES_DIR / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"[saved] {RES_DIR / 'test_metrics.json'}")


if __name__ == "__main__":
    main()
