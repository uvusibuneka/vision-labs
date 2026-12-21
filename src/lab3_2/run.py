from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from lab3_2.degrade import MODES as DEGRADATIONS
from lab3_2.degrade import degrade
from lab3_2.masks import MODES as MASK_MODES
from lab3_2.masks import coverage, make_mask
from lab3_2.metrics import PerceptualMetrics, psnr

DEFAULT_PROMPT = "a high quality photograph, sharp details, natural colors"
DEFAULT_NEGATIVE = (
    "blurry, low quality, jpeg artifacts, noise, oversmooth, painting, drawing, cartoon"
)


def build_parser() -> argparse.ArgumentParser:
    """Аргументы CLI: каталог HR, пути вывода, параметры SUPIR и прогона."""
    parser = argparse.ArgumentParser(prog="lab3-2", description="Masked SUPIR super-resolution")
    parser.add_argument("--hr-dir", required=True, help="folder with high-resolution images")
    parser.add_argument("--output", default="results/lab3_2")
    parser.add_argument("--docs-dir", default="docs/lab3_2")
    parser.add_argument("--supir-root", default="third_party/SUPIR")
    parser.add_argument("--weights", default="weights")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-images", type=int, default=6)
    parser.add_argument("--crop", type=int, default=1024)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--degradations", nargs="+", default=list(DEGRADATIONS), choices=DEGRADATIONS
    )
    parser.add_argument("--masks", nargs="+", default=list(MASK_MODES), choices=MASK_MODES)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE)
    parser.add_argument("--no-perceptual", action="store_true", help="skip LPIPS and CLIP-IQA")
    parser.add_argument("--no-visuals", action="store_true", help="skip per-image process sheets")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI-вход: загрузка HR, прогон SUPIR по деградациям x маскам, метрики и листы."""
    args = build_parser().parse_args(argv)
    images = _load_images(Path(args.hr_dir), args.num_images, args.crop)
    if not images:
        raise SystemExit(f"no images found in {args.hr_dir}")

    sys.path.insert(0, str(Path(args.supir_root).resolve()))
    from lab3_2.supir_masked import SupirMaskedRestorer

    restorer = SupirMaskedRestorer(args.supir_root, args.weights, args.device)
    restorer.load()
    perceptual = None if args.no_perceptual else PerceptualMetrics(args.device)

    output_dir = Path(args.output)
    docs_dir = Path(args.docs_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / "images"
    masks_dir = output_dir / "masks"
    images_dir.mkdir(exist_ok=True)
    masks_dir.mkdir(exist_ok=True)

    cases: list[dict] = []
    sheets: dict[str, list[list[np.ndarray]]] = {mode: [] for mode in args.degradations}
    image_sheets: dict[str, list[list[np.ndarray]]] = {name: [] for name, _ in images}
    started = time.perf_counter()

    for image_index, (name, high) in enumerate(images):
        mask_images = {mode: make_mask(mode, high.shape[0], high.shape[1]) for mode in args.masks}
        for mask_mode, mask in mask_images.items():
            Image.fromarray((mask * 255).astype(np.uint8)).save(
                masks_dir / f"{name}_{mask_mode}.png"
            )

        for degradation in args.degradations:
            low = degrade(high, degradation, args.scale, args.seed + image_index)
            # Бейзлайн тем же PIL bicubic, что и SUPIR, — поэтому нулевая маска
            # попиксельно совпадает с этим бейзлайном.
            base = np.asarray(
                Image.fromarray(low).resize(
                    (high.shape[1], high.shape[0]), Image.Resampling.BICUBIC
                )
            )
            base_metrics = _metrics(high, base, None, perceptual)
            row = [_label(base, f"{degradation}: bicubic")]
            image_row = [
                _label(high, "HR ground truth"),
                _label(base, f"{degradation}: bicubic input"),
            ]

            for mask_mode in args.masks:
                mask = mask_images[mask_mode]
                prediction = restorer.restore(
                    low,
                    mask,
                    args.prompt,
                    args.negative_prompt,
                    scale=args.scale,
                    steps=args.steps,
                    seed=args.seed + image_index,
                )
                path = images_dir / f"{name}_{degradation}_{mask_mode}.png"
                Image.fromarray(prediction).save(path)
                metrics = _metrics(high, prediction, mask, perceptual)
                cases.append(
                    {
                        "image": name,
                        "degradation": degradation,
                        "mask": mask_mode,
                        "mask_coverage": round(coverage(mask), 4),
                        "path": str(path),
                        "metrics": metrics,
                    }
                )
                row.append(_label(prediction, f"{degradation}: {mask_mode}"))
                image_row.extend(
                    [
                        _label(mask * 255, f"mask: {mask_mode}"),
                        _label(prediction, f"result: {mask_mode}"),
                    ]
                )
                print(
                    f"[{name}] {degradation:10s} {mask_mode:8s} "
                    f"psnr={metrics['psnr']:.2f} lpips={metrics.get('lpips', float('nan')):.3f}"
                )

            sheets[degradation].append(row + [_label(high, "ground truth")])
            image_sheets[name].append(image_row)
            cases.append(
                {
                    "image": name,
                    "degradation": degradation,
                    "mask": "bicubic_baseline",
                    "mask_coverage": 0.0,
                    "path": "",
                    "metrics": base_metrics,
                }
            )

    elapsed = time.perf_counter() - started
    summary = _summarize(cases, args.degradations, args.masks)
    report = {
        "config": vars(args),
        "elapsed_sec": round(elapsed, 1),
        "cases": cases,
        "summary": summary,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for degradation, rows in sheets.items():
        _save_sheet(rows, docs_dir / f"{degradation}_sheet.jpg")
    if not args.no_visuals:
        for name, rows in image_sheets.items():
            _save_sheet(rows, docs_dir / f"{name}_process.jpg", tile=256)
    _print_table(summary, args.degradations, args.masks)
    print(f"\nsaved: {output_dir / 'metrics.json'} ({elapsed:.1f}s)")
    return 0


def _load_images(folder: Path, limit: int, crop: int) -> list[tuple[str, np.ndarray]]:
    """Первые ``limit`` изображений каталога: центральный квадрат -> ``crop x crop``."""
    extensions = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in extensions)
    result = []
    for path in paths[:limit]:
        image = np.asarray(Image.open(path).convert("RGB"))
        height, width = image.shape[:2]
        side = min(height, width)
        top, left = (height - side) // 2, (width - side) // 2
        image = image[top : top + side, left : left + side]
        image = cv2.resize(image, (crop, crop), interpolation=cv2.INTER_AREA)
        result.append((path.stem, image))
    return result


def _metrics(
    high: np.ndarray, image: np.ndarray, mask: np.ndarray | None, perceptual
) -> dict[str, float]:
    """PSNR (при ``mask`` — и внутри/вне неё) + перцептивные метрики."""
    result = {"psnr": round(psnr(high, image), 4)}
    if mask is not None:
        ratio = float(mask.mean())
        if 0.0 < ratio < 1.0:
            result["psnr_mask"] = round(psnr(high, image, mask), 4)
            result["psnr_outside"] = round(psnr(high, image, 1.0 - mask), 4)
    if perceptual is not None:
        result.update({key: round(value, 4) for key, value in perceptual(high, image).items()})
    return result


def _summarize(cases: list[dict], degradations: list[str], masks: list[str]) -> dict:
    """Средние метрики по всем изображениям для каждой пары деградация x маска."""
    summary: dict[str, dict] = {}
    for degradation in degradations:
        summary[degradation] = {}
        selectors = {
            "bicubic_baseline": [
                case
                for case in cases
                if case["degradation"] == degradation and case["mask"] == "bicubic_baseline"
            ]
        }
        for mask in masks:
            selectors[mask] = [
                c for c in cases if c["degradation"] == degradation and c["mask"] == mask
            ]
        for label, selected in selectors.items():
            if not selected:
                continue
            keys = selected[0]["metrics"].keys()
            summary[degradation][label] = {
                key: round(float(np.mean([case["metrics"][key] for case in selected])), 4)
                for key in keys
            }
    return summary


def _label(image: np.ndarray, text: str) -> np.ndarray:
    """Подпись поверх изображения: тёмная полоса сверху и крупный белый текст."""
    canvas = image.copy()
    height, width = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    # подбираем кегль так, чтобы подпись влезала в ширину плитки
    scale, thickness = 1.0, 2
    while cv2.getTextSize(text, font, scale, thickness)[0][0] > width - 16 and scale > 0.3:
        scale -= 0.05
    (text_w, text_h), _ = cv2.getTextSize(text, font, scale, thickness)
    strip = min(height, text_h + 16)
    canvas[:strip] = (30, 30, 30)
    cv2.putText(canvas, text, (8, strip - 8), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return canvas


def _save_sheet(rows: list[list[np.ndarray]], path: Path, tile: int = 320) -> None:
    """Сетка ``tile x tile`` миниатюр: строки — случай, столбцы — вариант сравнения."""
    if not rows:
        return
    grid_rows = []
    for row in rows:
        tiles = [cv2.resize(image, (tile, tile), interpolation=cv2.INTER_AREA) for image in row]
        grid_rows.append(np.hstack(tiles))
    sheet = np.vstack(grid_rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet).save(path, quality=90)


def _print_table(summary: dict, degradations: list[str], masks: list[str]) -> None:
    """Печатает сводную таблицу метрик в stdout."""
    print("\ndegradation  mask          PSNR    PSNR_in  PSNR_out  LPIPS   CLIP-IQA")
    for degradation in degradations:
        for mask in ["bicubic_baseline", *masks]:
            values = summary[degradation].get(mask)
            if values is None:
                continue
            print(
                f"{degradation:12s} {mask:13s} "
                f"{values.get('psnr', 0):7.2f} {values.get('psnr_mask', 0):8.2f} "
                f"{values.get('psnr_outside', 0):9.2f} "
                f"{values.get('lpips', float('nan')):7.3f} "
                f"{values.get('clipiqa', float('nan')):8.3f}"
            )


if __name__ == "__main__":
    raise SystemExit(main())
