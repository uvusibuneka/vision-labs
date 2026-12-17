# ЛР3-2: восстановление изображения только внутри маски

## Что делает программа

Берёт качественное изображение DIV2K (`HR`), искусственно ухудшает его (`LR`),
увеличивает bicubic и запускает SUPIR. Бинарная маска указывает, где модели
разрешено менять изображение: `1` — восстанавливать, `0` — сохранять. Каждый
результат сравнивается с исходным HR по PSNR, LPIPS и CLIP-IQA.

```text
HR → деградация ×4 → LR → bicubic upscale ─┬→ SUPIR + mask → восстановление
                                           └───────────────────────────────
HR + восстановление → PSNR / LPIPS / CLIP-IQA
```

## Визуализация

Для каждого изображения создаётся `docs/lab3_2/<имя>_process.jpg`: строки —
типы деградации, столбцы — HR-эталон, bicubic-вход, маска и результат для
`full`, `zero` и `combined`. Например:

![Процесс восстановления изображения DIV2K 0801](0801_process.jpg)

Остальные изображения: [0802](0802_process.jpg), [0803](0803_process.jpg),
[0804](0804_process.jpg), [0805](0805_process.jpg), [0806](0806_process.jpg).
Есть и сводные листы по деградациям: [bicubic](bicubic_sheet.jpg),
[unknown](unknown_sheet.jpg), [realesrgan-like](realesrgan_sheet.jpg).

Дополнительно PNG восстанавливаемых изображений лежат в
`results/lab3_2/images/`, маски — в `results/lab3_2/masks/`, а метрики и
параметры запуска — в `results/lab3_2/metrics.json`.

## Простое объяснение функций кода

Код лабораторной — в `src/lab3_2/`. Ниже назначение каждой функции, по шагам.

#### `degrade.py` — искусственное ухудшение HR → LR

- `degrade(image, mode, scale, seed)` диспетчер: вызывает нужную деградацию по имени (`bicubic`, `unknown`, `realesrgan`); неизвестное имя — `ValueError`.
- `_bicubic(image, scale)` — простое уменьшение интерполяцией bicubic (интерполяция cv2.INTER_CUBIC), без шума и сжатия.
- `_unknown(image, scale, seed)` — гауссово размытие со случайным радиусом, уменьшение, гауссовский шум и JPEG-сжатие; все параметры случайны, но воспроизводимы по `seed`.
- `_second_order(image, scale, seed)` — имитация Real-ESRGAN-подобного пайплайна: повторённые итерации «размытие → уменьшение ×2 → шум → JPEG» до нужного масштаба.
- `_jpeg(image, quality)` — JPEG-цикл через `cv2.imencode`/`imdecode` с заданным качеством.

#### `masks.py` — бинарные маски 0/1

- `make_mask(mode, height, width)` — строит маску: `full` — все единицы, `zero` — все нули, `combined` — прямоугольник слева плюс круг справа (частичное покрытие); неизвестное имя — `ValueError`.
- `coverage(mask)` — доля пикселей маски, равная единице.

#### `metrics.py` — качество против HR-эталона

- `psnr(reference, image, mask)` — PSNR в дБ; при заданной маске считается только по пикселям внутри неё (пустая маска → `nan`, нулевая ошибка → `inf`).
- `PerceptualMetrics(device)` — обёртка над `pyiqa`: создаёт метрики LPIPS и CLIP-IQA один раз; вызов `__call__(reference, image)` возвращает `{"lpips": …, "clipiqa": …}`.
- `_to_tensor(image, device)` — ndarray H×W×3 → тензор 1×3×H×W в диапазоне [0, 1].

#### `supir_masked.py` — SUPIR с маской

- `MaskedRestoreEDMSampler.__call__(…)` — наш сэмплер: после каждого шага RestoreEDMSampler пиксели латента вне маски возвращаются к `z_ref + sigma_next * eps` (эталонный шумный латент), внутри маска пропускает сгенерированные детали.
- `SupirMaskedRestorer.__init__(supir_root, weights_dir, device, half_precision)` — запоминает пути и настройки; модель не грузится до `load()`.
- `SupirMaskedRestorer.load()` — загружает SUPIR из `supir_root` (конфиг `options/SUPIR_v0.yaml`, веса SDXL и SUPIR-v0Q из `weights_dir`), переводит в fp16 и на устройство.
- `SupirMaskedRestorer.restore(lq_rgb, mask, prompt, negative_prompt, …)` — восстановление одного изображения: кодирование LR, сэмплер с маской в латенте, декодирование, color-fix (Wavelet/AdaIn), замена области вне маски на bicubic-апскейл LR; возвращает uint8-изображение.
- `_make_sampler(model, …)` — клонирует `sampler_config` модели и подменяет сэмплер на `MaskedRestoreEDMSampler`.
- `_resize_mask(mask, size, device)` — маска 0/1 → бинарный тензор `[1,1,H,W]` нужного разрешения (area-ресайз, порог 0.5).
- `_seed(seed)` — фиксирует зерно в `random`, `numpy`, `torch`, CUDA.

#### `run.py` — CLI и прогон

- `build_parser()` — аргументы: каталог HR, пути вывода, параметры SUPIR (crop, scale, steps, seed, промпты), флаги `--no-perceptual` / `--no-visuals`.
- `main(argv)` — загружает изображения, прогоняет SUPIR по всем парам «деградация × маска», считает метрики, сохраняет PNG, маски, `metrics.json` и сравнительные листы.
- `_load_images(folder, limit, crop)` — первые `limit` изображений каталога: центральный квадрат, ресайз в `crop × crop`.
- `_metrics(high, image, mask, perceptual)` — PSNR (для частичных масок дополнительно `psnr_mask` / `psnr_outside`) и перцептивные метрики.
- `_summarize(cases, degradations, masks)` — средние метрики по изображениям для каждой пары «деградация × маска».
- `_label(image, text)` — подпись поверх изображения для листов.
- `_save_sheet(rows, path, tile)` — сетка миниатюр `tile × tile`: строки — случай, столбцы — вариант сравнения.
- `_print_table(summary, degradations, masks)` — сводная таблица метрик в stdout.

`SupirMaskedRestorer` и `MaskedRestoreEDMSampler` — классы, а не отдельные действия: первый хранит модель и состояние загрузки, второй — сам сэмплер диффузии.

## Важные понятия

- **HR** — исходная картинка высокого разрешения, эталон для сравнения.
- **LR** — её уменьшенная и испорченная версия.
- **Bicubic** — обычное увеличение LR; создаёт baseline, но не возвращает
  потерянные детали.
- **Маска** — массив 0/1 размера изображения. `full` разрешает менять всё,
  `zero` запрещает любые изменения, `combined` разрешает менять только часть.
- **SUPIR** — предобученная генеративная модель восстановления. Она может
  придумать правдоподобную текстуру, не совпадающую с исходным HR.
- **PSNR** выше — меньше пиксельная ошибка; **LPIPS** ниже — ближе видимые
  признаки; **CLIP-IQA** выше — лучше оценка воспринимаемого качества.

Деградация `realesrgan` в учебном коде синтетическая и лишь имитирует
Real-ESRGAN-подобные искажения, это не официальный pipeline Real-ESRGAN.

## Запуск на сервере с GPU

После настройки SUPIR и установки зависимостей из группы `lab3-2`:

```bash
uv run lab3-2 \
  --hr-dir data/lab3_2/div2k/DIV2K_valid_HR \
  --output results/lab3_2 \
  --docs-dir docs/lab3_2 \
  --supir-root third_party/SUPIR \
  --weights weights \
  --device cuda \
  --num-images 6 --crop 768 --scale 4 --steps 20
```

LPIPS и CLIP-IQA считаются по умолчанию; `--no-perceptual` отключает их.
`--no-visuals` отключает сравнительные листы. Перед сдачей сохраните созданные
PNG/JPEG, `metrics.json` и конфигурацию запуска локально.

## Результаты GPU-прогона

Запущена SUPIR на Quadro RTX 6000: 6 изображений DIV2K validation (`0801`–
`0806`), центральный crop 768×768, scale ×4, 20 шагов, seed 1234 плюс индекс
изображения. Для каждого HR проверены 3 деградации × 3 маски; дополнительно
посчитан bicubic baseline. Всего 72 строки метрик. Полный лог: [gpu-run.log](../../logs/lab3_2/gpu-run.log).

Средние метрики по шести изображениям:

| Деградация | Вариант | PSNR ↑ | LPIPS ↓ | CLIP-IQA ↑ |
|---|---|---:|---:|---:|
| bicubic | baseline | 25.980 | 0.381 | 0.614 |
| bicubic | full | 23.873 | 0.192 | 0.751 |
| bicubic | zero | 25.980 | 0.381 | 0.614 |
| bicubic | combined | 25.214 | 0.308 | 0.595 |
| unknown | baseline | 23.343 | 0.639 | 0.410 |
| unknown | full | 23.124 | 0.252 | 0.730 |
| unknown | zero | 23.343 | 0.639 | 0.410 |
| unknown | combined | 23.565 | 0.523 | 0.432 |
| realesrgan-like | baseline | 23.044 | 0.658 | 0.345 |
| realesrgan-like | full | 22.601 | 0.287 | 0.725 |
| realesrgan-like | zero | 23.044 | 0.658 | 0.345 |
| realesrgan-like | combined | 23.239 | 0.547 | 0.397 |

В этом прогоне генеративные варианты `full` улучшают LPIPS и CLIP-IQA, но
снижают PSNR относительно bicubic baseline. Это показывает компромисс между
перцептивно приятными деталями и точным совпадением с эталоном; результат не
означает, что SUPIR восстанавливает именно утраченные исходные детали.
`zero` должен сохранять bicubic-вход, а `combined` меняет только заданную
область; для последнего отдельно сохранены `psnr_mask` и `psnr_outside`.
Данные без усреднения лежат в [metrics.json](../../results/lab3_2/metrics.json).
Baseline вычислен тем же PIL bicubic-ресайзом, что и нулевая маска: проверка
подтвердила побитовое совпадение всех 18 `zero` изображений с baseline и
побитовое сохранение области вне маски во всех 18 `combined` изображениях.
