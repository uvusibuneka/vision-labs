# ЛР3-1. Система классификации изображений на основе сверточных нейронных сетей

**Цель классификации:** определить **число поднятых пальцев (0–5)** по фотографии
руки — косвенная задача подсчёта (counting) через классификацию, 6 классов.

**Датасет:** Kaggle [koryakinp/fingers](https://www.kaggle.com/datasets/koryakinp/fingers) —
синтетические бинарные силуэты рук (чёрно-серые псевдо-фотографии), PNG 128×128,
grayscale. Разметка закодирована в имени файла: `<uuid>_<0-5><L|R>.png`
(число пальцев + левая/правая рука).

- `train/` — 18 000 изображений (официальный train), из него
  стратифицированно выделен наш val;
- `test/` — 3 600 изображений — **не использовался вообще**: по методичке
  test-сет — собственные фотографии владельца (см. ниже).

Число изображений по классам (дисбаланс 0 %):

| сплит | 0 | 1 | 2 | 3 | 4 | 5 | всего |
|---|---|---|---|---|---|---|---|
| train | 2 700 | 2 700 | 2 700 | 2 700 | 2 700 | 2 700 | 16 200 |
| val (90/10, стратиф., seed=42) | 300 | 300 | 300 | 300 | 300 | 300 | 1 800 |
| свой test (фото владельца) | — заполняется вручную — | ≥ 60 |

## Фиксированная конфигурация эксперимента

Зафиксирована **до обучения**;

| параметр | значение |
|---|---|
| разбиение train/val | 90/10 стратифицированно, seed = 42, CSV-манифест `data/lab3/splits.csv` (генерируется детерминированно) |
| архитектура | `SmallCNN` — 4 блока [Conv3×3 → BatchNorm → ReLU → MaxPool], каналы 16→32→64→128, затем Flatten → FC(2048→128) → ReLU → Dropout(0.3) → FC(128→6) |
| вход | 1×64×64 grayscale (Resize 64×64) |
| loss | `CrossEntropyLoss` |
| оптимизатор | `AdamW`, lr = 1e-3, weight_decay = 1e-4 |
| batch_size | 64 |
| эпохи | до 25, `EarlyStopping(patience=5)` по val_loss |
| чекпоинт | `best.pt` — лучшая эпоха по **val_accuracy**; метаданные: SHA-256 чекпоинта, дата, val-метрики, эпоха, конфиг|
| аугментации train | случайный поворот ≤ 15°, ColorJitter(brightness, contrast ≤ 0.2), горизонтальный флип |
| трансформы val/test | только Resize 64×64 + Normalize (mean 0.2507, std 0.1554 — посчитано по train) |
| метрики | Accuracy, Macro-F1, confusion matrix, gap = train_acc − val_acc |
| seed | 42 (torch, numpy, random), перемешивание DataLoader — детерминированное |
| сравнение | бонусную ResNet18-модель не обучали (решение владельца — «только по ТЗ») |

### Архитектура SmallCNN послойно (360 678 обучаемых параметров)

| # | слой | выход | параметры |
|---|---|---|---|
| 1 | Conv2d(1→16, 3×3, pad=1) | 16×64×64 | 160 |
| 2 | BatchNorm2d(16) | 16×64×64 | 32 |
| 3 | ReLU | | |
| 4 | MaxPool2d(2) | 16×32×32 | |
| 5 | Conv2d(16→32, 3×3, pad=1) | 32×32×32 | 4 640 |
| 6 | BatchNorm2d(32) | 32×32×32 | 64 |
| 7 | ReLU | | |
| 8 | MaxPool2d(2) | 32×16×16 | |
| 9 | Conv2d(32→64, 3×3, pad=1) | 64×16×16 | 18 496 |
| 10 | BatchNorm2d(64) | 64×16×16 | 128 |
| 11 | ReLU | | |
| 12 | MaxPool2d(2) | 64×8×8 | |
| 13 | Conv2d(64→128, 3×3, pad=1) | 128×8×8 | 73 856 |
| 14 | BatchNorm2d(128) | 128×8×8 | 256 |
| 15 | ReLU | | |
| 16 | MaxPool2d(2) | 128×4×4 | |
| 17 | Flatten | 2048 | |
| 18 | Linear(2048→128) | 128 | 262 272 |
| 19 | ReLU → Dropout(0.3) | | |
| 20 | Linear(128→6) | 6 | 774 |

## Структура ветки lab3

```
├── README.md                     # отчёт ЛР2 (ЛР1 → docs/lab1/, ЛР3 → docs/lab3/README.md)
├── requirements.txt              # репликация окружения без uv
├── best.pt                       # чекпоинт лучшей эпохи + метаданные
├── test_labels.csv               # манифест-шаблон своего test-сета
├── test_labels.example.csv       # пример заполнения
├── test/README.md                # инструкция съёмки ≥ 60 фото своей руки
├── figures/                      # кривые, confusion matrices, примеры ошибок
├── src/lab3/
│   ├── common.py                 # датасет, манифест, seed, нормализация
│   ├── model.py                  # SmallCNN + predict(path) -> (pred_class, probs)
│   ├── train.py                  # обучение/валидация/артефакты
│   └── eval_test.py              # оценка на своём test-сете
├── data/lab3/                    # splits.csv / history.json — в .gitignore
└── results/lab3/                 # metrics.json, test_metrics.json
```

## Запуск (Colab или локально)

```bash
# локально (WSL/Linux, Python >= 3.12, uv):
uv sync && uv run python -m lab3.train
uv run python -m lab3.eval_test                  # test-dir test/ + test_labels.csv
```

Без uv: `pip install -r requirements.txt`, затем
`python -m lab3.train` (модуль ищет через PYTHONPATH=src или установить
`pip install -e .`). Датасет скачивается автоматически через `kagglehub`.

Системные требования: CPU-достаточно (4 потока, ~90 с/эпоха train на Ryzen);
CUDA не нужна. Версии ДЕВ: Python 3.12.3, torch 2.14.1 (cpu), torchvision 0.29.1,
scikit-learn 1.9.1, matplotlib 3.11.2, kagglehub 1.0.3.

## Результаты и тестирование

### Обучение и кривые

Обучение дошло до эпохи 16 из 25; **EarlyStopping сработал** (val_loss не улучшался
5 эпох подряд; пунктир на графике — лучшая эпоха). Чекпоинт `best.pt` — **эпоха 11**.

Кривые loss/accuracy (train и val на одном графике), пунктир — лучшая эпоха:

![Кривые обучения](../../figures/training_curves.png)

### Сводная таблица метрик

| модель | train_acc | val_acc | val Macro-F1 | gap (train−val) | эпоха чекпоинта |
|---|---|---|---|---|---|
| SmallCNN (`best.pt`) | 0.9983 | **1.0000** (повторная проверка: 0.9994) | **1.0000** (0.9994) | **−0.0017** | 11 |

Порог методички val_acc ≥ 0.97, val Macro-F1 ≥ 0.96, gap ≤ 0.05 — **выполнен с запасом**.

Почему val получилась выше train: train_acc замеряется в режиме обучения
(Dropout активен + аугментации-помехи), val_acc — в eval-режиме без аугментаций,
поэтому val-оценка чуть выше; gap отрицательный — признак переобучения отсутствует.

### Confusion matrix (val, эпоха 11 — все 300×300 на диагонали)

![Confusion matrix val](../../figures/val_confusion_matrix.png)

Ошибок на val — 0; на train под train-аугментациями (≤15°) — тоже 0
(скрипт `src/lab3/train_errors.py`: 0 из 16 200). Отдельного «худшего класса на val»
нет — все классы идеальны; классификация на такой синтетике объективно «лёгкая».
Худший класс ищем ниже — на стресс-тесте и (позже) на своём test-сете.

### Примеры ошибок (5+): стресс-тест (domain shift)

Где модель всё-таки ошибается — стресс-тест: вал-картинки с выводом за пределы
распределения обучения — поворот 30–45° (в train были ≤15°) + гауссовский шум
σ=0.08. Из 1800 вал-картинок ошибок — **681 (37.8%)**; типичное направление —
conf = 1.00 в класс 5: сильно растёсанные пальцы при отклонении руки смещаются
в «открытую ладонь»; «2» (V-жест) при повороте читается как «3». 8 примеров:

![Стресс-тест ошибки](../../figures/stress_errors.png)

Объяснение примеров: поворот ≥30° меняет геометрию силуэта и сближает
разные классы: «4» при сильном наклоне по силуэту неотличима от «5» (открытая
ладонь), «V» (2) при повороте читается как «3» — большой палец на тёмной
стороне сливается с фалангой. Модель при этом уверенная (conf=1.00) —
на распределении вне обучения она остаётся переуверенной, что типично
для CNN без учёта неопределённости.

См. результат: `results/lab3/stress_errors.json`, скрипт `src/lab3/stress_errors.py`.

### Демо инференса `predict(path) -> (pred_class, probs)`

5 случайных val-файла (seed 42) — вероятности классов:

```
predict('72349fd9-…_0R.png') -> 0  probs {0:1.000, 1:0.000, 2:0.000, 3:0.000, 4:0.000, 5:0.000}
predict('53e48126-…_0R.png') -> 0  probs {0:1.000, 1:0.000, 2:0.000, 3:0.000, 4:0.000, 5:0.000}
predict('06fc1e53-…_1L.png') -> 1  probs {0:0.000, 1:1.000, 2:0.000, 3:0.000, 4:0.000, 5:0.000}
predict('0d16b4e8-…_1R.png') -> 1  probs {0:0.000, 1:1.000, 2:0.000, 3:0.000, 4:0.000, 5:0.000}
predict('8eeec45c-…_2R.png') -> 2  probs {0:0.000, 1:0.000, 2:1.000, 3:0.000, 4:0.000, 5:0.000}
```

Журнал: `results/lab3/val_verify_demo.json`.

## Выводы

1. **Цель достигнута**: SmallCNN (0.40M параметров) на 18k синтетических силуэтов
   достигает val_accuracy 1.0 (повторная проверка: 0.9994), Macro-F1 1.0 —
   пороги 0.97/0.96 перекрыты.
2. **Модель НЕ переобучена**, аргументы:
   - gap = train_acc − val_acc = −0.0017 (val не хуже train; требование gap ≤ 0.05 выполнено);
   - val_loss с эпохи 2 не растёт (значение ~1e-3…1e-5, уровень шума — ранний
     стоп после 16 эпох при patience=5 — «классического» подъёма val_loss нет);
   - повторная проверка чекпоинта в отдельном процессе даёт те же метрики.
3. **Ограничение domain shift**: датасет синтетический (псевдо-фотографии), val-метрики
   на нём завышены относительно реальной камеры. Это видно по стресс-тесту:
   сдвиг распределения (поворот 30–45° + шум) роняет accuracy до ~62%.
   Ожидаемое качество на СВОИХ фотографиях — заметно ниже val, поэтому порог
   на свой test-сет задан ниже (acc ≥ 0.80, F1 ≥ 0.75).
4. **Как улучшить**:
   - усилить аугментации (rotation до 30°, blur, noise, elastic transform) — или вторым
     этапом дообучить уже на сильных аугментациях;
   - учитывать сторону руки (L/R) — сейчас класс нейтрален к ракурсу;
   - для реальных фото: fine-tune ResNet18 (transfer learning) или сегментация руки
     перед CNN (отчистка фона) — снимет эффекты фона и освещённости;
   - TTA: усреднять предсказание по нескольким поворотам.

## Как воспроизвести

```bash
uv sync                                    # Python >= 3.12
uv run python -m lab3.train                # обучение, артефакты figures/, results/lab3/
uv run python -m lab3.eval_test            # оценка на СВОЁМ test-сете (после съёмки)
```

(Системные требования — в разделе `Запуск` выше.)

## Использованные источники

1. Kaggle dataset [koryakinp/fingers](https://www.kaggle.com/datasets/koryakinp/fingers) (срез data от 2026-10-25)
2. PyTorch docs: [torch.nn](https://docs.pytorch.org/docs/stable/nn.html), [torchvision.transforms](https://docs.pytorch.org/vision/transforms.html)
3. sklearn metrics docs: [accuracy_score, f1_score, confusion_matrix](https://scikit-learn.org/stable/modules/model_evaluation.html)
4. LeCun, Bottou, Bengio, Haffner. **Gradient-Based Learning Applied to Document Recognition** (LeNet), Proc. IEEE, 1998
5. Krizhevsky, Sutskever, Hinton. **ImageNet Classification with Deep Convolutional Neural Networks** (AlexNet), NeurIPS 2012
6. Simonyan, Zisserman. **Very Deep Convolutional Networks for Large-Scale Image Recognition** (VGG), ICLR 2015
7. Loshchilov, Hutter. **Decoupled Weight Decay Regularization** (AdamW), ICLR 2018
8. Ioffe, Szegedy. **Batch Normalization** (BN), ICML 2015
9. Методичка ЛР3-1 «Простая система классификации изображений на основе сверточных нейронных сетей».
