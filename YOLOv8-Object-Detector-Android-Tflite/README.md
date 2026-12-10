# Лабораторная работа 2. Детекция смартфонов, планшетов и ноутбуков на Android

Вариант 9. Классы: `smartphone`, `tablet`, `laptop`. Модель: YOLO26n (Ultralytics), экспорт в LiteRT (TFLite).

## Структура репозитория

| Папка | Содержимое |
|---|---|
| `YOLOv8-Object-Detector-Android-Tflite/` | Android-приложение (изменены `Detector.kt`, `Constants.kt`, в `assets` лежат `best.tflite` и `labels.txt`) |
| `training/` | `Dockerfile`, `train.py`, submodule `ultralytics` |
| `notebooks/` | Colab-блокнот: подготовка данных, обучение, экспорт |
| `results/` | `best.pt`, графики и логи обучения |

Остальные папки форка (другие версии YOLO) к работе не относятся.

## Датасет

- Ссылка на размеченный набор: https://drive.google.com/drive/folders/1zsNkT1shBjO9IZ1uO-U7Cp7abJo-Pps-?usp=drive_link
- Источник: проект Roboflow, версия 3: https://universe.roboflow.com/s-workspace-tjpwf/1-tqn6b/dataset/3
- Классы объединены к `smartphone`, `tablet`, `laptop`, все изображения перемешаны и разбиты заново 80/20 (см. блокнот, ячейка 4).

| Часть | Изображений | Объектов smartphone / tablet / laptop |
|---|---|---|
| train | 1309 | **ЗАПОЛНИ: из вывода ячейки 4 блокнота** |
| val | 329 | 463 / 40 / 155 (всего 658) |

## Обучение в Docker

Параметры контейнера: директория с датасетом (`/data`) и директория для результатов (`/results`).
Структура датасета: `images/train`, `images/val`, `labels/train`, `labels/val`, `data.yaml`.

```bash
git clone --recurse-submodules <ссылка на этот репозиторий>
cd <папка репозитория>/training

docker build -t devices-train .

docker run --rm --gpus all --shm-size=2g \
  -v /путь/к/devices:/data \
  -v /путь/к/results:/results \
  devices-train --epochs 50 --imgsz 512
```

Без видеокарты уберите `--gpus all` и добавьте `--device cpu`.
Результаты (веса, графики, логи) появятся в `/путь/к/results/exp/`.
Версия Ultralytics, на которой получены результаты: 8.4.231 (зафиксирована в submodule).

## Результаты обучения

YOLO26n, 50 эпох, imgsz=512, Colab Tesla T4. Валидация (329 изображений):

| Класс | P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| all | 0.896 | 0.856 | **0.912** | 0.661 |
| smartphone | 0.817 | 0.853 | 0.886 | 0.609 |
| tablet | 1.000 | 0.980 | 1.000 | 0.814 |
| laptop | 0.870 | 0.735 | 0.850 | 0.559 |

Скорость на Tesla T4 (Colab): около 7 мс на изображение при валидации.

Графики и логи: папка `results/`. Валидационная выборка взята из тех же источников, что и обучающая,
поэтому на отдельной тестовой выборке метрика может отличаться.

## Экспорт модели

```python
from ultralytics import YOLO
YOLO("results/best.pt").export(format="litert", imgsz=512)   # best.tflite
```

Вход модели `[1, 3, 512, 512]` (float32, каналы первыми), выход `[1, 7, 5376]`:
4 координаты рамки (cx, cy, w, h в долях от размера входа) и 3 оценки классов.

## Android-приложение

Основано на https://github.com/surendramaran/YOLO (лицензия CC BY 4.0), папка `YOLOv8-Object-Detector-Android-Tflite`.
Изменения:
- `Constants.kt`: пути к своей модели и файлу меток;
- `Detector.kt`: подготовка входа в порядке каналов CHW, замер времени вызова модели (Logcat, тег `Profiling`),
  обрезка рамок по границам кадра вместо отбрасывания.

Сборка: открыть папку приложения в Android Studio, дождаться Gradle Sync, подключить телефон, Run.

## Скорость работы на устройстве

Устройство: **ЗАПОЛНИ: модель телефона, Android**
Режим: **ЗАПОЛНИ: CPU / GPU delegate**
Время вызова `interpreter.run`, среднее за **ЗАПОЛНИ: N** кадров: **ЗАПОЛНИ: X мс** (по Logcat, тег `Profiling`)

