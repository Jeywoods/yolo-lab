"""Обучение YOLO26n на датасете devices (smartphone, tablet, laptop).

Запускается из Docker-контейнера. Параметры:
  --data  директория с датасетом (внутри images/train, images/val, labels/..., data.yaml)
  --out   директория для результатов обучения и логов
"""
import argparse
import shutil
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--data", default="/data")
p.add_argument("--out", default="/results")
p.add_argument("--model", default="yolo26n.pt")
p.add_argument("--epochs", type=int, default=50)
p.add_argument("--imgsz", type=int, default=512)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--device", default=None)
a = p.parse_args()

data = Path(a.data)
cfg = yaml.safe_load(open(data / "data.yaml"))
cfg["path"] = str(data)  # в исходном data.yaml записан путь из Colab
cfg["train"], cfg["val"] = "images/train", "images/val"
cfg_path = Path("/tmp/data.yaml")
yaml.safe_dump(cfg, open(cfg_path, "w"), allow_unicode=True)

device = a.device or ("0" if torch.cuda.is_available() else "cpu")

YOLO(a.model).train(
    data=str(cfg_path),
    epochs=a.epochs,
    imgsz=a.imgsz,
    batch=a.batch,
    device=device,
    project=a.out,
    name="exp",
    exist_ok=True,
)

shutil.copy(cfg_path, Path(a.out) / "exp" / "data.yaml")
print("Готово. Результаты:", Path(a.out) / "exp")
