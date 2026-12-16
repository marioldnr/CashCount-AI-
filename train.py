"""YOLO-Modell trainieren.

Beispiele:
    python train.py --epochs 100                                          (neu ab yolov8n.pt)
    python train.py --modell models/best_v3.pt --epochs 40 --name v4      (so wurde v4 trainiert)
"""
import argparse

from ultralytics import YOLO

from cashcount.config import BASE_MODEL, DATA_YAML, IMG_SIZE, RUNS_DIR

p = argparse.ArgumentParser()
p.add_argument("--modell", default=BASE_MODEL, help="Startgewichte, z. B. models/best_v3.pt")
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--name", default="train")
p.add_argument("--device", default=None, help="z. B. 0 für GPU oder cpu")
a = p.parse_args()

model = YOLO(a.modell)
model.train(
    data=str(DATA_YAML),
    epochs=a.epochs,
    imgsz=IMG_SIZE,
    batch=a.batch,
    project=str(RUNS_DIR),
    name=a.name,
    device=a.device,
)
