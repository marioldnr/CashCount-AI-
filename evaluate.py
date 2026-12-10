"""Modell auf dem Testdatensatz auswerten (Bilder, die das Modell beim Training nie gesehen hat).

Beispiele:
    python evaluate.py models/best_v3.pt
    python evaluate.py models/best_v2.pt --data datasets/cashcount_v2/data.yaml

Ergebnis: Kennzahlen in der Konsole, Grafiken (Konfusionsmatrix, PR-Kurve ...)
im Ordner runs/detect/test (bzw. test2, test3, ...).
"""
import argparse

from ultralytics import YOLO

from cashcount.config import DATA_YAML, IMG_SIZE, RUNS_DIR

p = argparse.ArgumentParser()
p.add_argument("weights", help="Modelldatei, z. B. models/best_v3.pt")
p.add_argument("--data", default=str(DATA_YAML), help="data.yaml des Datensatzes")
a = p.parse_args()

model = YOLO(a.weights)
metrics = model.val(
    data=a.data, split="test", imgsz=IMG_SIZE, project=str(RUNS_DIR), name="test"
)

print()
print("Ergebnis auf dem Testdatensatz")
print(f"  Precision:  {metrics.box.mp:.3f}")
print(f"  Recall:     {metrics.box.mr:.3f}")
print(f"  mAP50:      {metrics.box.map50:.3f}   (Ziel: >= 0.90)")
print(f"  mAP50-95:   {metrics.box.map:.3f}")
print(f"  Grafiken:   {metrics.save_dir}")
