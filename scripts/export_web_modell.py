"""Modell für die Handy-App umwandeln (PyTorch .pt -> ONNX) und in docs/app/model/ ablegen.

Starten (im Projektordner, mit aktiver venv):
    python scripts/export_web_modell.py                 -> 416 Pixel, schnell (Standard)
    python scripts/export_web_modell.py --imgsz 640     -> 640 Pixel, genauer, aber langsamer
    python scripts/export_web_modell.py --modell models/best_v2.pt

Die Handy-App nimmt automatisch best_v3_416.onnx, wenn es die Datei gibt, sonst best_v3.onnx.
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

p = argparse.ArgumentParser()
p.add_argument("--modell", default=str(ROOT / "models" / "best_v3.pt"))
p.add_argument("--imgsz", type=int, default=416, help="416 (schnell) oder 640 (genauer)")
a = p.parse_args()

dateiname = "best_v3.onnx" if a.imgsz == 640 else f"best_v3_{a.imgsz}.onnx"
ziel = ROOT / "docs" / "app" / "model" / dateiname

# Muss zur Liste KLASSEN in docs/app/erkennung.js passen
ERWARTET = ["10_euro", "20_euro", "50_euro", "5_euro"]

model = YOLO(a.modell)
namen = [model.names[i] for i in sorted(model.names)]
print("Klassen im Modell:", namen)
if namen != ERWARTET:
    print("ACHTUNG: Die Klassen passen nicht zu docs/app/erkennung.js!")
    print("         Dort KLASSEN anpassen auf:", namen)

onnx_datei = model.export(format="onnx", imgsz=a.imgsz, opset=12)

ziel.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(onnx_datei, ziel)
print(f"Fertig: {ziel.relative_to(ROOT)} ({ziel.stat().st_size / 1e6:.1f} MB)")
