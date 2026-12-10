"""Modell für die Handy-App umwandeln (PyTorch .pt -> ONNX) und in docs/app/model/ ablegen.

Starten (im Projektordner, mit aktiver venv):
    python scripts/export_web_modell.py
    python scripts/export_web_modell.py models/best_v2.pt   (anderes Modell)
"""
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
QUELLE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models" / "best_v3.pt"
ZIEL = ROOT / "docs" / "app" / "model" / "best_v3.onnx"

# Muss zur Liste KLASSEN in docs/app/erkennung.js passen
ERWARTET = ["10_euro", "20_euro", "50_euro", "5_euro"]

model = YOLO(str(QUELLE))
namen = [model.names[i] for i in sorted(model.names)]
print("Klassen im Modell:", namen)
if namen != ERWARTET:
    print("ACHTUNG: Die Klassen passen nicht zu docs/app/erkennung.js!")
    print("         Dort KLASSEN anpassen auf:", namen)

onnx_datei = model.export(format="onnx", imgsz=640, opset=12)

ZIEL.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(onnx_datei, ZIEL)
print(f"Fertig: {ZIEL.relative_to(ROOT)} ({ZIEL.stat().st_size / 1e6:.1f} MB)")
