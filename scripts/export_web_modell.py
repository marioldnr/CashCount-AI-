"""Modell für die Handy-App umwandeln (PyTorch .pt -> ONNX) und in docs/app/model/ ablegen.

Starten (im Projektordner, mit aktiver venv):
    python scripts/export_web_modell.py                       -> models/best_v4.pt, 416 Pixel (Standard)
    python scripts/export_web_modell.py --imgsz 640           -> 640 Pixel, genauer, aber langsamer
    python scripts/export_web_modell.py --modell models/best_v3.pt

Ergebnis:
    docs/app/model/modell_416.onnx   das Modell
    docs/app/model/modell_416.json   Version + Scheine in der Reihenfolge des Modells
Die Handy-App liest die .json beim Start, deshalb muss im JavaScript nichts angepasst werden.
"""
import argparse
import json
import re
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
WEB_WERTE = {5, 10, 20, 50, 100}   # Scheine, die docs/app/erkennung.js (WERTE) kennt

p = argparse.ArgumentParser()
p.add_argument("--modell", default=str(ROOT / "models" / "best_v4.pt"))
p.add_argument("--imgsz", type=int, default=416, help="416 (schnell) oder 640 (genauer)")
a = p.parse_args()

quelle = Path(a.modell)
ziel_onnx = ROOT / "docs" / "app" / "model" / f"modell_{a.imgsz}.onnx"
ziel_info = ziel_onnx.with_suffix(".json")

model = YOLO(str(quelle))
namen = [model.names[i] for i in sorted(model.names)]
print("Scheine im Modell (in Modell-Reihenfolge):", namen)
for name in namen:
    treffer = re.fullmatch(r"(\d+)_euro", name)
    if not treffer or int(treffer.group(1)) not in WEB_WERTE:
        print(f"ACHTUNG: '{name}' kennt die Handy-App nicht (docs/app/erkennung.js, WERTE).")

onnx_datei = model.export(format="onnx", imgsz=a.imgsz, opset=12)

ziel_onnx.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(onnx_datei, ziel_onnx)
version = quelle.stem.replace("best_", "") if quelle.stem.startswith("best_v") else quelle.stem
ziel_info.write_text(
    json.dumps({"version": version, "klassen": namen, "groesse": a.imgsz}, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print(f"Fertig: {ziel_onnx.relative_to(ROOT)} ({ziel_onnx.stat().st_size / 1e6:.1f} MB)")
print(f"        {ziel_info.relative_to(ROOT)} (Version {version})")
