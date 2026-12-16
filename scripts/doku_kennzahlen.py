"""Kennzahlen für die Dokumentation sammeln.

1. Zählt je Klasse, wie viele Bilder und Objekte (Boxen) in Train / Valid / Test sind.
2. Wertet das Modell auf dem Testdatensatz aus: Precision, Recall, F1, mAP je Klasse,
   Konfusionsmatrix (Zählwerte) und daraus die Accuracy.
3. Kopiert die Grafiken (Konfusionsmatrix, Trainingsverlauf) in den Ordner doku/.

Starten (im Projektordner, mit aktiver venv):
    python scripts/doku_kennzahlen.py
    python scripts/doku_kennzahlen.py --modell models/best_v4.pt --data datasets/cashcount_v4/data.yaml

Ergebnis: doku/kennzahlen.json + Grafiken in doku/
"""
import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

p = argparse.ArgumentParser()
p.add_argument("--modell", default=str(ROOT / "models" / "best_v4.pt"))
p.add_argument("--data", default=str(ROOT / "datasets" / "cashcount_v4" / "data.yaml"))
p.add_argument("--training", default=str(ROOT / "runs" / "detect" / "v4"), help="Ordner des Trainingslaufs")
a = p.parse_args()

ZIEL = ROOT / "doku"
ZIEL.mkdir(exist_ok=True)
with open(a.data, encoding="utf-8") as f:
    daten = yaml.safe_load(f)
namen = daten["names"]
if isinstance(namen, dict):
    namen = [namen[i] for i in sorted(namen)]
basis = Path(a.data).parent
ergebnis = {"modell": a.modell, "datensatz": a.data, "klassen": namen}


# ---------------------------------------------------------------------------
# 1. Bilder und Objekte je Klasse
# ---------------------------------------------------------------------------
statistik = {}
for split in ["train", "valid", "test"]:
    ordner = basis / split / "labels"
    if not ordner.exists():
        continue
    bilder_je_klasse, objekte_je_klasse = Counter(), Counter()
    bilder, leer = 0, 0
    for datei in ordner.glob("*.txt"):
        bilder += 1
        klassen = [int(z.split()[0]) for z in datei.read_text().splitlines() if z.strip()]
        if not klassen:
            leer += 1
        objekte_je_klasse.update(klassen)
        bilder_je_klasse.update(set(klassen))
    statistik[split] = {
        "bilder": bilder,
        "bilder_ohne_schein": leer,
        "je_klasse": {
            namen[k]: {"bilder": bilder_je_klasse[k], "objekte": objekte_je_klasse[k]}
            for k in range(len(namen))
        },
    }
    print(f"{split}: {bilder} Bilder, davon {leer} ohne Schein")
ergebnis["datensatz_statistik"] = statistik


# ---------------------------------------------------------------------------
# 2. Auswertung auf dem Testdatensatz
# ---------------------------------------------------------------------------
model = YOLO(a.modell)
m = model.val(data=a.data, split="test", imgsz=640, project=str(ROOT / "runs" / "detect"),
              name="doku_test", exist_ok=True, plots=True)
box = m.box


def zahl(x):
    return round(float(x), 4)


gesamt = {"precision": zahl(box.mp), "recall": zahl(box.mr),
          "map50": zahl(box.map50), "map50_95": zahl(box.map)}
gesamt["f1"] = zahl(2 * box.mp * box.mr / (box.mp + box.mr)) if (box.mp + box.mr) else 0.0
ergebnis["test_gesamt"] = gesamt

je_klasse = {}
try:
    for i, k in enumerate(box.ap_class_index):
        je_klasse[m.names[int(k)]] = {
            "precision": zahl(box.p[i]), "recall": zahl(box.r[i]), "f1": zahl(box.f1[i]),
            "map50": zahl(box.ap50[i]), "map50_95": zahl(box.ap[i]),
        }
except (AttributeError, IndexError, KeyError, TypeError) as fehler:  # ältere/neuere Ultralytics-Versionen
    print("Werte je Klasse nicht verfügbar:", fehler)
ergebnis["test_je_klasse"] = je_klasse

# Konfusionsmatrix: Zeilen = vorhergesagt, Spalten = wahr, letzte Zeile/Spalte = Hintergrund
try:
    matrix = m.confusion_matrix.matrix
    n = len(matrix) - 1
    richtig = sum(matrix[i][i] for i in range(n))
    alle = matrix.sum()
    erkannt_und_zugeordnet = sum(matrix[i][j] for i in range(n) for j in range(n))
    ergebnis["konfusionsmatrix"] = {
        "achsen": "Zeile = vorhergesagt, Spalte = wahr, letzte = background",
        "beschriftung": list(m.names.values()) + ["background"],
        "werte": [[int(v) for v in zeile] for zeile in matrix],
    }
    ergebnis["accuracy"] = {
        # richtige Erkennungen / alle Fälle (inkl. übersehener Scheine und Fehlalarme)
        "gesamt": zahl(richtig / alle) if alle else 0.0,
        # von den gefundenen Scheinen: wie oft war der Wert richtig?
        "klassifikation": zahl(richtig / erkannt_und_zugeordnet) if erkannt_und_zugeordnet else 0.0,
    }
except (AttributeError, IndexError, KeyError, TypeError) as fehler:
    print("Konfusionsmatrix nicht verfügbar:", fehler)

ergebnis["ultralytics_ordner_test"] = str(m.save_dir)


# ---------------------------------------------------------------------------
# 3. Grafiken in doku/ kopieren
# ---------------------------------------------------------------------------
kopien = {
    Path(m.save_dir) / "confusion_matrix.png": "konfusionsmatrix_test.png",
    Path(m.save_dir) / "confusion_matrix_normalized.png": "konfusionsmatrix_test_normalisiert.png",
    Path(a.training) / "results.png": "trainingsverlauf.png",
    Path(a.training) / "results.csv": "trainingsverlauf.csv",
    Path(a.training) / "args.yaml": "trainingsparameter.yaml",
}
for quelle, name in kopien.items():
    if quelle.exists():
        shutil.copyfile(quelle, ZIEL / name)

(ZIEL / "kennzahlen.json").write_text(json.dumps(ergebnis, ensure_ascii=False, indent=2), encoding="utf-8")
print()
print("Fertig: doku/kennzahlen.json")
print(f"  Precision {gesamt['precision']}  Recall {gesamt['recall']}  F1 {gesamt['f1']}  mAP50 {gesamt['map50']}")
if "accuracy" in ergebnis:
    print(f"  Accuracy gesamt {ergebnis['accuracy']['gesamt']}  Accuracy Klassifikation {ergebnis['accuracy']['klassifikation']}")
