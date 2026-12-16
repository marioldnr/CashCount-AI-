# CashCount AI

KI-gestützte Erkennung und Zählung von Euro-Banknoten per Kamera – mit kleinem Konto
(Einzahlungen und Ausgaben). Schulprojekt von Christina Kiesl und Mario Lindner.

Die Erkennung läuft mit **YOLOv8 Nano** (Ultralytics), trainiert auf eigenen Fotos,
gelabelt in Roboflow.

## App starten

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python src/app.py
```

Die App sucht beim Start automatisch eine Kamera (Handy WLAN → Handy USB → Webcam).

### Funktionen

- Live-Erkennung der Scheine mit Zählung und Summe (geglättet, kein Flackern)
- **Einfrieren** (Leertaste) und **Bild hochladen** – ein gespeichertes Foto statt Kamerabild auswerten
- **Kamera** und **Modell** oben auswählen – so lassen sich verschiedene Modelle am selben Bild vergleichen
- **Konto:** gezählte Summe einzahlen, Ausgaben mit Betrag und Zweck abziehen
- **Kontoverlauf** als Tabelle, Download als CSV (`protokoll/konto.csv`, öffnet direkt in Excel)
- **Unsichere Bilder sammeln** (an/aus): Bilder mit Erkennungen zwischen 30 % und 50 % Sicherheit
  landen in `unsichere_bilder/` – für die nächste Trainingsrunde

### Eigene Kamera einrichten

Standard: Webcam = 0, Handy per USB = 1. Wer etwas anderes braucht (z. B. DroidCam über WLAN),
kopiert `src/kamera_config_beispiel.py` nach `src/kamera_config.py` und passt sie an.
Diese Datei wird nicht ins Git hochgeladen.

## Handy-App

**Link:** https://marioldnr.github.io/CashCount-AI-/docs/app/

Unter `docs/app/` liegt eine Version fürs Handy (iPhone und Android), die im Browser läuft.
Das KI-Modell rechnet dabei direkt auf dem Handy (ONNX Runtime Web), ein Laptop wird nicht gebraucht.

- **Zählen:** Live-Kamera mit Boxen, Zählung, Einfrieren, Einzahlen
- **Konto:** Kontostand, Ausgaben, Kontoverlauf, CSV-Download (gespeichert im Browser des Handys)
- **Tempo:** Standardmäßig rechnet die App mit 416 × 416 Pixeln und nutzt, wenn das Handy es kann, den Grafikchip (WebGPU). Oben rechts steht, was gerade benutzt wird (z. B. „v4 · GPU · 416“).

Einrichten:

```
python scripts/export_web_modell.py        # models/best_v4.pt -> docs/app/model/modell_416.onnx + modell_416.json
```

Testen am Laptop: im Ordner `docs/app` den Befehl `python -m http.server 8000` starten und
`http://localhost:8000` öffnen. Aufs Handy kommt die App über GitHub Pages
(Settings → Pages → Branch `main`, Ordner `/docs`), Adresse dann
`https://<github-name>.github.io/CashCount-AI-/docs/app/`. Die Kamera funktioniert im Handy-Browser
nur über https. Über „Zum Startbildschirm hinzufügen“ sieht die Seite wie eine App aus.

## Modelle

| Version | Datensatz | Bilder (inkl. Augmentation) | Klassen | Training | mAP50 (Validierung) |
|---|---|---|---|---|---|
| `models/best.pt` (v1) | cashcount | 155 | 5–50 € | 30 Epochen ab yolov8n | 0,995 |
| `models/best_v2.pt` | cashcount_v2 | 2.071 | 5–50 € | 50 Epochen ab yolov8n | 0,985 |
| `models/best_v3.pt` | cashcount_v3 | 3.271 | 5–50 € | 30 Epochen ab v2 | 0,986 |
| `models/best_v4.pt` | cashcount_v4 | 3.510 | 5–100 € | 40 Epochen ab v3 | 0,978 |

v1 wurde auf sehr wenigen Bildern bewertet, der Wert ist daher wenig aussagekräftig.
Beide Apps nutzen standardmäßig **v4** (v4 wurde mit schwierigeren Bildern geprüft: neuer 100er, dunklere Fotos). Augmentation in Roboflow (ab v2): Drehung ±15°,
Helligkeit ±20 %, leichte Unschärfe – je 3 Varianten pro Trainingsbild.

## Struktur

```
src/app.py                 Oberfläche (Tkinter): Erkennung, Konto, Kontoverlauf
docs/app/                  Handy-App (HTML/JS, Modell als ONNX)
scripts/export_web_modell.py   Modell für die Handy-App umwandeln
src/kamera.py              Kamera suchen und öffnen (mit schnellem Check für WLAN-Kameras)
src/fotos_aufnehmen.py     Trainingsfotos aufnehmen (Leertaste = Foto)
src/kamera_finden.py       zeigt, welche Kameranummern funktionieren
train.py                   Training
evaluate.py                Auswertung auf dem Testdatensatz
count.py                   Erkennen und Zählen ohne Oberfläche (Bild oder Kamera)
cashcount/                 gemeinsamer Code (Einstellungen, Zähllogik)
docs/labeling-regeln.md    Regeln fürs Labeln in Roboflow
models/                    trainierte Modelle (nicht im Git)
datasets/                  Roboflow-Exporte (nicht im Git)
runs/                      Trainingsergebnisse, Grafiken (nicht im Git)
```

## Training und Auswertung

```
python train.py --epochs 50
python evaluate.py models/best_v4.pt --data datasets/cashcount_v4/data.yaml
python count.py models/best_v4.pt --quelle bild.jpg
```

Ergebnisse und Grafiken (z. B. `results.png`, `confusion_matrix.png`) liegen in `runs/detect/<name>/`.

Bilder, Datensätze und Modelle gehören nicht ins Repository.
