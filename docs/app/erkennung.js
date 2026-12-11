// Erkennung: Bild vorbereiten, YOLO-Ausgabe in Boxen umrechnen, Scheine zählen.
// Diese Datei enthält nur Rechenlogik (keine Oberfläche) und lässt sich deshalb einzeln testen.

// Reihenfolge der Klassen GENAU wie im Modell. Die App liest sie beim Start aus
// model/modell_416.json (schreibt scripts/export_web_modell.py). Standard = Reihenfolge von v3.
export let KLASSEN = ["10_euro", "20_euro", "50_euro", "5_euro"];
export function setzeKlassen(liste) { KLASSEN = liste; }

export const WERTE = { "5_euro": 5, "10_euro": 10, "20_euro": 20, "50_euro": 50, "100_euro": 100 };

export const EINGABE = 640;        // Standard-Bildgröße (Training); die Handy-App nutzt meist 416 (schneller)
export const CONF = 0.5;           // ab dieser Sicherheit wird ein Schein gezählt
export const IOU = 0.7;            // Überlappung, ab der doppelte Boxen entfernt werden (wie Ultralytics)


/**
 * Bringt ein Kamerabild auf groesse x groesse (Letterbox: Seitenverhältnis bleibt, Rand grau)
 * und wandelt es in das Format, das das Modell erwartet: Float32, RGB, 0..1, [1, 3, groesse, groesse].
 */
export function vorbereiten(quelle, breite, hoehe, canvas, groesse = EINGABE) {
  const EINGABE = groesse;
  const skala = Math.min(EINGABE / breite, EINGABE / hoehe);
  const neuB = Math.round(breite * skala);
  const neuH = Math.round(hoehe * skala);
  const padX = (EINGABE - neuB) / 2;
  const padY = (EINGABE - neuH) / 2;

  canvas.width = EINGABE;
  canvas.height = EINGABE;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(114,114,114)";
  ctx.fillRect(0, 0, EINGABE, EINGABE);
  ctx.drawImage(quelle, padX, padY, neuB, neuH);

  const pixel = ctx.getImageData(0, 0, EINGABE, EINGABE).data;   // RGBA, Zeile für Zeile
  const flaeche = EINGABE * EINGABE;
  const daten = new Float32Array(3 * flaeche);
  for (let i = 0; i < flaeche; i++) {
    daten[i] = pixel[i * 4] / 255;                 // R
    daten[flaeche + i] = pixel[i * 4 + 1] / 255;   // G
    daten[2 * flaeche + i] = pixel[i * 4 + 2] / 255; // B
  }
  return { daten, skala, padX, padY };
}


function iou(a, b) {
  const x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
  const schnitt = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const flaecheA = (a.x2 - a.x1) * (a.y2 - a.y1);
  const flaecheB = (b.x2 - b.x1) * (b.y2 - b.y1);
  return schnitt / (flaecheA + flaecheB - schnitt + 1e-9);
}


/** Non-Maximum-Suppression: von überlappenden Boxen derselben Klasse bleibt die sicherste. */
export function nms(boxen, schwelle = IOU) {
  const sortiert = [...boxen].sort((a, b) => b.sicherheit - a.sicherheit);
  const behalten = [];
  for (const box of sortiert) {
    if (behalten.every((k) => k.klasse !== box.klasse || iou(k, box) < schwelle)) {
      behalten.push(box);
    }
  }
  return behalten;
}


/**
 * Rechnet die Modellausgabe in Boxen im Originalbild um.
 *
 * YOLOv8-Export hat die Form [1, 4 + Klassen, 8400]: pro Spalte cx, cy, b, h, dann die Klassen-Wahrscheinlichkeiten.
 * Zur Sicherheit wird auch die Form [1, N, 6] (x1, y1, x2, y2, sicherheit, klasse) verstanden.
 */
export function auswerten(ausgabe, dims, vorbereitung, conf = CONF, iouSchwelle = IOU) {
  const { skala, padX, padY } = vorbereitung;
  const zurueck = (x, pad) => (x - pad) / skala;
  const boxen = [];

  if (dims.length === 3 && dims[2] === 6 && dims[1] !== KLASSEN.length + 4) {
    // Format mit eingebauter NMS: [1, N, 6]
    for (let i = 0; i < dims[1]; i++) {
      const o = i * 6;
      const sicherheit = ausgabe[o + 4];
      if (sicherheit < conf) continue;
      boxen.push({
        x1: zurueck(ausgabe[o], padX), y1: zurueck(ausgabe[o + 1], padY),
        x2: zurueck(ausgabe[o + 2], padX), y2: zurueck(ausgabe[o + 3], padY),
        klasse: KLASSEN[Math.round(ausgabe[o + 5])], sicherheit,
      });
    }
    return boxen;
  }

  // Standard-Format: [1, 4 + Klassen, Anzahl]
  const anzahlKlassen = dims[1] - 4;
  const n = dims[2];
  for (let i = 0; i < n; i++) {
    let beste = 0, besteKlasse = 0;
    for (let k = 0; k < anzahlKlassen; k++) {
      const wert = ausgabe[(4 + k) * n + i];
      if (wert > beste) { beste = wert; besteKlasse = k; }
    }
    if (beste < conf) continue;
    const cx = ausgabe[i], cy = ausgabe[n + i], b = ausgabe[2 * n + i], h = ausgabe[3 * n + i];
    boxen.push({
      x1: zurueck(cx - b / 2, padX), y1: zurueck(cy - h / 2, padY),
      x2: zurueck(cx + b / 2, padX), y2: zurueck(cy + h / 2, padY),
      klasse: KLASSEN[besteKlasse], sicherheit: beste,
    });
  }
  return nms(boxen, iouSchwelle);
}


/** Zählt die Boxen pro Schein und rechnet die Summe aus. */
export function zaehlen(boxen) {
  const anzahl = Object.fromEntries(Object.keys(WERTE).map((k) => [k, 0]));
  for (const box of boxen) {
    if (box.klasse in anzahl) anzahl[box.klasse] += 1;
  }
  return anzahl;
}

export function summe(anzahl) {
  return Object.entries(anzahl).reduce((s, [k, n]) => s + WERTE[k] * n, 0);
}


/** Median der letzten Zählungen pro Schein -> die Anzeige springt nicht hin und her. */
export function glaetten(verlauf) {
  const ergebnis = {};
  for (const klasse of Object.keys(WERTE)) {
    const werte = verlauf.map((z) => z[klasse]).sort((a, b) => a - b);
    const mitte = Math.floor(werte.length / 2);
    ergebnis[klasse] = werte.length % 2
      ? werte[mitte]
      : Math.round((werte[mitte - 1] + werte[mitte]) / 2);
  }
  return ergebnis;
}
