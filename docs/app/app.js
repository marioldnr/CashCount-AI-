// CashCount AI – Handy-Version
// Kamera -> Modell (läuft per ONNX Runtime direkt im Browser) -> Boxen zählen -> Konto

import {
  CONF, IOU, KLASSEN, WERTE, auswerten, glaetten, setzeKlassen, summe, vorbereiten, zaehlen,
} from "./erkennung.js?v=5";
import * as konto from "./konto.js?v=5";

// Reihenfolge = welches Modell zuerst versucht wird (scripts/export_web_modell.py legt sie an).
// Zu jedem Modell gehört eine .json mit seinen Scheinen; die alten v3-Dateien haben keine.
const MODELLE = [
  { datei: "model/modell_416.onnx", info: "model/modell_416.json", groesse: 416 },
  { datei: "model/modell_640.onnx", info: "model/modell_640.json", groesse: 640 },
  { datei: "model/best_v3_416.onnx", info: null, groesse: 416 },
  { datei: "model/best_v3.onnx", info: null, groesse: 640 },
];
const V3_INFO = { version: "v3", klassen: ["10_euro", "20_euro", "50_euro", "5_euro"] };
const ORT_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const GLAETTUNG_BILDER = 5;   // Handy schafft weniger Bilder pro Sekunde als der Laptop
const FARBEN = {
  "5_euro": "#64748b", "10_euro": "#dc2626", "20_euro": "#2563eb", "50_euro": "#ea580c", "100_euro": "#16a34a",
};

// ---------------------------------------------------------------------------
// Elemente
// ---------------------------------------------------------------------------
const $ = (id) => document.getElementById(id);
const video = $("video");
const boxenCanvas = $("boxen");
const standbild = $("standbild");
const hilfsCanvas = document.createElement("canvas");   // für die 640x640-Vorbereitung

// ---------------------------------------------------------------------------
// Zustand
// ---------------------------------------------------------------------------
let session = null;
let modellGroesse = 640;
let eingefroren = false;
let laeuft = false;
let verlauf = [];
let erkannt = Object.fromEntries(Object.keys(WERTE).map((k) => [k, 0]));

// ---------------------------------------------------------------------------
// Meldungen
// ---------------------------------------------------------------------------
let meldungTimer = null;
function meldung(text, farbe = "") {
  const el = $("meldung");
  el.textContent = text;
  el.className = `meldung ${farbe}`;
  el.hidden = false;
  clearTimeout(meldungTimer);
  meldungTimer = setTimeout(() => { el.hidden = true; }, 2600);
}

function modellStatus(text, klasse) {
  const el = $("modell-status");
  el.textContent = text;
  el.className = `status ${klasse}`;
}

// ---------------------------------------------------------------------------
// Start: Modell laden und Kamera öffnen
// ---------------------------------------------------------------------------
function ladeSkript(src) {
  return new Promise((fertig, fehler) => {
    const skript = document.createElement("script");
    skript.src = src;
    skript.onload = fertig;
    skript.onerror = fehler;
    document.head.appendChild(skript);
  });
}

/** Lädt ONNX Runtime: zuerst die Version mit WebGPU (Grafikchip), sonst die normale. */
async function ladeOrt() {
  try {
    await ladeSkript(ORT_CDN + "ort.webgpu.min.js");
  } catch {
    await ladeSkript(ORT_CDN + "ort.min.js");
  }
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = ORT_CDN;
}

/** Versucht ein Modell zu öffnen und einmal laufen zu lassen. Gibt die Session zurück oder null. */
async function oeffneModell(modell, backend) {
  try {
    const s = await ort.InferenceSession.create(modell.datei, {
      executionProviders: [backend],
      graphOptimizationLevel: "all",
    });
    // Probelauf: manche Handys melden WebGPU, scheitern aber beim Rechnen
    const leer = new Float32Array(3 * modell.groesse * modell.groesse);
    await s.run({ [s.inputNames[0]]: new ort.Tensor("float32", leer, [1, 3, modell.groesse, modell.groesse]) });
    return s;
  } catch (fehler) {
    console.warn(`${modell.datei} mit ${backend} nicht möglich:`, fehler);
    return null;
  }
}

/** Liest die .json zum Modell (Version + Scheine in der Reihenfolge des Modells). */
async function ladeInfo(modell) {
  if (!modell.info) return V3_INFO;
  try {
    const antwort = await fetch(modell.info, { cache: "no-cache" });
    if (!antwort.ok) return null;
    const info = await antwort.json();
    return Array.isArray(info.klassen) ? info : null;
  } catch {
    return null;
  }
}

async function ladeModell() {
  try {
    await ladeOrt();
  } catch (fehler) {
    console.error(fehler);
    modellStatus("Keine Verbindung", "fehler");
    meldung("KI-Bibliothek konnte nicht geladen werden – Internet prüfen.", "rot");
    return;
  }

  const backends = navigator.gpu ? ["webgpu", "wasm"] : ["wasm"];
  for (const modell of MODELLE) {
    const info = await ladeInfo(modell);
    if (!info) continue;   // dieses Modell gibt es nicht
    for (const backend of backends) {
      const s = await oeffneModell(modell, backend);
      if (s) {
        session = s;
        modellGroesse = modell.groesse;
        setzeKlassen(info.klassen);
        baueScheine();
        zeigeZaehlung();
        modellStatus(`${info.version} · ${backend === "webgpu" ? "GPU" : "CPU"} · ${modell.groesse}`, "bereit");
        return;
      }
    }
  }
  modellStatus("Modell fehlt", "fehler");
  meldung("Modell konnte nicht geladen werden (docs/app/model/).", "rot");
}

async function starteKamera() {
  const hinweis = $("kamera-hinweis");
  if (!navigator.mediaDevices?.getUserMedia) {
    hinweis.textContent = window.isSecureContext
      ? "Dieser Browser unterstützt keine Kamera."
      : "Die Kamera funktioniert nur über https:// (oder localhost).";
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    hinweis.hidden = true;
    document.querySelector(".kamera-box").classList.add("laeuft");
  } catch (fehler) {
    console.error(fehler);
    hinweis.textContent = "Kein Zugriff auf die Kamera. Bitte in den Browser-Einstellungen erlauben.";
  }
}

// ---------------------------------------------------------------------------
// Erkennung
// ---------------------------------------------------------------------------
async function erkenneBild() {
  const breite = video.videoWidth, hoehe = video.videoHeight;
  const vorbereitung = vorbereiten(video, breite, hoehe, hilfsCanvas, modellGroesse);
  const eingabe = new ort.Tensor("float32", vorbereitung.daten, [1, 3, modellGroesse, modellGroesse]);
  const ergebnis = await session.run({ [session.inputNames[0]]: eingabe });
  const ausgabe = ergebnis[session.outputNames[0]];
  return auswerten(ausgabe.data, ausgabe.dims, vorbereitung, CONF, IOU);
}

async function schleife() {
  if (laeuft) return;
  laeuft = true;
  while (true) {
    if (!eingefroren && session && video.readyState >= 2 && video.videoWidth) {
      try {
        const boxen = await erkenneBild();
        if (!eingefroren) {          // während der Erkennung könnte eingefroren worden sein
          verlauf.push(zaehlen(boxen));
          if (verlauf.length > GLAETTUNG_BILDER) verlauf.shift();
          erkannt = glaetten(verlauf);
          zeichneBoxen(boxen);
          zeigeZaehlung();
        }
      } catch (fehler) {
        console.error(fehler);
      }
    }
    await new Promise((weiter) => requestAnimationFrame(weiter));
  }
}

function zeichneBoxen(boxen) {
  boxenCanvas.width = video.videoWidth;
  boxenCanvas.height = video.videoHeight;
  const ctx = boxenCanvas.getContext("2d");
  ctx.clearRect(0, 0, boxenCanvas.width, boxenCanvas.height);
  const dicke = Math.max(2, boxenCanvas.width / 250);
  ctx.font = `bold ${Math.round(dicke * 7)}px system-ui, sans-serif`;
  ctx.textBaseline = "top";

  for (const box of boxen) {
    const farbe = FARBEN[box.klasse] || "#16a34a";
    ctx.strokeStyle = farbe;
    ctx.lineWidth = dicke;
    ctx.strokeRect(box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1);

    const text = `${WERTE[box.klasse]} €  ${Math.round(box.sicherheit * 100)} %`;
    const tb = ctx.measureText(text).width + dicke * 4;
    const th = dicke * 10;
    const y = Math.max(0, box.y1 - th);
    ctx.fillStyle = farbe;
    ctx.fillRect(box.x1, y, tb, th);
    ctx.fillStyle = "white";
    ctx.fillText(text, box.x1 + dicke * 2, y + dicke * 1.5);
  }
}

// ---------------------------------------------------------------------------
// Anzeige
// ---------------------------------------------------------------------------
function baueScheine() {
  const ziel = $("scheine");
  ziel.innerHTML = "";
  // nur Scheine, die das geladene Modell kennt, sortiert nach Wert
  const sichtbar = Object.keys(WERTE)
    .filter((k) => KLASSEN.includes(k))
    .sort((a, b) => WERTE[a] - WERTE[b]);
  ziel.style.gridTemplateColumns = `repeat(${sichtbar.length}, 1fr)`;
  for (const klasse of sichtbar) {
    const el = document.createElement("div");
    el.className = "schein";
    el.id = `schein-${klasse}`;
    el.innerHTML = `<div class="wert">${WERTE[klasse]} €</div><div class="anzahl">0</div>`;
    ziel.appendChild(el);
  }
}

function zeigeZaehlung() {
  for (const [klasse, anzahl] of Object.entries(erkannt)) {
    const el = $(`schein-${klasse}`);
    if (!el) continue;   // Schein, den das Modell nicht kennt
    el.querySelector(".anzahl").textContent = anzahl;
    el.classList.toggle("aktiv", anzahl > 0);
  }
  const s = summe(erkannt);
  $("summe").textContent = `${s} €`;
  $("btn-einzahlen").textContent = s > 0 ? `+ ${s} € einzahlen` : "Einzahlen";
}

function zeigeKonto() {
  $("kontostand").textContent = `${konto.euro(konto.kontostand())} €`;

  const liste = $("verlauf");
  liste.innerHTML = "";
  const alle = konto.buchungen().slice().reverse();
  if (!alle.length) {
    liste.innerHTML = `<li class="leer">Noch keine Buchungen</li>`;
    return;
  }
  for (const b of alle) {
    const li = document.createElement("li");
    const datum = new Date(b.zeit).toLocaleString("de-DE", {
      day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit",
    });
    const plus = b.betragCent > 0;
    li.innerHTML = `
      <div><div class="text"></div><div class="datum">${datum} · ${b.art}</div></div>
      <div class="betrag ${plus ? "plus" : "minus"}">${plus ? "+" : ""}${konto.euro(b.betragCent)} €</div>`;
    li.querySelector(".text").textContent = b.beschreibung;   // textContent: Eingaben sicher anzeigen
    liste.appendChild(li);
  }
}

// ---------------------------------------------------------------------------
// Aktionen
// ---------------------------------------------------------------------------
function umschaltenEinfrieren() {
  eingefroren = !eingefroren;
  if (eingefroren && video.videoWidth) {
    // aktuelles Bild festhalten
    standbild.width = video.videoWidth;
    standbild.height = video.videoHeight;
    standbild.getContext("2d").drawImage(video, 0, 0);
    standbild.hidden = false;
  } else {
    standbild.hidden = true;
    verlauf = [];
  }
  $("eingefroren-badge").hidden = !eingefroren;
  $("btn-einfrieren").textContent = eingefroren ? "Weiter" : "Einfrieren";
}

function einzahlen() {
  const s = summe(erkannt);
  if (s <= 0) {
    meldung("Keine Scheine erkannt – nichts zum Einzahlen.");
    return;
  }
  konto.buchen("Einzahlung", "Kamera (Handy)", s * 100, { ...erkannt });
  zeigeKonto();
  meldung(`${s},00 € eingezahlt`, "gruen");
}

function ausgeben(ereignis) {
  ereignis.preventDefault();
  const cent = konto.centAusText($("eingabe-betrag").value);
  if (cent === null || cent <= 0) {
    meldung("Bitte einen gültigen Betrag eingeben, z. B. 12,50.", "rot");
    return;
  }
  const stand = konto.kontostand();
  if (cent > stand) {
    meldung(`Nicht genug Geld auf dem Konto (${konto.euro(stand)} €).`, "rot");
    return;
  }
  const zweck = $("eingabe-zweck").value.trim() || "Ausgabe";
  konto.buchen("Ausgabe", zweck, -cent, null);
  $("eingabe-betrag").value = "";
  $("eingabe-zweck").value = "";
  document.activeElement?.blur();   // Tastatur schließen
  zeigeKonto();
  meldung(`${konto.euro(cent)} € ausgegeben (${zweck})`, "gruen");
}

function csvHerunterladen() {
  if (!konto.buchungen().length) {
    meldung("Noch keine Buchungen.");
    return;
  }
  const datei = new Blob([konto.csv()], { type: "text/csv;charset=utf-8" });
  const link = document.createElement("a");
  const heute = new Date().toISOString().slice(0, 10).replace(/-/g, "");
  link.href = URL.createObjectURL(datei);
  link.download = `cashcount_konto_${heute}.csv`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function zuruecksetzen() {
  if (!confirm("Wirklich alle Buchungen löschen? Das kann nicht rückgängig gemacht werden.")) return;
  konto.zuruecksetzen();
  zeigeKonto();
  meldung("Konto zurückgesetzt.");
}

function wechsleAnsicht(id) {
  document.querySelectorAll(".ansicht").forEach((a) => a.classList.toggle("aktiv", a.id === id));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("aktiv", t.dataset.ansicht === id));
  if (id === "ansicht-konto") zeigeKonto();
}

// ---------------------------------------------------------------------------
// Los geht's
// ---------------------------------------------------------------------------
baueScheine();
zeigeZaehlung();
zeigeKonto();

$("btn-einfrieren").addEventListener("click", umschaltenEinfrieren);
$("bild").addEventListener("click", umschaltenEinfrieren);   // aufs Kamerabild tippen
$("btn-einzahlen").addEventListener("click", einzahlen);
$("form-ausgabe").addEventListener("submit", ausgeben);
$("btn-csv").addEventListener("click", csvHerunterladen);
$("btn-reset").addEventListener("click", zuruecksetzen);
document.querySelectorAll(".tab").forEach((t) =>
  t.addEventListener("click", () => wechsleAnsicht(t.dataset.ansicht)));

starteKamera();
ladeModell().then(schleife);
