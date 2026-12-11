"""CashCount AI - Oberfläche zum Erkennen und Zählen von Euro-Scheinen.

Starten (im Projektordner, mit aktiver venv):
    python src/app.py

Funktionen:
    - Live-Erkennung und Zählung der Scheine
    - Kamera auswählen (Webcam / Handy USB / Handy WLAN)
    - Modell auswählen (alle .pt-Dateien im Ordner models/) -> Modelle vergleichen
    - Bild hochladen: ein gespeichertes Foto auswerten statt Kamerabild
    - Geglättete Anzeige (Median über die letzten Bilder, kein Flackern)
    - Konto: gezählte Scheine einzahlen, Ausgaben abziehen
      -> jede Buchung landet in protokoll/konto.csv
    - Kontoverlauf: eigenes Fenster mit Tabelle, dort auch CSV herunterladen
    - Unsichere Bilder sammeln (an/aus): Bilder, bei denen die KI unsicher ist,
      landen in unsichere_bilder/ (für die nächste Trainingsrunde)
"""

import csv
import shutil
import statistics
import time
import tkinter as tk
from collections import deque
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO

from kamera import finde_kamera, kamera_liste, oeffne_quelle

# ---------------------------------------------------------------------------
# Einstellungen
# ---------------------------------------------------------------------------
PROJEKT = Path(__file__).resolve().parent.parent
MODELL_ORDNER = PROJEKT / "models"
STANDARD_MODELL = "best_v4.pt"   # v4: 5, 10, 20, 50 und 100 € (wird beim Start ausgewählt, falls vorhanden)
CONF = 0.5           # Ab dieser Sicherheit wird ein Schein gezählt (0 bis 1)
BILD_BREITE = 760    # Breite des Kamerabilds in der Oberfläche (Pixel)
LETZTE_BUCHUNGEN = 3   # so viele Buchungen stehen in der Seitenleiste

# Aussehen
SCHRIFT = "Segoe UI"
FARBE_HINTERGRUND = "#eef1f5"
FARBE_KARTE = "#ffffff"
FARBE_KOPF = "#1e293b"
FARBE_TEXT = "#0f172a"
FARBE_GRAU = "#64748b"
FARBE_LINIE = "#e2e8f0"
FARBE_GRUEN = "#16a34a"
FARBE_ROT = "#dc2626"
FARBE_BLAU = "#2563eb"

# Glättung: Anzahl wird über so viele Bilder gemittelt (Median)
GLAETTUNG_BILDER = 10

# Konto (CSV, mit Semikolon und Komma -> lässt sich direkt in deutschem Excel öffnen)
KONTO_DATEI = PROJEKT / "protokoll" / "konto.csv"

# Unsichere Bilder: Erkennungen zwischen UNSICHER_MIN und CONF gelten als unsicher
UNSICHER_MIN = 0.3
UNSICHER_ORDNER = PROJEKT / "unsichere_bilder"
UNSICHER_ABSTAND_S = 2.0   # höchstens ein Bild alle 2 Sekunden speichern
UNSICHER_SAMMELN_START = False   # beim Start aus - nur bei Bedarf in der App anhaken

# Alle Scheine, die irgendein Modell kennen könnte.
# Kennt das gewählte Modell einen Schein nicht, wird er mit "–" angezeigt.
WERTE = {"5_euro": 5, "10_euro": 10, "20_euro": 20, "50_euro": 50,
         "100_euro": 100, "200_euro": 200}

KONTO_SPALTEN = (["Datum", "Uhrzeit", "Art", "Beschreibung"]
                 + [f"{wert} €" for wert in WERTE.values()]
                 + ["Betrag (€)", "Kontostand (€)"])


def lade_bild(pfad):
    """Liest ein Bild ein - funktioniert auch mit Umlauten im Pfad (cv2.imread nicht)."""
    daten = np.fromfile(pfad, dtype=np.uint8)
    return cv2.imdecode(daten, cv2.IMREAD_COLOR)


def euro_text(betrag):
    """12.5 -> '12,50' (deutsches Format, wie Excel es erwartet)."""
    return f"{betrag:.2f}".replace(".", ",")


def euro_zahl(text):
    """'12,50' oder '12.50' oder '12' -> 12.5. Wirft ValueError bei Unsinn."""
    return float(text.strip().replace("€", "").replace(" ", "").replace(",", "."))


class CashCountApp:
    def __init__(self, root):
        self.root = root
        self.root.title("CashCount AI")

        # Zustand
        self.modus = "kamera"          # "kamera" oder "bild" (hochgeladenes Foto)
        self.eingefroren = False
        self.letztes_bild = None       # letztes ausgewertetes Bild (für Modellwechsel)
        self.erkannt = {klasse: 0 for klasse in WERTE}
        self.verlauf = deque(maxlen=GLAETTUNG_BILDER)   # letzte Zählungen
        self._foto = None  # Referenz aufs Bild halten, sonst verschwindet es
        self.konto_fenster = None

        self.sammeln_var = tk.BooleanVar(value=UNSICHER_SAMMELN_START)
        self.unsicher_anzahl = 0
        self._letztes_unsicher = 0.0

        # Modelle im Ordner models/ suchen
        self.modelle = sorted(p.name for p in MODELL_ORDNER.glob("*.pt"))
        if not self.modelle:
            raise RuntimeError(f"Kein Modell (.pt) in {MODELL_ORDNER} gefunden.")
        start_modell = STANDARD_MODELL if STANDARD_MODELL in self.modelle else self.modelle[-1]
        self.modell_name = start_modell
        self.model = YOLO(str(MODELL_ORDNER / start_modell))

        self._baue_oberflaeche()
        self.modell_var.set(start_modell)

        # Kamera automatisch suchen - wenn keine da ist, kann man trotzdem Bilder hochladen
        try:
            self.cap, kamera_name = finde_kamera()
            self.kamera_var.set(kamera_name)
        except RuntimeError:
            self.cap = None
            self._status("Keine Kamera gefunden - Kamera auswählen oder Bild hochladen.", "orange")

        self._zeige_zaehlung()
        self._zeige_kontostand()
        self.root.protocol("WM_DELETE_WINDOW", self.beenden)
        # Leertaste = Einfrieren. Knöpfe und Häkchen sollen die Leertaste NICHT abfangen
        # (sonst würde z. B. "Einzahlen" ein zweites Mal ausgelöst).
        for klasse in ("TButton", "TCheckbutton", "TCombobox"):
            self.root.unbind_class(klasse, "<Key-space>")
        self.root.bind("<space>", self._leertaste)
        # Klick irgendwohin (außer in ein Eingabefeld) -> Tastatur zurück ans Hauptfenster
        self.root.bind_all("<Button-1>", self._klick_irgendwo, add="+")
        self.root.focus_force()
        self.aktualisiere()

    # -----------------------------------------------------------------------
    # Aufbau der Oberfläche
    # -----------------------------------------------------------------------
    def _baue_stile(self):
        """Farben und Schriften an einer Stelle - hier kann man das Aussehen anpassen."""
        self.root.configure(bg=FARBE_HINTERGRUND)
        style = ttk.Style()
        style.theme_use("clam")   # "clam" lässt sich am besten einfärben

        style.configure(".", background=FARBE_HINTERGRUND, foreground=FARBE_TEXT,
                        font=(SCHRIFT, 10))

        # Kopfzeile (dunkel)
        style.configure("Kopf.TFrame", background=FARBE_KOPF)
        style.configure("KopfTitel.TLabel", background=FARBE_KOPF, foreground="white",
                        font=(SCHRIFT, 18, "bold"))
        style.configure("Kopf.TLabel", background=FARBE_KOPF, foreground="#cbd5e1")
        style.configure("Kopf.TCheckbutton", background=FARBE_KOPF, foreground="white")
        style.map("Kopf.TCheckbutton", background=[("active", FARBE_KOPF)])

        # Karten (weiße Kästen)
        style.configure("Karte.TFrame", background=FARBE_KARTE)
        style.configure("Karte.TLabel", background=FARBE_KARTE)
        style.configure("KarteTitel.TLabel", background=FARBE_KARTE, foreground=FARBE_GRAU,
                        font=(SCHRIFT, 9, "bold"))
        style.configure("Schein.TLabel", background=FARBE_KARTE, font=(SCHRIFT, 12))
        style.configure("ScheinAnzahl.TLabel", background=FARBE_KARTE, font=(SCHRIFT, 12, "bold"))
        style.configure("ScheinAus.TLabel", background=FARBE_KARTE, foreground="#cbd5e1",
                        font=(SCHRIFT, 12))
        style.configure("Summe.TLabel", background=FARBE_KARTE, font=(SCHRIFT, 20, "bold"))
        style.configure("Kontostand.TLabel", background=FARBE_KARTE, font=(SCHRIFT, 22, "bold"))
        style.configure("Klein.TLabel", background=FARBE_KARTE, foreground=FARBE_GRAU,
                        font=(SCHRIFT, 9))
        style.configure("Bild.TLabel", background="#0f172a", foreground="#94a3b8",
                        font=(SCHRIFT, 14), anchor="center")
        style.configure("TSeparator", background="#e2e8f0")

        # Buttons
        def knopf(name, farbe, hover, text="white"):
            style.configure(name, background=farbe, foreground=text, borderwidth=0,
                            focusthickness=0, padding=(10, 8), font=(SCHRIFT, 10, "bold"))
            style.map(name, background=[("active", hover), ("disabled", "#e2e8f0")])

        knopf("Gruen.TButton", FARBE_GRUEN, "#15803d")
        knopf("Rot.TButton", FARBE_ROT, "#b91c1c")
        knopf("Blau.TButton", FARBE_BLAU, "#1d4ed8")
        knopf("Hell.TButton", "#e2e8f0", "#cbd5e1", text=FARBE_TEXT)

        style.configure("TEntry", padding=5)
        style.configure("TCombobox", padding=4)

        # Tabelle im Kontoverlauf
        style.configure("Treeview", rowheight=26, background=FARBE_KARTE,
                        fieldbackground=FARBE_KARTE)
        style.configure("Treeview.Heading", font=(SCHRIFT, 9, "bold"), background="#e2e8f0")

    def _karte(self, eltern, titel):
        """Weißer Kasten mit kleiner grauer Überschrift. Gibt den Inhaltsbereich zurück."""
        karte = ttk.Frame(eltern, style="Karte.TFrame", padding=12)
        karte.pack(fill="x", pady=(0, 12))
        ttk.Label(karte, text=titel.upper(), style="KarteTitel.TLabel").pack(anchor="w")
        inhalt = ttk.Frame(karte, style="Karte.TFrame")
        inhalt.pack(fill="x", pady=(8, 0))
        return inhalt

    def _baue_oberflaeche(self):
        self._baue_stile()
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        # ===================================================================
        # Oben: Kopfzeile mit Titel und allen Einstellungen
        # ===================================================================
        kopf = ttk.Frame(self.root, style="Kopf.TFrame", padding=(18, 12))
        kopf.grid(row=0, column=0, columnspan=2, sticky="ew")

        ttk.Label(kopf, text="CashCount AI", style="KopfTitel.TLabel").pack(side="left")

        einstellungen = ttk.Frame(kopf, style="Kopf.TFrame")
        einstellungen.pack(side="right")

        ttk.Label(einstellungen, text="Kamera", style="Kopf.TLabel").pack(side="left")
        self.kamera_var = tk.StringVar()
        kamera_auswahl = ttk.Combobox(
            einstellungen, textvariable=self.kamera_var, values=list(kamera_liste()),
            state="readonly", width=13,
        )
        kamera_auswahl.pack(side="left", padx=(6, 18))
        kamera_auswahl.bind("<<ComboboxSelected>>", self.wechsle_kamera)

        ttk.Label(einstellungen, text="Modell", style="Kopf.TLabel").pack(side="left")
        self.modell_var = tk.StringVar()
        modell_auswahl = ttk.Combobox(
            einstellungen, textvariable=self.modell_var, values=self.modelle,
            state="readonly", width=12,
        )
        modell_auswahl.pack(side="left", padx=(6, 18))
        modell_auswahl.bind("<<ComboboxSelected>>", self.wechsle_modell)

        ttk.Button(einstellungen, text="Bild hochladen", style="Blau.TButton",
                   command=self.lade_bild_hoch).pack(side="left", padx=(0, 18))

        ttk.Checkbutton(
            einstellungen, text="Unsichere Bilder sammeln", style="Kopf.TCheckbutton",
            variable=self.sammeln_var, command=self._sammeln_umgeschaltet,
        ).pack(side="left")
        self.unsicher_var = tk.StringVar(value="(0)")
        ttk.Label(einstellungen, textvariable=self.unsicher_var, style="Kopf.TLabel").pack(
            side="left", padx=(4, 0)
        )

        # ===================================================================
        # Links: Kamerabild mit Einfrieren-Button und Statuszeile
        # ===================================================================
        links = ttk.Frame(self.root, style="Karte.TFrame", padding=12)
        links.grid(row=1, column=0, sticky="nsew", padx=(18, 12), pady=18)

        self.bild_label = ttk.Label(
            links, style="Bild.TLabel",
            text="Kein Kamerabild\n\nOben eine Kamera auswählen oder ein Bild hochladen",
            justify="center",
        )
        self.bild_label.pack(fill="both", expand=True)
        self.bild_label.bind("<Button-1>", self._bild_klick)   # aufs Bild klicken = Einfrieren

        unter_bild = ttk.Frame(links, style="Karte.TFrame")
        unter_bild.pack(fill="x", pady=(10, 0))

        self.einfrieren_button = ttk.Button(
            unter_bild, text="Einfrieren", style="Hell.TButton",
            command=self.umschalten_einfrieren, width=18,
        )
        self.leertaste_hinweis = ttk.Label(
            unter_bild, text="(Leertaste oder aufs Bild klicken)", style="Klein.TLabel"
        )
        # Nur sichtbar, wenn ein hochgeladenes Bild angezeigt wird
        self.kamera_button = ttk.Button(
            unter_bild, text="Zurück zur Kamera", style="Blau.TButton",
            command=self.zurueck_zur_kamera,
        )

        self.status_label = tk.Label(unter_bild, text="", bg=FARBE_KARTE, fg=FARBE_TEXT,
                                     font=(SCHRIFT, 10))
        self.status_label.pack(side="right")
        self._zeige_knoepfe()

        # ===================================================================
        # Rechts: Seitenleiste mit allem rund ums Geld
        # ===================================================================
        seite = ttk.Frame(self.root)
        seite.grid(row=1, column=1, sticky="ns", padx=(0, 18), pady=18)

        # --- Karte: Erkannte Scheine (2 Spalten, nur Scheine, die das Modell kennt) ---
        erkannt = self._karte(seite, "Erkannte Scheine")
        self.scheine_raster = ttk.Frame(erkannt, style="Karte.TFrame")
        self.scheine_raster.pack(fill="x")
        self.scheine_raster.columnconfigure((0, 1), weight=1, uniform="schein")
        self.zeilen = {}
        for klasse, wert in WERTE.items():
            rahmen = tk.Frame(self.scheine_raster, bg=FARBE_KARTE,
                              highlightthickness=1, highlightbackground=FARBE_LINIE)
            tk.Label(rahmen, text=f"{wert} €", bg=FARBE_KARTE, fg=FARBE_GRAU,
                     font=(SCHRIFT, 11)).pack(side="left", padx=(10, 0), pady=5)
            anzahl = tk.Label(rahmen, text="0", bg=FARBE_KARTE, fg=FARBE_TEXT,
                              font=(SCHRIFT, 15, "bold"))
            anzahl.pack(side="right", padx=(0, 10), pady=5)
            self.zeilen[klasse] = (rahmen, anzahl)
        self._sichtbare_scheine = None

        summe_zeile = ttk.Frame(erkannt, style="Karte.TFrame")
        summe_zeile.pack(fill="x", pady=(10, 0))
        ttk.Label(summe_zeile, text="Summe", style="Schein.TLabel").pack(side="left")
        self.summe_var = tk.StringVar(value="0 €")
        ttk.Label(summe_zeile, textvariable=self.summe_var, style="Summe.TLabel").pack(side="right")

        self.einzahlen_button = ttk.Button(
            erkannt, text="Einzahlen", style="Gruen.TButton", command=self.einzahlen
        )
        self.einzahlen_button.pack(fill="x", pady=(10, 0))

        # --- Karte: Konto (Kontostand, letzte Buchungen, Geld ausgeben) ---
        konto = self._karte(seite, "Konto")
        self.kontostand_var = tk.StringVar(value="0,00 €")
        ttk.Label(konto, textvariable=self.kontostand_var, style="Kontostand.TLabel").pack(anchor="w")

        ttk.Label(konto, text="Letzte Buchungen", style="Klein.TLabel").pack(anchor="w", pady=(6, 2))
        liste = ttk.Frame(konto, style="Karte.TFrame")
        liste.pack(fill="x")
        liste.columnconfigure(0, weight=1)
        self.letzte_buchungen = []
        for i in range(LETZTE_BUCHUNGEN):
            text = tk.Label(liste, text="", bg=FARBE_KARTE, fg=FARBE_TEXT,
                            font=(SCHRIFT, 10), anchor="w")
            text.grid(row=i, column=0, sticky="ew")
            betrag = tk.Label(liste, text="", bg=FARBE_KARTE, font=(SCHRIFT, 10, "bold"))
            betrag.grid(row=i, column=1, sticky="e")
            self.letzte_buchungen.append((text, betrag))

        ttk.Separator(konto).pack(fill="x", pady=10)

        formular = ttk.Frame(konto, style="Karte.TFrame")
        formular.pack(fill="x")
        formular.columnconfigure(1, weight=1)
        ttk.Label(formular, text="Betrag (€)", style="Karte.TLabel").grid(row=0, column=0, sticky="w")
        self.betrag_eingabe = ttk.Entry(formular, width=14)
        self.betrag_eingabe.grid(row=0, column=1, sticky="ew", pady=2, padx=(10, 0))
        ttk.Label(formular, text="Wofür", style="Karte.TLabel").grid(row=1, column=0, sticky="w")
        self.zweck_eingabe = ttk.Entry(formular, width=14)
        self.zweck_eingabe.grid(row=1, column=1, sticky="ew", pady=2, padx=(10, 0))

        knoepfe = ttk.Frame(konto, style="Karte.TFrame")
        knoepfe.pack(fill="x", pady=(10, 0))
        knoepfe.columnconfigure((0, 1), weight=1, uniform="knopf")
        ttk.Button(knoepfe, text="Ausgeben", style="Rot.TButton", command=self.ausgeben).grid(
            row=0, column=0, sticky="ew", padx=(0, 4)
        )
        ttk.Button(knoepfe, text="Kontoverlauf", style="Hell.TButton",
                   command=self.oeffne_konto).grid(row=0, column=1, sticky="ew", padx=(4, 0))

        # Enter im Betrag- oder Wofür-Feld = Ausgeben
        self.betrag_eingabe.bind("<Return>", lambda e: self.ausgeben())
        self.zweck_eingabe.bind("<Return>", lambda e: self.ausgeben())

    def _status(self, text, farbe="black"):
        farben = {"green": FARBE_GRUEN, "red": FARBE_ROT, "orange": "#d97706", "black": FARBE_TEXT}
        self.status_label.configure(text=text, fg=farben.get(farbe, farbe))

    # -----------------------------------------------------------------------
    # Erkennung
    # -----------------------------------------------------------------------
    def _analysiere(self, frame):
        """Wertet ein Bild aus. Gibt (Ergebnis zum Anzeigen, Zählung, unsicher?) zurück."""
        # Mit niedriger Schwelle erkennen, damit wir auch unsichere Treffer sehen
        result = self.model(frame, conf=UNSICHER_MIN, verbose=False)[0]
        konfidenzen = result.boxes.conf

        # Nur sichere Erkennungen zählen und anzeigen
        sicher = result[konfidenzen >= CONF]
        zaehlung = {klasse: 0 for klasse in WERTE}
        for box in sicher.boxes:
            klasse = self.model.names[int(box.cls)]
            if klasse in zaehlung:
                zaehlung[klasse] += 1

        unsicher = bool((konfidenzen < CONF).any())
        return sicher, zaehlung, unsicher

    def _werte_einzelbild_aus(self, frame):
        """Für Standbilder (hochgeladenes Foto, Modellwechsel): ohne Glättung."""
        sicher, zaehlung, _ = self._analysiere(frame)
        self.verlauf.clear()
        self.erkannt = zaehlung
        self._zeige_bild(sicher.plot())
        self._zeige_zaehlung()

    def aktualisiere(self):
        if self.modus == "kamera" and not self.eingefroren and self.cap is not None:
            ok, frame = self.cap.read()
            if ok:
                self.letztes_bild = frame
                sicher, zaehlung, unsicher = self._analysiere(frame)

                # Glätten: Median der letzten Bilder -> kein Flackern
                self.verlauf.append(zaehlung)
                self.erkannt = {
                    klasse: round(statistics.median(z[klasse] for z in self.verlauf))
                    for klasse in WERTE
                }

                # Unsichere Treffer? -> Originalbild speichern
                if unsicher and self.sammeln_var.get():
                    self._speichere_unsicheres_bild(frame)

                self._zeige_bild(sicher.plot())
                self._zeige_zaehlung()

        self.root.after(15, self.aktualisiere)

    def _zeige_bild(self, bild_bgr):
        bild_rgb = cv2.cvtColor(bild_bgr, cv2.COLOR_BGR2RGB)
        hoehe, breite = bild_rgb.shape[:2]
        # nicht höher als der Bildschirm erlaubt (Platz für Kopfzeile und Knöpfe lassen)
        max_hoehe = max(240, self.root.winfo_screenheight() - 260)
        skala = min(BILD_BREITE / breite, max_hoehe / hoehe)
        bild = Image.fromarray(bild_rgb).resize((int(breite * skala), int(hoehe * skala)))
        self._foto = ImageTk.PhotoImage(bild)
        self.bild_label.configure(image=self._foto, text="")

    def _bekannte_klassen(self):
        return set(self.model.names.values())

    def _zeige_zaehlung(self):
        bekannt = self._bekannte_klassen()
        sichtbar = [klasse for klasse in WERTE if klasse in bekannt]
        if sichtbar != self._sichtbare_scheine:
            # Nur Scheine anzeigen, die das gewählte Modell kennt (neu anordnen bei Modellwechsel)
            for rahmen, _ in self.zeilen.values():
                rahmen.grid_remove()
            for i, klasse in enumerate(sichtbar):
                self.zeilen[klasse][0].grid(row=i // 2, column=i % 2, sticky="ew", padx=3, pady=3)
            self._sichtbare_scheine = sichtbar

        for klasse in sichtbar:
            rahmen, anzahl = self.zeilen[klasse]
            n = self.erkannt[klasse]
            anzahl.configure(text=str(n))
            rahmen.configure(highlightbackground=FARBE_GRUEN if n else FARBE_LINIE)

        summe = self._summe()
        self.summe_var.set(f"{summe} €")
        self.einzahlen_button.configure(
            text=f"+ {summe} € einzahlen" if summe > 0 else "Einzahlen"
        )

    def _summe(self):
        return sum(WERTE[klasse] * anzahl for klasse, anzahl in self.erkannt.items())

    # -----------------------------------------------------------------------
    # Kamera, Modell, Bild hochladen
    # -----------------------------------------------------------------------
    def wechsle_kamera(self, event=None):
        self.root.focus_set()   # Tastatur zurück, damit die Leertaste wieder geht
        name = self.kamera_var.get()
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        self._status(f"Verbinde mit {name} ...", "black")
        self.root.update_idletasks()

        self.cap = oeffne_quelle(kamera_liste()[name])
        if self.cap is None:
            self._status(f"{name} nicht erreichbar.", "red")
            return

        # Zurück in den Live-Modus
        self.modus = "kamera"
        self.eingefroren = False
        self.verlauf.clear()
        self._zeige_knoepfe()
        self._status(f"Kamera: {name}", "green")

    def wechsle_modell(self, event=None):
        self.root.focus_set()
        name = self.modell_var.get()
        if name == self.modell_name:
            return
        self._status(f"Lade Modell {name} ...", "black")
        self.root.update_idletasks()

        self.model = YOLO(str(MODELL_ORDNER / name))
        self.modell_name = name
        self.verlauf.clear()

        # Steht gerade ein Bild (hochgeladen oder eingefroren)? -> mit neuem Modell neu auswerten.
        # So kann man dasselbe Bild mit verschiedenen Modellen vergleichen.
        if (self.modus == "bild" or self.eingefroren) and self.letztes_bild is not None:
            self._werte_einzelbild_aus(self.letztes_bild)
        else:
            self._zeige_zaehlung()
        self._status(f"Modell: {name}", "green")

    def lade_bild_hoch(self):
        pfad = filedialog.askopenfilename(
            parent=self.root,
            title="Bild auswählen",
            filetypes=[("Bilder", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Alle Dateien", "*.*")],
        )
        if not pfad:   # Dialog abgebrochen
            return

        frame = lade_bild(pfad)
        if frame is None:
            self._status("Bild konnte nicht gelesen werden.", "red")
            return

        self.modus = "bild"
        self.letztes_bild = frame
        self._werte_einzelbild_aus(frame)
        self._zeige_knoepfe()
        self._status(f"Bild: {Path(pfad).name}", "green")

    # -----------------------------------------------------------------------
    # Unsichere Bilder sammeln
    # -----------------------------------------------------------------------
    def _sammeln_umgeschaltet(self):
        if self.sammeln_var.get():
            self._status(f"Unsichere Bilder werden gesammelt -> {UNSICHER_ORDNER.name}/", "green")
        else:
            self._status("Sammeln unsicherer Bilder ausgeschaltet.", "black")

    def _speichere_unsicheres_bild(self, frame):
        jetzt = time.time()
        if jetzt - self._letztes_unsicher < UNSICHER_ABSTAND_S:
            return
        self._letztes_unsicher = jetzt

        UNSICHER_ORDNER.mkdir(parents=True, exist_ok=True)
        name = UNSICHER_ORDNER / f"unsicher_{datetime.now():%Y%m%d_%H%M%S}.jpg"
        cv2.imwrite(str(name), frame)   # Originalbild ohne Kästen
        self.unsicher_anzahl += 1
        self.unsicher_var.set(f"({self.unsicher_anzahl})")

    # -----------------------------------------------------------------------
    # Einfrieren
    # -----------------------------------------------------------------------
    def _zeige_knoepfe(self):
        """Unter dem Bild: beim hochgeladenen Bild "Zurück zur Kamera", sonst "Einfrieren"."""
        if self.modus == "bild":
            self.einfrieren_button.pack_forget()
            self.leertaste_hinweis.pack_forget()
            self.kamera_button.pack(side="left")
        else:
            self.kamera_button.pack_forget()
            self.einfrieren_button.pack(side="left")
            self.leertaste_hinweis.pack(side="left", padx=(8, 0))
            self.einfrieren_button.configure(text="Weiter" if self.eingefroren else "Einfrieren")

    def zurueck_zur_kamera(self):
        self.modus = "kamera"
        self.eingefroren = False
        self.verlauf.clear()
        self._zeige_knoepfe()
        if self.cap is None:
            self._status("Keine Kamera aktiv - bitte oben eine Kamera auswählen.", "orange")
        else:
            self._status("Zurück zur Kamera.", "green")

    def umschalten_einfrieren(self):
        if self.modus == "bild":
            self.zurueck_zur_kamera()
            return
        self.eingefroren = not self.eingefroren
        self._zeige_knoepfe()

    def _bild_klick(self, event):
        if self.modus == "kamera":
            self.umschalten_einfrieren()

    def _klick_irgendwo(self, event):
        """Klick ins Hauptfenster (nicht in ein Eingabefeld/Auswahlfeld) -> Leertaste geht wieder."""
        widget = event.widget
        if not hasattr(widget, "winfo_toplevel"):
            return   # z. B. die aufgeklappte Liste einer Auswahl
        if isinstance(widget, (ttk.Entry, tk.Entry, ttk.Combobox)):
            return
        if widget.winfo_toplevel() is self.root:
            self.root.focus_set()

    def _leertaste(self, event):
        # Beim Tippen in "Betrag" oder "Wofür" soll die Leertaste nicht einfrieren
        if isinstance(event.widget, (ttk.Entry, tk.Entry)):
            return
        self.umschalten_einfrieren()
        return "break"

    # -----------------------------------------------------------------------
    # Konto
    # -----------------------------------------------------------------------
    def _lese_konto(self):
        """Alle Buchungen aus der CSV als Liste von Zeilen (ohne Kopfzeile)."""
        if not KONTO_DATEI.exists():
            return []
        with open(KONTO_DATEI, newline="", encoding="utf-8-sig") as datei:
            return list(csv.reader(datei, delimiter=";"))[1:]

    def _kontostand(self):
        """Kontostand = Summe aller Beträge (Einzahlungen +, Ausgaben -)."""
        spalte = KONTO_SPALTEN.index("Betrag (€)")
        return round(sum(euro_zahl(zeile[spalte]) for zeile in self._lese_konto()), 2)

    def _zeige_kontostand(self):
        try:
            stand = self._kontostand()
        except (ValueError, IndexError):
            self.kontostand_var.set("? (CSV fehlerhaft)")
            return
        self.kontostand_var.set(f"{euro_text(stand)} €")

        # Letzte Buchungen in der Seitenleiste (neueste oben)
        letzte = self._lese_konto()[-LETZTE_BUCHUNGEN:][::-1]
        i_datum = KONTO_SPALTEN.index("Datum")
        i_text = KONTO_SPALTEN.index("Beschreibung")
        i_betrag = KONTO_SPALTEN.index("Betrag (€)")
        for i, (text, betrag) in enumerate(self.letzte_buchungen):
            if i < len(letzte):
                zeile = letzte[i]
                wert = zeile[i_betrag]
                ist_ausgabe = wert.startswith("-")
                beschreibung = zeile[i_text]
                if len(beschreibung) > 22:
                    beschreibung = beschreibung[:21] + "…"
                text.configure(text=f"{zeile[i_datum][:6]}  {beschreibung}")
                betrag.configure(text=(wert if ist_ausgabe else f"+{wert}") + " €",
                                 fg=FARBE_ROT if ist_ausgabe else FARBE_GRUEN)
            else:
                text.configure(text="–" if i == 0 and not letzte else "")
                betrag.configure(text="")

    def _buche(self, art, beschreibung, betrag, scheine):
        """Schreibt eine Buchung in die CSV. betrag: + für Einzahlung, - für Ausgabe.

        scheine: {klasse: anzahl} bei Einzahlungen, sonst None.
        Gibt True zurück, wenn es geklappt hat.
        """
        KONTO_DATEI.parent.mkdir(parents=True, exist_ok=True)

        # Alte Datei mit anderen Spalten? -> umbenennen statt kaputt machen
        if KONTO_DATEI.exists():
            with open(KONTO_DATEI, newline="", encoding="utf-8-sig") as datei:
                kopf = next(csv.reader(datei, delimiter=";"), [])
            if kopf != KONTO_SPALTEN:
                alt = KONTO_DATEI.with_name(f"konto_alt_{datetime.now():%Y%m%d_%H%M%S}.csv")
                try:
                    KONTO_DATEI.rename(alt)
                except PermissionError:
                    self._status("Buchen nicht möglich - bitte die CSV in Excel schließen.", "red")
                    return False

        try:
            neuer_stand = round(self._kontostand() + betrag, 2)
        except (ValueError, IndexError):
            self._status("Die Konto-CSV ist fehlerhaft - bitte prüfen.", "red")
            return False

        neu = not KONTO_DATEI.exists()
        jetzt = datetime.now()
        bekannt = self._bekannte_klassen()
        if scheine is None:
            schein_spalten = ["" for _ in WERTE]
        else:
            # Scheine, die das Modell nicht kennt, bleiben leer
            schein_spalten = [scheine[k] if k in bekannt else "" for k in WERTE]

        # utf-8-sig, damit Excel das €-Zeichen und Umlaute richtig anzeigt
        # (BOM nur beim Anlegen der Datei, sonst landet es mitten in der Datei)
        kodierung = "utf-8-sig" if neu else "utf-8"
        try:
            with open(KONTO_DATEI, "a", newline="", encoding=kodierung) as datei:
                writer = csv.writer(datei, delimiter=";")
                if neu:
                    writer.writerow(KONTO_SPALTEN)
                writer.writerow(
                    [jetzt.strftime("%d.%m.%Y"), jetzt.strftime("%H:%M:%S"), art, beschreibung]
                    + schein_spalten
                    + [euro_text(betrag), euro_text(neuer_stand)]
                )
        except PermissionError:
            # Passiert, wenn die CSV gerade in Excel geöffnet ist
            self._status("Buchen nicht möglich - bitte die CSV in Excel schließen.", "red")
            return False

        self._zeige_kontostand()
        if self.konto_fenster is not None and self.konto_fenster.winfo_exists():
            self._lade_konto_tabelle()
        return True

    def einzahlen(self):
        summe = self._summe()
        if summe <= 0:
            self._status("Keine Scheine erkannt - nichts zum Einzahlen.", "orange")
            return

        if self.modus == "bild":
            beschreibung = f"Foto ({self.modell_name})"
        else:
            beschreibung = f"Kamera ({self.modell_name})"

        if self._buche("Einzahlung", beschreibung, summe, dict(self.erkannt)):
            self._status(f"{euro_text(summe)} € eingezahlt.", "green")

    def ausgeben(self):
        try:
            betrag = euro_zahl(self.betrag_eingabe.get())
        except ValueError:
            self._status("Bitte einen gültigen Betrag eingeben, z. B. 12,50.", "orange")
            return
        if betrag <= 0:
            self._status("Der Betrag muss größer als 0 sein.", "orange")
            return

        try:
            stand = self._kontostand()
        except (ValueError, IndexError):
            self._status("Die Konto-CSV ist fehlerhaft - bitte prüfen.", "red")
            return
        if betrag > stand:
            self._status(
                f"Nicht genug Geld auf dem Konto (Kontostand {euro_text(stand)} €).", "red"
            )
            return

        zweck = self.zweck_eingabe.get().strip() or "Ausgabe"
        if self._buche("Ausgabe", zweck, -betrag, None):
            self.betrag_eingabe.delete(0, "end")
            self.zweck_eingabe.delete(0, "end")
            self.root.focus_set()   # Tastatur zurück, damit die Leertaste wieder einfriert
            self._status(f"{euro_text(betrag)} € ausgegeben ({zweck}).", "green")

    # -----------------------------------------------------------------------
    # Kontoverlauf-Fenster
    # -----------------------------------------------------------------------
    def oeffne_konto(self):
        """Öffnet ein eigenes Fenster mit allen Buchungen."""
        # Fenster nur einmal öffnen - ist es schon offen, nur nach vorne holen
        if self.konto_fenster is not None and self.konto_fenster.winfo_exists():
            self._lade_konto_tabelle()
            self.konto_fenster.lift()
            return

        fenster = tk.Toplevel(self.root)
        fenster.title("CashCount AI - Kontoverlauf")
        fenster.configure(bg=FARBE_HINTERGRUND)
        fenster.geometry("1000x420")
        self.konto_fenster = fenster

        # Tabelle mit Scrollbalken
        rahmen = ttk.Frame(fenster, padding=12)
        rahmen.pack(fill="both", expand=True)

        self.tabelle = ttk.Treeview(rahmen, columns=KONTO_SPALTEN, show="headings")
        for spalte in KONTO_SPALTEN:
            self.tabelle.heading(spalte, text=spalte)
            if spalte == "Beschreibung":
                breite, ausrichtung = 170, "w"
            elif spalte in ("Datum", "Uhrzeit", "Art", "Betrag (€)", "Kontostand (€)"):
                breite, ausrichtung = 90, "center"
            else:
                breite, ausrichtung = 50, "center"
            self.tabelle.column(spalte, width=breite, anchor=ausrichtung)

        # Einzahlungen grün, Ausgaben rot
        self.tabelle.tag_configure("Einzahlung", foreground=FARBE_GRUEN)
        self.tabelle.tag_configure("Ausgabe", foreground=FARBE_ROT)

        scroll = ttk.Scrollbar(rahmen, orient="vertical", command=self.tabelle.yview)
        self.tabelle.configure(yscrollcommand=scroll.set)
        self.tabelle.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        # Unten: Infozeile und Buttons
        unten = ttk.Frame(fenster, padding=(12, 0, 12, 12))
        unten.pack(fill="x")

        self.konto_info = ttk.Label(unten, text="")
        self.konto_info.pack(side="left")

        ttk.Button(unten, text="CSV herunterladen", style="Blau.TButton",
                   command=self.lade_csv_herunter).pack(side="right")
        ttk.Button(unten, text="Aktualisieren", style="Hell.TButton",
                   command=self._lade_konto_tabelle).pack(
            side="right", padx=(0, 8)
        )

        self._lade_konto_tabelle()

    def _lade_konto_tabelle(self):
        """Liest die CSV und füllt die Tabelle (neueste Buchung oben)."""
        for zeile in self.tabelle.get_children():
            self.tabelle.delete(zeile)

        zeilen = self._lese_konto()
        if not zeilen:
            self.konto_info.configure(text="Noch keine Buchungen.")
            return

        art_spalte = KONTO_SPALTEN.index("Art")
        for zeile in reversed(zeilen):
            art = zeile[art_spalte] if len(zeile) > art_spalte else ""
            self.tabelle.insert("", "end", values=[wert or "–" for wert in zeile], tags=(art,))

        try:
            stand = euro_text(self._kontostand())
        except (ValueError, IndexError):
            stand = "?"
        self.konto_info.configure(text=f"{len(zeilen)} Buchung(en) – Kontostand: {stand} €")

    def lade_csv_herunter(self):
        """Speichert eine Kopie der CSV an einem Ort, den man selbst auswählt."""
        if not KONTO_DATEI.exists():
            self.konto_info.configure(text="Noch keine Buchungen.")
            return

        ziel = filedialog.asksaveasfilename(
            parent=self.konto_fenster,
            title="Kontoverlauf speichern unter",
            initialfile=f"cashcount_konto_{datetime.now():%Y%m%d}.csv",
            defaultextension=".csv",
            filetypes=[("CSV-Datei", "*.csv"), ("Alle Dateien", "*.*")],
        )
        if not ziel:   # Dialog abgebrochen
            return

        try:
            shutil.copyfile(KONTO_DATEI, ziel)
        except OSError as fehler:
            self.konto_info.configure(text=f"Fehler beim Speichern: {fehler}")
            return
        self.konto_info.configure(text=f"Gespeichert: {Path(ziel).name}")

    def beenden(self):
        if self.cap is not None:
            self.cap.release()
        self.root.destroy()


if __name__ == "__main__":
    fenster = tk.Tk()
    CashCountApp(fenster)
    fenster.mainloop()
