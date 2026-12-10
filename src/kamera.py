import socket
from urllib.parse import urlparse

import cv2

# Standardwerte – jeder kann sie in kamera_config.py für sich überschreiben
HANDY_WLAN = None   # z. B. "http://10.9.226.22:4747/video" (nur Mario, DroidCam)
HANDY = 1           # Handy per USB (Nummer aus kamera_finden.py)
WEBCAM = 0          # eingebaute Webcam

try:
    from kamera_config import *
except ImportError:
    pass


def _erreichbar(url, timeout=0.5):
    """Prüft in max. 0,5 s, ob unter der URL überhaupt etwas antwortet.

    cv2.VideoCapture wartet bei einer nicht erreichbaren IP sehr lange
    (ca. 30 s). Mit diesem Check wird die WLAN-Kamera sofort übersprungen,
    wenn das Handy nicht im selben Netz ist.
    """
    teile = urlparse(url)
    if not teile.hostname:
        return False
    port = teile.port or 80
    try:
        with socket.create_connection((teile.hostname, port), timeout=timeout):
            return True
    except OSError:
        return False


def kamera_liste():
    """Alle eingerichteten Kameras als {Anzeigename: Quelle}, in Such-Reihenfolge."""
    liste = {}
    if HANDY_WLAN:
        liste["Handy (WLAN)"] = HANDY_WLAN
    liste["Handy (USB)"] = HANDY
    liste["Webcam"] = WEBCAM
    return liste


def oeffne_quelle(quelle):
    """Öffnet genau eine Kamera. Gibt das Capture-Objekt zurück oder None."""
    if isinstance(quelle, str) and not _erreichbar(quelle):
        return None
    cap = cv2.VideoCapture(quelle)
    if cap.isOpened():
        ok, _ = cap.read()
        if ok:
            return cap
    cap.release()
    return None


def finde_kamera():
    """Probiert alle Kameras der Reihe nach. Gibt (cap, name) zurück."""
    for name, quelle in kamera_liste().items():
        cap = oeffne_quelle(quelle)
        if cap is not None:
            print(f"Kamera: {name} ({quelle})")
            return cap, name
        print(f"{name} nicht verfügbar, übersprungen ({quelle})")
    raise RuntimeError("Keine Kamera gefunden.")


def oeffne_kamera():
    """Probiert der Reihe nach: Handy per WLAN, Handy per USB, Webcam."""
    cap, _ = finde_kamera()
    return cap
