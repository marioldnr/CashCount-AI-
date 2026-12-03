import cv2

# Standardwerte – jeder kann sie in kamera_config.py für sich überschreiben
HANDY_WLAN = None   # z. B. "http://10.9.226.22:4747/video" (nur Mario, DroidCam)
HANDY = 1           # Handy per USB (Nummer aus kamera_finden.py)
WEBCAM = 0          # eingebaute Webcam

try:
        from kamera_config import *
except ImportError:
    pass


def oeffne_kamera():
    """Probiert der Reihe nach: Handy per WLAN, Handy per USB, Webcam."""
    kandidaten = []
    if HANDY_WLAN:
        kandidaten.append((HANDY_WLAN, "Handy (WLAN)"))
    kandidaten.append((HANDY, "Handy (USB)"))
    kandidaten.append((WEBCAM, "Webcam"))

    for quelle, name in kandidaten:
        cap = cv2.VideoCapture(quelle)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                print(f"Kamera: {name} ({quelle})")
                return cap
        cap.release()

    raise RuntimeError("Keine Kamera gefunden.")