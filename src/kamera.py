import threading

import cv2

HANDY_WLAN = "http://10.9.226.22:4747/video"   # iPhone per DroidCam-WLAN (IP aus der App eintragen)
HANDY = 1     # Nummer aus kamera_finden.py
WEBCAM = 0


def oeffne_kamera():
    """Nimmt das Handy, wenn angeschlossen, sonst die Webcam."""
    for nummer, name in [(HANDY_WLAN, "Handy WLAN"), (HANDY, "Handy"), (WEBCAM, "Webcam")]:
        cap = cv2.VideoCapture(nummer)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                print(f"Kamera: {name} (Nummer {nummer})")
                if isinstance(nummer, str):
                    return NeuestesBild(cap)  # WLAN-Stream: Verzoegerung vermeiden
                return cap
        cap.release()

    raise RuntimeError("Keine Kamera gefunden.")


class NeuestesBild:
    """Liest den WLAN-Stream im Hintergrund und gibt immer nur das neueste Bild zurueck.
    Sonst stauen sich alte Bilder, waehrend YOLO rechnet, und das Bild hinkt hinterher."""

    def __init__(self, cap):
        self.cap = cap
        self.ok, self.frame = cap.read()
        self.laeuft = True
        threading.Thread(target=self._lesen, daemon=True).start()

    def _lesen(self):
        while self.laeuft:
            self.ok, self.frame = self.cap.read()

    def read(self):
        return self.ok, self.frame

    def release(self):
        self.laeuft = False
        self.cap.release()
