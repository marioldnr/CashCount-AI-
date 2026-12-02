import os
import time

import cv2

from kamera import oeffne_kamera

ORDNER = "fotos_runde2"
os.makedirs(ORDNER, exist_ok=True)

cap = oeffne_kamera()
anzahl = len(os.listdir(ORDNER))

print("Leertaste = Foto speichern, q = beenden")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    anzeige = frame.copy()
    cv2.putText(anzeige, f"Fotos: {anzahl}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    cv2.imshow("Fotos aufnehmen", anzeige)

    taste = cv2.waitKey(1) & 0xFF
    if taste == ord(" "):
        name = f"{ORDNER}/foto_{time.strftime('%Y%m%d_%H%M%S')}_{anzahl}.jpg"
        cv2.imwrite(name, frame)   # ohne die grüne Schrift
        anzahl += 1
        print("Gespeichert:", name)
    elif taste == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()