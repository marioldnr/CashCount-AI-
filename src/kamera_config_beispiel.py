# Vorlage für die eigene Kamera-Einstellung.
# Kopieren als src/kamera_config.py und anpassen. Die Datei wird nicht ins Git hochgeladen,
# damit jeder seine eigenen Einstellungen behält.
#
# Nur eintragen, was vom Standard abweicht (Standard: Webcam = 0, Handy per USB = 1).

# Handy per WLAN mit DroidCam - die Adresse zeigt die DroidCam-App auf dem Handy an
HANDY_WLAN = "http://192.168.0.10:4747/video"

# HANDY = 1    # Nummer der USB-Kamera (herausfinden mit: python src/kamera_finden.py)
# WEBCAM = 0   # eingebaute Webcam
