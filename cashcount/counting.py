"""Erkannte Scheine in einen Gesamtbetrag umrechnen."""
from collections import Counter


def zaehle(ergebnis, min_conf: float = 0.5) -> tuple[Counter, int]:
    """Gibt (Anzahl je Wert, Gesamtbetrag) für ein Ultralytics-Ergebnis zurück.

    Der Wert wird aus dem Klassennamen gelesen ("20_euro" -> 20). So stimmt es
    bei jedem Modell, egal in welcher Reihenfolge die Klassen im Datensatz stehen.
    """
    anzahl = Counter()
    for cls, conf in zip(ergebnis.boxes.cls.tolist(), ergebnis.boxes.conf.tolist()):
        if conf >= min_conf:
            name = ergebnis.names[int(cls)]
            anzahl[int(name.split("_")[0])] += 1
    summe = sum(wert * n for wert, n in anzahl.items())
    return anzahl, summe
