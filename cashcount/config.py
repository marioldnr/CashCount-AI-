"""Gemeinsame Einstellungen für CashCount AI."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT / "datasets" / "cashcount_v4" / "data.yaml"   # aktueller Roboflow-Export (v4)
RUNS_DIR = ROOT / "runs" / "detect"

BASE_MODEL = "yolov8n.pt"  # YOLOv8 Nano (Startpunkt fürs Training)
IMG_SIZE = 640
