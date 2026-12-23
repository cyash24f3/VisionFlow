import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models/yolov8n.pt"
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/mpl"))
