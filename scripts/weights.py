"""Explicit setup only. Keep downloads out of inference and health checks."""

import hashlib
import subprocess
from pathlib import Path

URL = "https://huggingface.co/Ultralytics/YOLOv8/resolve/main/yolov8n.pt"
SHA = "31e20dde3def09e2cf938c7be6fe23d9150bbbe503982af13345706515f2ef95"
path = Path("models/yolov8n.pt")
path.parent.mkdir(exist_ok=True)
if not path.is_file():
    temp = path.with_suffix(".download")
    subprocess.run(
        ["curl", "--max-time", "120", "--retry", "2", "-fLsS", URL, "-o", str(temp)], check=True
    )
    if hashlib.sha256(temp.read_bytes()).hexdigest() != SHA:
        raise SystemExit("Unexpected model hash. Inspect the download before proceeding.")
    temp.replace(path)
if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
    raise SystemExit("Unexpected local model. Move it aside and rerun setup.")
print("YOLOv8n checksum verified")
