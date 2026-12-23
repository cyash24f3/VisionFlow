import argparse
import json
from pathlib import Path

from .detector import CLASSES, Config, Detector
from .pipeline import process


def main():
    parser = argparse.ArgumentParser(description="Count line crossings on a local video.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=["torch", "onnx"], default="torch")
    parser.add_argument("--line", type=float, default=0.5)
    parser.add_argument("--confidence", type=float, default=0.3)
    parser.add_argument("--band", type=int, default=6)
    parser.add_argument("--size", type=int, default=416)
    parser.add_argument("--classes", nargs="+", choices=list(CLASSES), default=list(CLASSES))
    args = vars(parser.parse_args())
    backend = args.pop("backend")
    path, directory = args.pop("video"), args.pop("out")
    if directory.exists() and any(directory.iterdir()):
        parser.error("Choose a new or empty output directory.")
    try:
        print(json.dumps(process(path, directory, Config(**args), Detector(backend)), indent=2))
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
