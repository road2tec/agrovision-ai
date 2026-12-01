"""Run the trained model on images / a folder / a video and save annotated output.

    python scripts/predict.py --source path/to/img_or_dir --weights models/best.pt --out results/sample_predictions
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--weights", default=str(ROOT / "models" / "best.pt"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default=str(ROOT / "results" / "sample_predictions"))
    a = ap.parse_args()
    import research.custom_modules  # noqa: F401
    from ultralytics import YOLO
    m = YOLO(a.weights)
    for r in m.predict(a.source, conf=a.conf, imgsz=a.imgsz, device="cpu", save=True, project=a.out, name="pred", exist_ok=True,
                       stream=True, verbose=False):
        n = {m.names[int(c)]: int((r.boxes.cls == c).sum()) for c in r.boxes.cls.unique()}
        print(Path(r.path).name, n or "no detections")


if __name__ == "__main__":
    main()
