"""Export a checkpoint to ONNX and verify it against the PyTorch model on real images.

    python scripts/export_model.py --weights models/best.pt --imgsz 640 [--fp16]
Writes models/best.onnx next to the weights, then compares detections (count + box IoU) between PyTorch and ONNX Runtime.
If export fails (e.g. a custom op), the exact error is written to models/export_report.json and the .pt model stays authoritative.
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "models" / "best.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--check-dir", default=str(ROOT / "dataset" / "images" / "test"))
    a = ap.parse_args()
    import numpy as np
    import research.custom_modules  # noqa: F401
    from ultralytics import YOLO
    report = {"weights": a.weights, "imgsz": a.imgsz, "format": "onnx", "status": "failed"}
    out_json = Path(a.weights).parent / "export_report.json"
    try:
        m = YOLO(a.weights)
        onnx_path = Path(m.export(format="onnx", imgsz=a.imgsz, half=a.fp16, opset=17, simplify=False, dynamic=False, device="cpu"))
        final = Path(a.weights).with_suffix(".onnx")
        if onnx_path != final:
            final.write_bytes(onnx_path.read_bytes())
        report.update(onnx=str(final), size_mb=round(final.stat().st_size / 1e6, 2))
        mo = YOLO(str(final), task="detect")
        imgs = sorted(Path(a.check_dir).glob("*.jpg"))[:25]
        diffs, n_pt, n_ox = [], 0, 0
        for f in imgs:
            r1 = m.predict(str(f), imgsz=a.imgsz, conf=0.3, device="cpu", verbose=False)[0].boxes
            r2 = mo.predict(str(f), imgsz=a.imgsz, conf=0.3, device="cpu", verbose=False)[0].boxes
            n_pt += len(r1)
            n_ox += len(r2)
            if len(r1) and len(r2):
                b1, b2 = r1.xyxy.numpy(), r2.xyxy.numpy()
                for b in b1:
                    iw = np.minimum(b[2], b2[:, 2]) - np.maximum(b[0], b2[:, 0])
                    ih = np.minimum(b[3], b2[:, 3]) - np.maximum(b[1], b2[:, 1])
                    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
                    iou = inter / ((b[2] - b[0]) * (b[3] - b[1]) + (b2[:, 2] - b2[:, 0]) * (b2[:, 3] - b2[:, 1]) - inter + 1e-9)
                    diffs.append(float(iou.max()))
        report.update(status="ok", images_compared=len(imgs), detections_pytorch=n_pt, detections_onnx=n_ox,
                      mean_best_iou_pt_vs_onnx=round(float(np.mean(diffs)), 4) if diffs else None)
    except Exception as e:
        report.update(status="failed", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "trace"}, indent=2))
    sys.exit(0 if report["status"] == "ok" else 1)


if __name__ == "__main__":
    main()
