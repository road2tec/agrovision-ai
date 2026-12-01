"""Train / fine-tune a detector on the prepared dataset (CPU or GPU, auto-adapted).

    python scripts/train.py --model yolov8n --epochs 25 --imgsz 640 --name v8n
    python scripts/train.py --model mld     --epochs 15 --imgsz 640 --name mld
    python scripts/train.py --model mld --name mld --resume        # continue an interrupted run

--model: yolov8n | yolov8s (COCO transfer learning) | mld (YOLOv8-MLD, backbone initialised from COCO YOLOv8n).
Runs are written to runs/<name>/ ; last.pt is saved every epoch so training is resumable.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402


def augmentations():
    """Extra training-only augmentations (noise, motion blur, brightness). Ultralytics adds mosaic/flip/scale/HSV/rotation."""
    import albumentations as A
    return [A.GaussNoise(p=0.2), A.MotionBlur(blur_limit=7, p=0.2), A.RandomBrightnessContrast(0.2, 0.2, p=0.3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n", choices=["yolov8n", "yolov8s", "mld"])
    ap.add_argument("--data", default=str(ROOT / "dataset" / "data.yaml"))
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=0, help="0 = auto (8 on CPU, 16 on GPU)")
    ap.add_argument("--workers", type=int, default=0, help="0 = auto")
    ap.add_argument("--name", default=None)
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="1 epoch on 3%% of the data to verify the pipeline")
    a = ap.parse_args()
    name = a.name or a.model
    gpu = torch.cuda.is_available()
    batch = a.batch or (16 if gpu else 8)
    workers = a.workers or min(4, (os.cpu_count() or 4) // 2)
    common = dict(data=a.data, epochs=1 if a.smoke else a.epochs, imgsz=a.imgsz, batch=batch, workers=workers,
                  device=0 if gpu else "cpu", project=str(ROOT / "runs"), name=name, exist_ok=True, seed=a.seed,
                  deterministic=True, amp=gpu, optimizer="SGD", lr0=a.lr0, lrf=0.01, momentum=0.937, weight_decay=5e-4,
                  cos_lr=True, warmup_epochs=1, patience=a.patience, cache="ram", plots=True, val=True,
                  fraction=0.03 if a.smoke else a.fraction, close_mosaic=3, save_period=1,
                  mosaic=1.0, degrees=10, translate=0.1, scale=0.5, fliplr=0.5, flipud=0.0, perspective=0.0003,
                  hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, augmentations=augmentations())
    if a.resume:
        last = ROOT / "runs" / name / "weights" / "last.pt"
        if not last.exists():
            sys.exit(f"nothing to resume: {last} not found")
        if a.model == "mld":
            from research.custom_modules.mld_model import MLDTrainer
            MLDTrainer(overrides=dict(model=str(last), resume=True)).train()
        else:
            from ultralytics import YOLO
            YOLO(str(last)).train(resume=True)
        return
    if a.model == "mld":
        from research.custom_modules.mld_model import MLDTrainer, DEFAULT_CFG
        MLDTrainer(overrides=dict(model=str(DEFAULT_CFG), pretrained="yolov8n.pt", **common)).train()
    else:
        from ultralytics import YOLO
        YOLO(f"{a.model}.pt").train(**common)


if __name__ == "__main__":
    main()
