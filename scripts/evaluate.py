"""Evaluate one or more checkpoints with the SAME protocol; writes results/model_comparison.csv and metrics.json.

    python scripts/evaluate.py --weights runs/v8n/weights/best.pt runs/mld/weights/best.pt --split val
    python scripts/evaluate.py --weights models/best.pt --split test --save-plots results   # final, once
Reports precision / recall / F1 / mAP50 / mAP50-95, per-class AP50, FP/FN at the chosen confidence, parameters, GFLOPs,
size and CPU latency (batch 1, median of N runs).
"""
import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402


def load(path):
    import research.custom_modules  # noqa: F401  registers MLD classes for unpickling
    from ultralytics import YOLO
    return YOLO(str(path))


def cpu_latency(model, imgsz, n=20):
    img = (np.random.rand(imgsz, imgsz, 3) * 255).astype(np.uint8)
    model.predict(img, imgsz=imgsz, device="cpu", verbose=False)
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        model.predict(img, imgsz=imgsz, device="cpu", verbose=False)
        ts.append((time.perf_counter() - t) * 1000)
    return round(statistics.median(ts), 1)


def fp_fn(model, data_yaml, split, imgsz, conf, iou=0.5):
    """Count TP/FP/FN at a fixed confidence using greedy IoU>=0.5 same-class matching."""
    import yaml
    cfg = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    img_dir = Path(cfg.get("path") or Path(data_yaml).resolve().parent) / cfg[split]
    out = {"corn": [0, 0, 0], "weed": [0, 0, 0]}  # tp, fp, fn
    names = {0: "corn", 1: "weed"}
    for f in sorted(img_dir.glob("*.jpg")):
        lab = Path(str(f).replace("images", "labels")).with_suffix(".txt")
        gt = [list(map(float, l.split())) for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
        res = model.predict(str(f), imgsz=imgsz, conf=conf, iou=0.5, device="cpu", verbose=False)[0]
        h, w = res.orig_shape
        gtb = [(int(g[0]), (g[1] - g[3] / 2) * w, (g[2] - g[4] / 2) * h, (g[1] + g[3] / 2) * w, (g[2] + g[4] / 2) * h) for g in gt]
        used = set()
        for b, c, k in sorted(zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()), key=lambda t: -t[1]):
            best, bi = 0, None
            for i, g in enumerate(gtb):
                if i in used or g[0] != int(k):
                    continue
                iw, ih = min(b[2], g[3]) - max(b[0], g[1]), min(b[3], g[4]) - max(b[1], g[2])
                if iw > 0 and ih > 0:
                    inter = iw * ih
                    v = inter / ((b[2] - b[0]) * (b[3] - b[1]) + (g[3] - g[1]) * (g[4] - g[2]) - inter)
                    if v > best:
                        best, bi = v, i
            if bi is not None and best >= iou:
                used.add(bi)
                out[names[int(k)]][0] += 1
            else:
                out[names[int(k)]][1] += 1
        for i, g in enumerate(gtb):
            if i not in used:
                out[names[g[0]]][2] += 1
    return {k: {"tp": v[0], "fp": v[1], "fn": v[2]} for k, v in out.items()}


def evaluate(path, data, split, imgsz, conf, plots_dir=None, with_counts=True):
    m = load(path)
    kw = dict(data=data, split=split, imgsz=imgsz, device="cpu", conf=0.001, iou=0.6, batch=8, verbose=False,
              plots=bool(plots_dir), project=str(plots_dir or ROOT / "runs" / "eval"), name=Path(path).parent.parent.name, exist_ok=True)
    r = m.val(**kw)
    p, rc = float(r.box.mp), float(r.box.mr)
    n_params = sum(x.numel() for x in m.model.parameters())
    try:
        from ultralytics.utils.torch_utils import get_flops
        gflops = round(get_flops(m.model, imgsz), 2)
    except Exception:
        gflops = None
    row = {"model": str(path), "split": split, "imgsz": imgsz, "precision": round(p, 4), "recall": round(rc, 4),
           "f1": round(2 * p * rc / (p + rc + 1e-9), 4), "map50": round(float(r.box.map50), 4),
           "map50_95": round(float(r.box.map), 4),
           "ap50_corn": round(float(r.box.ap50[0]), 4), "ap50_weed": round(float(r.box.ap50[1]), 4),
           "params": n_params, "gflops": gflops, "size_mb": round(Path(path).stat().st_size / 1e6, 2),
           "cpu_latency_ms": cpu_latency(m, imgsz)}
    if with_counts:
        row["counts_at_conf"] = {"conf": conf, **fp_fn(m, data, split, imgsz, conf)}
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--data", default=str(ROOT / "dataset" / "data.yaml"))
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--save-plots", default=None, help="dir for confusion matrix / PR / F1 curves")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--no-counts", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [evaluate(w, a.data, a.split, a.imgsz, a.conf, a.save_plots, not a.no_counts) for w in a.weights]
    (out / f"metrics_{a.split}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with open(out / f"model_comparison_{a.split}.csv", "w", newline="", encoding="utf-8") as f:
        keys = [k for k in rows[0] if k != "counts_at_conf"]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in keys})
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
