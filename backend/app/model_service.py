"""Loads the trained detector once and runs inference. Supports Ultralytics YOLO and YOLOv8-MLD checkpoints."""
import sys
import threading
import time

import numpy as np
import torch

from . import config

if str(config.ROOT) not in sys.path:      # lets torch.load resolve research.custom_modules.* inside MLD checkpoints
    sys.path.insert(0, str(config.ROOT))

GRID = 4  # location grid (rows A.., cols 1..)


def zone(cx, cy, w, h):
    r = min(int(cy / max(h, 1) * GRID), GRID - 1)
    c = min(int(cx / max(w, 1) * GRID), GRID - 1)
    return f"Zone {chr(65 + r)}-{c + 1}"


class ModelService:
    def __init__(self):
        self.model = None
        self.error = None
        self.info = {}
        self.lock = threading.Lock()
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.load_seconds = None

    def load(self):
        t = time.time()
        try:
            if not config.MODEL_PATH.exists():
                raise FileNotFoundError(f"Model weights not found: {config.MODEL_PATH}")
            import research.custom_modules  # noqa: F401  (registers MLD classes for unpickling)
            from ultralytics import YOLO
            self.model = YOLO(str(config.MODEL_PATH))
            self.info = {**config.DEFAULTS, **config.load_model_info()}
            self.names = {int(k): v for k, v in self.model.names.items()}
            # warm-up so first request is not slow
            self.model.predict(np.zeros((self.info["imgsz"], self.info["imgsz"], 3), np.uint8), imgsz=self.info["imgsz"],
                               device=self.device, verbose=False)
            self.error = None
        except Exception as e:  # keep the API up and report the reason through /api/health
            self.model, self.error = None, f"{type(e).__name__}: {e}"
        self.load_seconds = round(time.time() - t, 2)
        return self.model is not None

    @property
    def ready(self):
        return self.model is not None

    def predict(self, bgr: np.ndarray, conf=None, iou=None, imgsz=None, max_det=300):
        """Returns (detections, inference_ms). Detections use the frontend schema (x,y,width,height in pixels)."""
        if not self.ready:
            raise RuntimeError(self.error or "Model not loaded")
        conf = self.info["conf_threshold"] if conf is None else conf
        iou = self.info["iou_threshold"] if iou is None else iou
        imgsz = imgsz or self.info["imgsz"]
        h, w = bgr.shape[:2]
        with self.lock:                       # the model is shared by HTTP, video and WebSocket workers
            t = time.perf_counter()
            res = self.model.predict(bgr, conf=conf, iou=iou, imgsz=imgsz, device=self.device, verbose=False,
                                     max_det=max_det)[0]
            ms = (time.perf_counter() - t) * 1000
        out = []
        b = res.boxes
        if b is not None and len(b):
            xyxy, cf, cl = b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)
            order = np.argsort(-cf)
            for i, k in enumerate(order, 1):
                x1, y1, x2, y2 = (float(v) for v in xyxy[k])
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                out.append({"id": i, "class": self.names.get(int(cl[k]), str(cl[k])), "confidence": round(float(cf[k]), 4),
                            "x": round(x1, 1), "y": round(y1, 1), "width": round(x2 - x1, 1), "height": round(y2 - y1, 1),
                            "location": zone((x1 + x2) / 2, (y1 + y2) / 2, w, h)})
        return out, ms

    def meta(self):
        n_params = sum(p.numel() for p in self.model.model.parameters()) if self.ready else None
        return {**self.info, "device": self.device, "parameters": n_params,
                "weights_file": config.MODEL_PATH.name,
                "weights_mb": round(config.MODEL_PATH.stat().st_size / 1e6, 2) if config.MODEL_PATH.exists() else None}


service = ModelService()
