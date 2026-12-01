"""Background video processing: sampled inference + tracking, H.264 annotated output, progress reporting."""
import subprocess
import threading
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from . import config, db
from .model_service import service
from .vision import IoUTracker, draw, summarize

JOBS: dict = {}          # session_id -> progress dict (in-memory; final result persisted in MongoDB)
_jobs_lock = threading.Lock()
TARGET_PROCESSED_FPS = 6   # sample rate that keeps CPU inference tractable; skipped frames reuse the last boxes


def set_job(sid, **kw):
    with _jobs_lock:
        JOBS.setdefault(sid, {}).update(kw)


def run(sid: str, src: Path, filename: str, conf=None):
    t0 = time.time()
    try:
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise ValueError("Could not open video (unsupported or corrupt file)")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if W <= 0 or H <= 0:
            raise ValueError("Video has no readable frames")
        step = max(1, round(fps / TARGET_PROCESSED_FPS))
        out_path = config.OUTPUT_DIR / f"{sid}.mp4"
        ff = subprocess.Popen(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{W}x{H}", "-r", f"{fps}", "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
             "-preset", "veryfast", "-crf", "24", "-movflags", "+faststart", str(out_path)],
            stdin=subprocess.PIPE)
        tracker = IoUTracker()
        timeline, infer_ms, i, processed, last = [], [], 0, 0, []
        corn_max = weed_max = 0
        all_dets = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                dets, ms = service.predict(frame, conf=conf)
                tracker.update(dets)
                last, processed = dets, processed + 1
                infer_ms.append(ms)
                c, w_ = sum(d["class"] == "corn" for d in dets), sum(d["class"] == "weed" for d in dets)
                timeline.append({"t": round(i / fps, 2), "corn": c, "weed": w_})
                corn_max, weed_max = max(corn_max, c), max(weed_max, w_)
                if len(all_dets) < 2000:
                    all_dets += [{**d, "id": len(all_dets) + k + 1} for k, d in enumerate(dets[:50])]
            ff.stdin.write(draw(frame, last).tobytes())
            i += 1
            if i % 5 == 0:
                set_job(sid, status="processing", progress=round(i / total * 100, 1) if total else None, frames=i)
        cap.release()
        ff.stdin.close()
        ff.wait(timeout=300)
        if i == 0:
            raise ValueError("Video has no readable frames")
        uniq = tracker.unique_counts()
        proc = round(time.time() - t0, 1)
        mean_ms = float(np.mean(infer_ms)) if infer_ms else 0.0
        confs = [d["confidence"] for d in all_dets]
        extra = {"frames_total": i, "frames_processed": processed, "sample_step": step, "source_fps": round(fps, 2),
                 "avg_fps": round(1000 / mean_ms, 2) if mean_ms else None, "processing_seconds": proc,
                 "unique_corn": uniq["corn"], "unique_weed": uniq["weed"], "peak_corn_in_frame": corn_max,
                 "peak_weed_in_frame": weed_max, "timeline": timeline[:2000],
                 "count_note": "Totals are unique tracked objects (estimate); per-frame counts are in the timeline."}
        sess = {"id": sid, "type": "video", "filename": filename, "created_at": db.utcnow(),
                "corn_count": uniq["corn"], "weed_count": uniq["weed"], "total_count": uniq["corn"] + uniq["weed"],
                "avg_confidence": float(np.mean(confs)) if confs else None, "min_confidence": min(confs) if confs else None,
                "max_confidence": max(confs) if confs else None, "inference_ms": mean_ms,
                "model_version": service.info.get("version"), "status": "Completed" if processed else "No frames",
                "width": W, "height": H, "original_path": str(src), "output_path": str(out_path), "extra": extra}
        db.save_session(sess, all_dets)
        set_job(sid, status="done", progress=100.0, frames=i)
    except Exception as e:
        set_job(sid, status="error", error=f"{type(e).__name__}: {e}")


def start(sid, src, filename, conf=None):
    set_job(sid, status="queued", progress=0.0, filename=filename)
    threading.Thread(target=run, args=(sid, src, filename, conf), daemon=True).start()
