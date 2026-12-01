"""AgroVision AI FastAPI application."""
import asyncio
import json
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import config, db, reports, video
from .model_service import service
from .vision import IoUTracker, draw, summarize

SAFE_FILE = re.compile(r"^[a-f0-9]{32}(_orig)?\.(jpg|jpeg|png|bmp|webp|mp4|avi|mov|mkv|webm)$")


@asynccontextmanager
async def lifespan(app):
    config.ensure_dirs()
    app.state.db_error = None
    try:
        db.init_db()
    except Exception as e:
        app.state.db_error = f"{type(e).__name__}: {e}"
    service.load()              # model loaded ONCE at startup
    yield


app = FastAPI(title="AgroVision AI", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:8000",
                                                   "http://127.0.0.1:8000"], allow_methods=["*"], allow_headers=["*"])


def err(status, msg):
    raise HTTPException(status_code=status, detail=msg)


def safe_name(name: str) -> str:
    base = Path(name or "upload").name
    return re.sub(r"[^A-Za-z0-9._ -]", "_", base)[:120] or "upload"


def file_url(p):
    return f"/api/files/{Path(p).name}" if p else None


def need_model():
    if not service.ready:
        err(503, f"Model unavailable: {service.error}")


def session_payload(s: dict) -> dict:
    """Detail payload in the shape the frontend already consumes."""
    dets = [{"id": d["det_index"], "class": d["cls"], "confidence": d["confidence"], "x": d["x"], "y": d["y"],
             "width": d["w"], "height": d["h"], "location": d.get("location")} for d in s.get("detections", [])]
    summ = summarize(dets, service.info.get("uncertain_below", 0.4))
    if s["type"] == "video":      # video totals are unique tracked objects
        ex = s.get("extra", {})
        summ.update(total_objects=s["corn_count"] + s["weed_count"], weeds_detected=s["weed_count"],
                    corn_detected=s["corn_count"], status=s.get("status", "Completed"),
                    weed_percentage=round(s["weed_count"] / max(1, s["corn_count"] + s["weed_count"]) * 100, 1))
    return {"success": True, "session_id": s["id"], "type": s["type"], "filename": s.get("filename"),
            "timestamp": s["created_at"], "model_version": s.get("model_version"),
            "model_architecture": service.info.get("architecture"), "is_mock": False,
            "inference_ms": s.get("inference_ms"),
            "inference_time": f"{s['inference_ms']:.1f} ms" if s.get("inference_ms") else None,
            "image_dimensions": {"width": s.get("width"), "height": s.get("height")}, "summary": summ, "detections": dets,
            "annotated_url": file_url(s.get("output_path")), "original_url": file_url(s.get("original_path")),
            "extra": s.get("extra", {}),
            "message": "No corn or weeds were detected in this image." if s["type"] == "image" and not dets else None}


async def read_limited(f: UploadFile, max_mb: int) -> bytes:
    data = await f.read(max_mb * 1024 * 1024 + 1)
    if len(data) > max_mb * 1024 * 1024:
        err(413, f"File too large (max {max_mb} MB)")
    if not data:
        err(400, "Empty file")
    return data


# ------------------------------------------------------------------ health / model
@app.get("/api/health")
def health():
    ok_db = db.ping()
    return {"status": "ok" if service.ready and ok_db else "degraded", "model_loaded": service.ready,
            "model_error": service.error, "database": "mongodb", "database_connected": ok_db,
            "database_error": getattr(app.state, "db_error", None), "device": service.device}


@app.get("/api/model/info")
def model_info():
    need_model()
    return service.meta()


# ------------------------------------------------------------------ image detection
@app.post("/api/detect/image")
async def detect_image(image: UploadFile = File(...), conf: float = Query(None, ge=0.01, le=0.99)):
    need_model()
    ext = Path(image.filename or "").suffix.lower()
    if ext not in config.IMAGE_EXT:
        err(415, f"Unsupported image type '{ext}'. Allowed: {', '.join(sorted(config.IMAGE_EXT))}")
    data = await read_limited(image, config.MAX_IMAGE_MB)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        err(400, "File is not a valid image")
    h, w = img.shape[:2]
    if h * w > 60_000_000:
        err(413, "Image resolution too large (max 60 megapixels)")
    sid = uuid.uuid4().hex
    orig = config.UPLOAD_DIR / f"{sid}_orig{ext if ext != '.jpeg' else '.jpg'}"
    orig.write_bytes(data)
    loop = asyncio.get_running_loop()
    dets, ms = await loop.run_in_executor(None, lambda: service.predict(img, conf=conf))
    out = config.OUTPUT_DIR / f"{sid}.jpg"
    cv2.imwrite(str(out), draw(img, dets), [cv2.IMWRITE_JPEG_QUALITY, 92])
    summ = summarize(dets, service.info.get("uncertain_below", 0.4))
    s = {"id": sid, "type": "image", "filename": safe_name(image.filename), "created_at": db.utcnow(),
         "corn_count": summ["corn_detected"], "weed_count": summ["weeds_detected"], "total_count": summ["total_objects"],
         "avg_confidence": summ["average_confidence"] / 100 if dets else None, "min_confidence": summ["min_confidence"],
         "max_confidence": summ["max_confidence"], "inference_ms": ms, "model_version": service.info.get("version"),
         "status": summ["status"], "width": w, "height": h, "original_path": str(orig), "output_path": str(out)}
    db.save_session(s, dets)
    return session_payload(db.get_session(sid))


# ------------------------------------------------------------------ video detection
@app.post("/api/detect/video")
async def detect_video(video_file: UploadFile = File(..., alias="video"), conf: float = Query(None, ge=0.01, le=0.99)):
    need_model()
    ext = Path(video_file.filename or "").suffix.lower()
    if ext not in config.VIDEO_EXT:
        err(415, f"Unsupported video type '{ext}'. Allowed: {', '.join(sorted(config.VIDEO_EXT))}")
    sid = uuid.uuid4().hex
    dst, size = config.UPLOAD_DIR / f"{sid}_orig{ext}", 0
    with open(dst, "wb") as fh:
        while chunk := await video_file.read(1024 * 1024):
            size += len(chunk)
            if size > config.MAX_VIDEO_MB * 1024 * 1024:
                fh.close()
                dst.unlink(missing_ok=True)
                err(413, f"Video too large (max {config.MAX_VIDEO_MB} MB)")
            fh.write(chunk)
    if size == 0:
        dst.unlink(missing_ok=True)
        err(400, "Empty file")
    video.start(sid, dst, safe_name(video_file.filename), conf)
    return {"success": True, "session_id": sid, "status": "queued"}


@app.get("/api/detect/video/{sid}/status")
def video_status(sid: str):
    job = video.JOBS.get(sid)
    if job is None:
        s = db.get_session(sid)
        if s and s["type"] == "video":
            return {"status": "done", "progress": 100.0, "result": session_payload(s)}
        err(404, "Unknown video job")
    out = dict(job)
    if job.get("status") == "done":
        s = db.get_session(sid)
        out["result"] = session_payload(s) if s else None
    return out


# ------------------------------------------------------------------ live camera (WebSocket)
@app.websocket("/api/detect/live")
async def live(ws: WebSocket):
    await ws.accept()
    if not service.ready:
        await ws.send_json({"type": "error", "message": f"Model unavailable: {service.error}"})
        await ws.close()
        return
    tracker, loop = IoUTracker(), asyncio.get_running_loop()
    sid, started, n_frames, ms_sum, conf, last_dets = uuid.uuid4().hex, time.time(), 0, 0.0, None, []
    corn_tot = weed_tot = 0
    peak_c = peak_w = 0
    confs = []
    try:
        await ws.send_json({"type": "ready", "session_id": sid, "model_version": service.info.get("version")})
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text") is not None:
                try:
                    cmd = json.loads(msg["text"])
                except ValueError:
                    continue
                if cmd.get("action") == "config" and isinstance(cmd.get("conf"), (int, float)):
                    conf = min(max(float(cmd["conf"]), 0.01), 0.99)
                if cmd.get("action") == "stop":
                    break
                continue
            data = msg.get("bytes")
            if not data or len(data) > 5 * 1024 * 1024:
                continue
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                await ws.send_json({"type": "error", "message": "bad frame"})
                continue
            dets, ms = await loop.run_in_executor(None, lambda: service.predict(frame, conf=conf))
            tracker.update(dets)
            n_frames += 1
            ms_sum += ms
            c, w_ = sum(d["class"] == "corn" for d in dets), sum(d["class"] == "weed" for d in dets)
            peak_c, peak_w = max(peak_c, c), max(peak_w, w_)
            confs += [d["confidence"] for d in dets][:50]
            confs = confs[-5000:]
            u = tracker.unique_counts()
            await ws.send_json({"type": "result", "image_dimensions": {"width": frame.shape[1], "height": frame.shape[0]},
                                "detections": dets, "current": {"corn": c, "weed": w_}, "unique_estimate": u,
                                "inference_ms": round(ms, 1), "fps": round(1000 / ms, 1) if ms else None})
    except WebSocketDisconnect:
        pass
    finally:
        if n_frames:      # persist the session so it appears in history / analytics
            u = tracker.unique_counts()
            db.save_session({"id": sid, "type": "live", "filename": "Live camera session", "created_at": db.utcnow(),
                             "corn_count": u["corn"], "weed_count": u["weed"], "total_count": u["corn"] + u["weed"],
                             "avg_confidence": float(np.mean(confs)) if confs else None,
                             "min_confidence": min(confs) if confs else None, "max_confidence": max(confs) if confs else None,
                             "inference_ms": ms_sum / n_frames, "model_version": service.info.get("version"),
                             "extra": {"frames_processed": n_frames, "duration_seconds": round(time.time() - started, 1),
                                       "peak_corn_in_frame": peak_c, "peak_weed_in_frame": peak_w,
                                       "avg_fps": round(1000 / (ms_sum / n_frames), 2),
                                       "count_note": "Unique counts are tracker estimates (camera motion can inflate them)."}}, [])
        try:
            await ws.close()
        except Exception:
            pass


# ------------------------------------------------------------------ history / statistics
def list_item(s):
    tot = s["corn_count"] + s["weed_count"]
    return {"id": s["id"], "type": s["type"], "filename": s.get("filename"), "created_at": s["created_at"],
            "corn": s["corn_count"], "weeds": s["weed_count"], "total": tot, "status": s.get("status"),
            "avg_confidence": round(s["avg_confidence"] * 100, 1) if s.get("avg_confidence") is not None else None,
            "weed_percentage": round(s["weed_count"] / tot * 100, 1) if tot else 0.0,
            "inference_ms": s.get("inference_ms"), "model_version": s.get("model_version"),
            "thumbnail_url": file_url(s.get("output_path")) if s["type"] == "image" else None,
            "annotated_url": file_url(s.get("output_path")), "original_url": file_url(s.get("original_path"))}


@app.get("/api/detections/history")
def history(q: str = "", type: str = "", sort: str = "date", order: str = "desc",
            limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0)):
    rows, total = db.list_sessions(q, type, sort, order, limit, offset)
    return {"total": total, "items": [list_item(r) for r in rows]}


@app.get("/api/detections/statistics")
def statistics():
    st = db.statistics()
    st["recent"] = [list_item(r) for r in st["recent"]]
    st["model"] = service.meta() if service.ready else None
    return st


@app.delete("/api/detections/history")
def clear_history():
    n = db.clear_all()
    for d in (config.OUTPUT_DIR, config.UPLOAD_DIR):
        for f in d.glob("*"):
            if SAFE_FILE.match(f.name):
                f.unlink(missing_ok=True)
    return {"deleted": n}


@app.get("/api/detections/{sid}")
def get_detection(sid: str):
    s = db.get_session(sid)
    if not s:
        err(404, "Detection session not found")
    return session_payload(s)


@app.delete("/api/detections/{sid}")
def delete_detection(sid: str):
    s = db.get_session(sid)
    if not s:
        err(404, "Detection session not found")
    for k in ("output_path", "original_path"):
        if s.get(k):
            Path(s[k]).unlink(missing_ok=True)
    db.delete_session(sid)
    return {"deleted": sid}


# ------------------------------------------------------------------ reports
@app.get("/api/reports/pdf")
def report_pdf(id: str):
    s = db.get_session(id)
    if not s:
        err(404, "Detection session not found")
    pdf = reports.session_pdf(s, {**service.info, "weights_file": config.MODEL_PATH.name})
    path = config.REPORT_DIR / f"report_{id}.pdf"
    path.write_bytes(pdf)
    db.update_session(id, report_path=str(path))
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="AgroVision_Report_{id[:8]}.pdf"'})


@app.get("/api/reports/csv")
def report_csv(id: str = ""):
    if id:
        s = db.get_session(id)
        if not s:
            err(404, "Detection session not found")
        body, name = reports.detections_csv(s), f"AgroVision_Detections_{id[:8]}.csv"
    else:
        rows, _ = db.list_sessions(limit=500)
        body, name = reports.sessions_csv(rows), "AgroVision_History.csv"
    return Response(body, media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{name}"'})


# ------------------------------------------------------------------ files
@app.get("/api/files/{name}")
def get_file(name: str):
    if not SAFE_FILE.match(name):
        err(404, "Not found")
    for d in (config.OUTPUT_DIR, config.UPLOAD_DIR):
        if (d / name).exists():
            return FileResponse(d / name)
    err(404, "File not found")


@app.exception_handler(Exception)
async def unhandled(_, exc):
    return JSONResponse(status_code=500, content={"detail": f"Internal error: {type(exc).__name__}"})


if config.FRONTEND_DIST.exists():   # single-process deployment: serve the built React app
    app.mount("/", StaticFiles(directory=config.FRONTEND_DIST, html=True), name="frontend")
