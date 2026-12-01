"""MongoDB persistence: one `sessions` document per detection session, detections embedded as an array.

Connection: AGRO_MONGO_URI (default mongodb://127.0.0.1:27017), database AGRO_MONGO_DB (default "agrovision").
"""
import re
import threading
from datetime import datetime, timezone

from pymongo import ASCENDING, DESCENDING, MongoClient

from . import config

_client = None
_lock = threading.Lock()


def _db():
    global _client
    with _lock:
        if _client is None:
            _client = MongoClient(config.MONGO_URI, serverSelectionTimeoutMS=5000, tz_aware=True)
        return _client[config.MONGO_DB]


def sessions():
    return _db()["sessions"]


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def init_db():
    config.ensure_dirs()
    _db().client.admin.command("ping")          # fail fast with a clear error if MongoDB is unreachable
    s = sessions()
    s.create_index([("created_at", DESCENDING)])
    s.create_index([("type", ASCENDING)])
    s.create_index([("filename", ASCENDING)])


def ping() -> bool:
    try:
        _db().client.admin.command("ping")
        return True
    except Exception:
        return False


def _clean(d):
    if d is None:
        return None
    d = dict(d)
    d["id"] = d.pop("_id")
    d.setdefault("extra", {})
    return d


def save_session(s: dict, detections: list):
    doc = {
        "type": s["type"], "filename": s.get("filename"), "created_at": s["created_at"],
        "corn_count": s.get("corn_count", 0), "weed_count": s.get("weed_count", 0), "total_count": s.get("total_count", 0),
        "avg_confidence": s.get("avg_confidence"), "min_confidence": s.get("min_confidence"),
        "max_confidence": s.get("max_confidence"), "inference_ms": s.get("inference_ms"),
        "model_version": s.get("model_version"), "status": s.get("status", "Completed"),
        "width": s.get("width"), "height": s.get("height"), "original_path": s.get("original_path"),
        "output_path": s.get("output_path"), "report_path": s.get("report_path"), "extra": s.get("extra") or {},
        "detections": [{"det_index": d["id"], "cls": d["class"], "confidence": d["confidence"], "x": d["x"], "y": d["y"],
                        "w": d["width"], "h": d["height"], "location": d.get("location")} for d in detections],
    }
    sessions().replace_one({"_id": s["id"]}, doc, upsert=True)


def update_session(sid: str, **fields):
    if fields:
        sessions().update_one({"_id": sid}, {"$set": fields})


def get_session(sid: str):
    return _clean(sessions().find_one({"_id": sid}))


SORTS = {"date": "created_at", "weeds": "weed_count", "corn": "corn_count", "confidence": "avg_confidence",
         "name": "filename"}


def list_sessions(q: str = "", type_: str = "", sort: str = "date", order: str = "desc", limit: int = 100, offset: int = 0):
    flt = {}
    if q:
        rx = {"$regex": re.escape(q), "$options": "i"}
        flt["$or"] = [{"filename": rx}, {"_id": rx}]
    if type_:
        flt["type"] = type_
    col = SORTS.get(sort, "created_at")
    cur = sessions().find(flt, {"detections": 0}).sort(col, ASCENDING if order.lower() == "asc" else DESCENDING)
    rows = [_clean(r) for r in cur.skip(offset).limit(limit)]
    return rows, sessions().count_documents(flt)


def delete_session(sid: str) -> bool:
    return sessions().delete_one({"_id": sid}).deleted_count > 0


def clear_all() -> int:
    return sessions().delete_many({}).deleted_count


def statistics() -> dict:
    s = sessions()
    agg = next(s.aggregate([{"$group": {
        "_id": None, "n": {"$sum": 1},
        "images": {"$sum": {"$cond": [{"$eq": ["$type", "image"]}, 1, 0]}},
        "videos": {"$sum": {"$cond": [{"$eq": ["$type", "video"]}, 1, 0]}},
        "lives": {"$sum": {"$cond": [{"$eq": ["$type", "live"]}, 1, 0]}},
        "corn": {"$sum": "$corn_count"}, "weed": {"$sum": "$weed_count"}, "avg_ms": {"$avg": "$inference_ms"}}}]), None) or {}
    conf = next(s.aggregate([{"$unwind": "$detections"},
                             {"$group": {"_id": None, "avg": {"$avg": "$detections.confidence"}}}]), None)
    bins = [(0.95, 1.01), (0.90, 0.95), (0.85, 0.90), (0.80, 0.85), (0.60, 0.80), (0.0, 0.60)]
    hist = []
    for lo, hi in bins:
        row = {"label": f"{int(lo*100)}% - {min(int(hi*100),100)}%", "lo": lo, "hi": hi, "corn": 0, "weed": 0}
        for r in s.aggregate([{"$unwind": "$detections"},
                              {"$match": {"detections.confidence": {"$gte": lo, "$lt": hi}}},
                              {"$group": {"_id": "$detections.cls", "n": {"$sum": 1}}}]):
            if r["_id"] in row:
                row[r["_id"]] = r["n"]
        hist.append(row)
    trend = [{"day": r["_id"], "sessions": r["sessions"], "corn": r["corn"], "weed": r["weed"]} for r in s.aggregate([
        {"$group": {"_id": {"$substr": ["$created_at", 0, 10]}, "sessions": {"$sum": 1},
                    "corn": {"$sum": "$corn_count"}, "weed": {"$sum": "$weed_count"}}},
        {"$sort": {"_id": -1}}, {"$limit": 30}])][::-1]
    recent = [_clean(r) for r in s.find({}, {"detections": 0}).sort("created_at", -1).limit(5)]
    corn, weed = int(agg.get("corn", 0)), int(agg.get("weed", 0))
    tot = corn + weed
    return {
        "total_sessions": agg.get("n", 0), "images_analyzed": agg.get("images", 0), "videos_analyzed": agg.get("videos", 0),
        "live_sessions": agg.get("lives", 0), "total_corn": corn, "total_weed": weed, "total_objects": tot,
        "average_confidence": round(conf["avg"] * 100, 1) if conf and conf["avg"] is not None else None,
        "weed_count_percentage": round(weed / tot * 100, 1) if tot else 0.0,   # object-count share, NOT land area
        "weed_to_corn_ratio": round(weed / corn, 3) if corn else None,
        "average_inference_ms": round(agg["avg_ms"], 1) if agg.get("avg_ms") is not None else None,
        "confidence_histogram": hist, "trend": trend, "recent": recent,
    }
