"""Application configuration (all paths resolved relative to the project root; override with env vars)."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_env_file(path: Path):
    """Read KEY=VALUE lines from .env. Variables already set in the system environment take precedence."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = (s.strip() for s in line.split("=", 1))
        value = value.strip("\"'")
        if value:
            os.environ.setdefault(key, value)


_load_env_file(ROOT / ".env")


def _p(env: str, default: Path) -> Path:
    p = Path(os.environ.get(env) or default)
    return (p if p.is_absolute() else ROOT / p).resolve()     # relative paths are relative to the project folder


MODEL_PATH = _p("AGRO_MODEL_PATH", ROOT / "models" / "best.pt")
MODEL_INFO_PATH = _p("AGRO_MODEL_INFO", ROOT / "models" / "model_info.json")
DATA_DIR = _p("AGRO_DATA_DIR", ROOT / "backend" / "data")
MONGO_URI = os.environ.get("AGRO_MONGO_URI", "mongodb://127.0.0.1:27017")
MONGO_DB = os.environ.get("AGRO_MONGO_DB", "agrovision")
UPLOAD_DIR = DATA_DIR / "uploads"          # controlled temp storage for inputs
OUTPUT_DIR = DATA_DIR / "outputs"          # annotated images / videos
REPORT_DIR = ROOT / "reports"
FRONTEND_DIST = ROOT / "dist"

MAX_IMAGE_MB = 20
MAX_VIDEO_MB = 500
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

CLASS_NAMES = {0: "corn", 1: "weed"}

DEFAULTS = {          # overridden by models/model_info.json (values chosen on the validation set)
    "imgsz": 640,
    "conf_threshold": 0.25,
    "iou_threshold": 0.5,
    "uncertain_below": 0.40,   # if detections exist but the best one is below this -> "Uncertain"
}


def load_model_info() -> dict:
    info = {}
    if MODEL_INFO_PATH.exists():
        try:
            info = json.loads(MODEL_INFO_PATH.read_text(encoding="utf-8"))
        except Exception:
            info = {}
    return info


def ensure_dirs():
    for d in (DATA_DIR, UPLOAD_DIR, OUTPUT_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)
