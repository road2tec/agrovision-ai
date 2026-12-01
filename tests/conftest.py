"""Test fixtures. Uses the real models/best.pt when present; otherwise an UNTRAINED fixture (plumbing tests only)."""
import os
import sys
import uuid
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TEST_DB = "agrovision_pytest_" + uuid.uuid4().hex[:6]
os.environ["AGRO_MONGO_DB"] = TEST_DB                 # isolated database, dropped at the end
os.environ["AGRO_DATA_DIR"] = str(ROOT / "backend" / "data_test")

REAL_MODEL = ROOT / "models" / "best.pt"
UNTRAINED = False
if not REAL_MODEL.exists():
    import torch
    from ultralytics import YOLO
    tmp = ROOT / "backend" / "data_test"
    tmp.mkdir(parents=True, exist_ok=True)
    m = YOLO("yolov8n.yaml")
    m.model.nc, m.model.names = 2, {0: "corn", 1: "weed"}
    p = tmp / "untrained_fixture.pt"
    torch.save({"model": m.model.half(), "train_args": {}}, p)
    os.environ["AGRO_MODEL_PATH"] = str(p)
    UNTRAINED = True


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from backend.app.main import app
    with TestClient(app) as c:
        yield c
    from backend.app import db
    db._db().client.drop_database(TEST_DB)
    import shutil
    shutil.rmtree(ROOT / "backend" / "data_test", ignore_errors=True)


@pytest.fixture(scope="session")
def untrained():
    return UNTRAINED


def make_jpeg(w=640, h=480, color=(60, 140, 60)):
    img = np.full((h, w, 3), color, np.uint8)
    cv2.rectangle(img, (100, 100), (220, 300), (30, 200, 30), -1)
    ok, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()


@pytest.fixture()
def jpeg():
    return make_jpeg()
