import io
import json
import time

import cv2
import numpy as np


def test_health_and_model(client):
    h = client.get("/api/health").json()
    assert h["model_loaded"] is True and h["database_connected"] is True and h["database"] == "mongodb"
    info = client.get("/api/model/info").json()
    assert info["parameters"] > 0 and info["device"] in ("cpu", "cuda:0")


def test_image_detection_schema_and_persistence(client, jpeg):
    r = client.post("/api/detect/image", files={"image": ("field.jpg", jpeg, "image/jpeg")}, params={"conf": 0.05})
    assert r.status_code == 200, r.text
    d = r.json()
    for k in ("session_id", "summary", "detections", "image_dimensions", "inference_ms", "annotated_url", "timestamp", "model_version"):
        assert k in d
    s = d["summary"]
    assert s["total_objects"] == s["weeds_detected"] + s["corn_detected"] == len(d["detections"])
    assert d["image_dimensions"] == {"width": 640, "height": 480}
    for det in d["detections"]:
        assert det["class"] in ("corn", "weed") and 0 <= det["confidence"] <= 1 and det["width"] > 0
    assert client.get(d["annotated_url"]).status_code == 200
    # persisted + retrievable + listed
    assert client.get(f"/api/detections/{d['session_id']}").json()["session_id"] == d["session_id"]
    items = client.get("/api/detections/history").json()["items"]
    assert any(i["id"] == d["session_id"] for i in items)


def test_input_validation(client, jpeg):
    assert client.post("/api/detect/image", files={"image": ("x.txt", b"hello", "text/plain")}).status_code == 415
    assert client.post("/api/detect/image", files={"image": ("x.jpg", b"not an image", "image/jpeg")}).status_code == 400
    assert client.post("/api/detect/image", files={"image": ("x.jpg", b"", "image/jpeg")}).status_code == 400
    assert client.post("/api/detect/image", files={"image": ("../../evil.jpg", jpeg, "image/jpeg")}).status_code == 200
    assert client.get("/api/files/..%2f..%2fetc.passwd").status_code in (404, 422)
    assert client.get("/api/detections/doesnotexist").status_code == 404
    assert client.get("/api/reports/pdf", params={"id": "nope"}).status_code == 404


def test_reports(client, jpeg):
    sid = client.post("/api/detect/image", files={"image": ("r.jpg", jpeg, "image/jpeg")}, params={"conf": 0.05}).json()["session_id"]
    pdf = client.get("/api/reports/pdf", params={"id": sid})
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF" and len(pdf.content) > 2000
    c1 = client.get("/api/reports/csv", params={"id": sid})
    assert c1.status_code == 200 and c1.text.splitlines()[0].startswith("session_id,index,class")
    c2 = client.get("/api/reports/csv")
    assert "weed_count_percentage" in c2.text.splitlines()[0] and sid in c2.text


def test_statistics_and_weed_percentage_zero_division(client):
    st = client.get("/api/detections/statistics").json()
    assert st["total_sessions"] >= 1
    assert 0 <= st["weed_count_percentage"] <= 100
    if st["total_objects"] == 0:
        assert st["weed_count_percentage"] == 0.0     # division by zero handled


def test_video_pipeline(client, tmp_path):
    p = tmp_path / "t.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for i in range(30):
        f = np.full((240, 320, 3), (50, 130, 50), np.uint8)
        cv2.rectangle(f, (20 + i * 3, 60), (100 + i * 3, 200), (20, 200, 20), -1)
        w.write(f)
    w.release()
    with open(p, "rb") as fh:
        r = client.post("/api/detect/video", files={"video": ("t.mp4", fh, "video/mp4")}, params={"conf": 0.05})
    assert r.status_code == 200
    sid = r.json()["session_id"]
    for _ in range(120):
        s = client.get(f"/api/detect/video/{sid}/status").json()
        if s["status"] in ("done", "error"):
            break
        time.sleep(1)
    assert s["status"] == "done", s
    res = s["result"]
    assert res["extra"]["frames_total"] == 30 and res["annotated_url"].endswith(".mp4")
    out = client.get(res["annotated_url"])
    assert out.status_code == 200 and len(out.content) > 1000
    assert client.post("/api/detect/video", files={"video": ("t.exe", b"x", "application/octet-stream")}).status_code == 415
    assert client.get("/api/reports/pdf", params={"id": sid}).content[:4] == b"%PDF"


def test_live_websocket(client, jpeg):
    with client.websocket_connect("/api/detect/live") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_text(json.dumps({"action": "config", "conf": 0.05}))
        ws.send_bytes(jpeg)
        m = ws.receive_json()
        assert m["type"] == "result" and "current" in m and "unique_estimate" in m and m["fps"] > 0
        ws.send_bytes(b"garbage")
        assert ws.receive_json()["type"] == "error"
        ws.send_text(json.dumps({"action": "stop"}))


def test_delete_and_clear(client, jpeg):
    sid = client.post("/api/detect/image", files={"image": ("d.jpg", jpeg, "image/jpeg")}).json()["session_id"]
    assert client.delete(f"/api/detections/{sid}").status_code == 200
    assert client.get(f"/api/detections/{sid}").status_code == 404
    assert client.delete("/api/detections/history").json()["deleted"] >= 0
    assert client.get("/api/detections/history").json()["total"] == 0
