"""Drawing, summary statistics and a small IoU tracker (unique-object counting for video / live)."""
import cv2
import numpy as np

COLORS = {"corn": (129, 185, 16), "weed": (45, 29, 225)}   # BGR of #10b981 (corn) and #e11d48 (weed), same as the UI


def summarize(dets, uncertain_below=0.4):
    corn = sum(d["class"] == "corn" for d in dets)
    weed = sum(d["class"] == "weed" for d in dets)
    tot = corn + weed
    confs = [d["confidence"] for d in dets]
    if not dets:
        status = "No objects detected"
    elif max(confs) < uncertain_below:
        status = "Uncertain"
    else:
        status = "Completed"
    return {
        "total_objects": tot, "weeds_detected": weed, "corn_detected": corn,
        "average_confidence": round(float(np.mean(confs)) * 100, 1) if confs else 0.0,
        "min_confidence": min(confs) if confs else None, "max_confidence": max(confs) if confs else None,
        "weed_percentage": round(weed / tot * 100, 1) if tot else 0.0,   # object-count share (NOT land coverage)
        "status": status,
    }


def draw(bgr, dets, labels=True):
    img = bgr.copy()
    h, w = img.shape[:2]
    th = max(2, round(min(h, w) / 300))
    fs = max(0.4, min(h, w) / 1100)
    for d in dets:
        c = COLORS.get(d["class"], (200, 200, 0))
        x1, y1, x2, y2 = int(d["x"]), int(d["y"]), int(d["x"] + d["width"]), int(d["y"] + d["height"])
        cv2.rectangle(img, (x1, y1), (x2, y2), c, th)
        if labels:
            txt = f'{d["class"].upper()} {d["confidence"] * 100:.0f}%' + (f' #{d["track_id"]}' if "track_id" in d else "")
            (tw, tx), bl = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            y0 = max(y1 - tx - bl - 2, 0)
            cv2.rectangle(img, (x1, y0), (x1 + tw + 6, y0 + tx + bl + 2), c, -1)
            cv2.putText(img, txt, (x1 + 3, y0 + tx + 1), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def iou(a, b):
    ax2, ay2, bx2, by2 = a["x"] + a["width"], a["y"] + a["height"], b["x"] + b["width"], b["y"] + b["height"]
    iw, ih = min(ax2, bx2) - max(a["x"], b["x"]), min(ay2, by2) - max(a["y"], b["y"])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (a["width"] * a["height"] + b["width"] * b["height"] - inter + 1e-9)


class IoUTracker:
    """Greedy same-class IoU tracker. NOTE: with a moving camera, the unique count is an *estimate*."""

    def __init__(self, iou_thr=0.3, max_age=10):
        self.iou_thr, self.max_age, self.tracks, self.next_id, self.frame = iou_thr, max_age, [], 1, 0
        self.unique = {"corn": set(), "weed": set()}

    def update(self, dets):
        self.frame += 1
        unmatched = list(range(len(dets)))
        for t in sorted(self.tracks, key=lambda t: -t["conf"]):
            best, bi = 0, None
            for i in unmatched:
                if dets[i]["class"] != t["class"]:
                    continue
                v = iou(t, dets[i])
                if v > best:
                    best, bi = v, i
            if bi is not None and best >= self.iou_thr:
                d = dets[bi]
                t.update(x=d["x"], y=d["y"], width=d["width"], height=d["height"], conf=d["confidence"], seen=self.frame)
                d["track_id"] = t["id"]
                unmatched.remove(bi)
        for i in unmatched:
            d = dets[i]
            self.tracks.append({"id": self.next_id, "class": d["class"], "x": d["x"], "y": d["y"], "width": d["width"],
                                "height": d["height"], "conf": d["confidence"], "seen": self.frame})
            d["track_id"] = self.next_id
            self.next_id += 1
        self.tracks = [t for t in self.tracks if self.frame - t["seen"] <= self.max_age]
        for d in dets:
            self.unique[d["class"]].add(d["track_id"])
        return dets

    def unique_counts(self):
        return {"corn": len(self.unique["corn"]), "weed": len(self.unique["weed"])}
