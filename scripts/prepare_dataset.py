"""Validate and convert CornWeed into a leakage-safe YOLO dataset (0=corn, 1=weed).

Steps: read zip -> drop corrupt images / invalid labels -> remap classes (source: 0=Weeds, 1=Maize; others dropped)
-> group consecutive frames into recording streams -> assign contiguous *blocks* to train/val/test (no neighbouring
frames across splits) -> drop near-duplicate frames (dHash) -> write JPEGs + labels + statistics.

    python scripts/prepare_dataset.py --zip D:/agrovision_data/raw/maize_dataset.zip --out dataset
Augmentation is NOT applied here: it is applied online to the training split only (Ultralytics pipeline).
"""
import argparse
import collections
import json
import random
import re
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np

SRC_TO_NEW = {0: 1, 1: 0}                    # source Weeds(0)->weed(1), Maize(1)->corn(0)
NAMES = {0: "corn", 1: "weed"}
FRAME_RE = re.compile(r"^(?P<stream>.+?)_color_(?P<n>\d+)$")


def dhash(img, size=8):
    g = cv2.cvtColor(cv2.resize(img, (size + 1, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return (g[:, 1:] > g[:, :-1]).flatten()


def parse_label(txt: str):
    """Returns (rows, problems). rows are [newcls,cx,cy,w,h]; unknown classes (e.g. crop-row) are dropped."""
    rows, probs, dropped = [], [], 0
    for ln in txt.splitlines():
        p = ln.split()
        if not p:
            continue
        if len(p) != 5:
            probs.append("bad-field-count")
            continue
        try:
            c = int(float(p[0]))
            cx, cy, w, h = map(float, p[1:])
        except ValueError:
            probs.append("non-numeric")
            continue
        if c not in SRC_TO_NEW:
            dropped += 1
            continue
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        if w <= 0 or h <= 0 or w * h < 1e-6:
            probs.append("degenerate-box")
            continue
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(1, x2), min(1, y2)   # clip to image
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            probs.append("outside-image")
            continue
        rows.append([SRC_TO_NEW[c], (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
    return rows, probs, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="D:/agrovision_data/raw/maize_dataset.zip")
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--block", type=int, default=60, help="contiguous frames per split block")
    ap.add_argument("--gap", type=int, default=4, help="frames dropped at val/test block edges")
    ap.add_argument("--thin", type=int, default=3, help="keep every Nth frame inside a block")
    ap.add_argument("--hash-thr", type=int, default=4, help="max dHash Hamming distance to count as duplicate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jpeg-q", type=int, default=95)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    rnd = random.Random(a.seed)
    z = zipfile.ZipFile(a.zip)
    stems = sorted(n[len("maize_dataset/data/"):-4] for n in z.namelist() if n.startswith("maize_dataset/data/") and n.endswith(".png"))
    have_txt = {n[len("maize_dataset/data/"):-4] for n in z.namelist() if n.startswith("maize_dataset/data/") and n.endswith(".txt")}
    stats = collections.Counter()
    streams = collections.defaultdict(list)
    for s in stems:
        m = FRAME_RE.match(s)
        if not m:
            stats["skipped_bad_name"] += 1
            continue
        if s not in have_txt:
            stats["skipped_missing_label"] += 1      # missing label != negative image
            continue
        streams[m["stream"]].append((int(m["n"]), s))
    clean = {}
    for st, items in streams.items():
        items.sort()
        ok = []
        for n, s in items:
            img = cv2.imdecode(np.frombuffer(z.read(f"maize_dataset/data/{s}.png"), np.uint8), cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                stats["removed_corrupt_image"] += 1
                continue
            rows, probs, dropped = parse_label(z.read(f"maize_dataset/data/{s}.txt").decode("utf-8", "replace"))
            stats["labels_dropped_other_class"] += dropped
            for p in probs:
                stats["invalid_label_" + p] += 1
            ok.append((n, s, img.shape[:2], rows, dhash(img)))
        clean[st] = ok
    # contiguous blocks per stream -> split assignment (stratified by stream)
    split_of, buckets = {}, collections.defaultdict(list)
    for st, items in clean.items():
        blocks, cur = [], []
        for it in items:
            if cur and (it[0] - cur[0][0] >= a.block or it[0] - cur[-1][0] > 5):   # new block on size or temporal gap
                blocks.append(cur)
                cur = []
            cur.append(it)
        if cur:
            blocks.append(cur)
        rnd.shuffle(blocks)
        nb = len(blocks)
        n_val, n_test = max(1, round(nb * 0.1)), max(1, round(nb * 0.1))
        for i, b in enumerate(blocks):
            buckets["test" if i < n_test else "val" if i < n_test + n_val else "train"].append((st, b))
    kept = collections.defaultdict(list)
    for sp, blks in buckets.items():
        for st, b in blks:
            seq = b[a.gap:-a.gap] if sp != "train" and len(b) > 2 * a.gap + 1 else b   # buffer around held-out blocks
            last_hash = None
            for j, it in enumerate(seq):
                if j % a.thin:
                    continue
                if last_hash is not None and int((it[4] != last_hash).sum()) <= a.hash_thr:
                    stats["removed_near_duplicate"] += 1
                    continue
                last_hash = it[4]
                kept[sp].append((st, it))
    # write
    cls_count = {sp: collections.Counter() for sp in kept}
    neg = collections.Counter()
    for sp, lst in kept.items():
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
        for st, (n, s, hw, rows, _) in lst:
            img = cv2.imdecode(np.frombuffer(z.read(f"maize_dataset/data/{s}.png"), np.uint8), cv2.IMREAD_COLOR)
            cv2.imwrite(str(out / "images" / sp / f"{s}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, a.jpeg_q])
            (out / "labels" / sp / f"{s}.txt").write_text(
                "".join(f"{int(r[0])} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.6f}\n" for r in rows), encoding="utf-8")
            for r in rows:
                cls_count[sp][NAMES[int(r[0])]] += 1
            if not rows:
                neg[sp] += 1
    root = out.resolve().as_posix()
    (out / "data.yaml").write_text(
        f"# CornWeed-derived dataset (see dataset_sources.md)\npath: {root}\ntrain: images/train\nval: images/val\n"
        f"test: images/test\nnc: 2\nnames:\n  0: corn\n  1: weed\n", encoding="utf-8")
    streams_by_split = {sp: sorted({st for st, _ in lst}) for sp, lst in kept.items()}
    st_json = {
        "source": "CornWeed Dataset, Zenodo 10.5281/zenodo.7961764 (CC-BY-4.0)",
        "images": {sp: len(v) for sp, v in kept.items()}, "images_total": sum(len(v) for v in kept.values()),
        "boxes_per_class": {sp: dict(c) for sp, c in cls_count.items()},
        "boxes_total": {n: sum(c[n] for c in cls_count.values()) for n in NAMES.values()},
        "negative_images_no_objects": dict(neg), "validation_counters": dict(stats),
        "streams_present_per_split": streams_by_split,
        "params": {"block": a.block, "gap": a.gap, "thin": a.thin, "hash_thr": a.hash_thr, "seed": a.seed},
        "source_images_labelled": sum(len(v) for v in clean.values()),
        "note": "Split by contiguous temporal blocks within each recording stream (neighbouring frames never cross splits). "
                "Originally 0=Weeds,1=Maize; remapped to 0=corn,1=weed. Third 'crop-row' labels (if any) dropped.",
    }
    (out / "dataset_statistics.json").write_text(json.dumps(st_json, indent=2), encoding="utf-8")
    print(json.dumps(st_json, indent=2))


if __name__ == "__main__":
    main()
