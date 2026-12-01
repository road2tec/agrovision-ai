"""Independent validation of the prepared YOLO dataset (run after prepare_dataset.py).

Checks: image/label pairing, readable images, label format and ranges, class ids, split leakage (shared stream+frame
neighbourhood between splits), exact-duplicate files across splits, class distribution and imbalance.
    python scripts/validate_dataset.py --dataset dataset
Exit code 1 when a hard error is found.
"""
import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

import cv2

FRAME = re.compile(r"^(?P<stream>.+?)_color_(?P<n>\d+)$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--min-gap", type=int, default=3, help="min frame-number distance between different splits")
    a = ap.parse_args()
    root = Path(a.dataset)
    errors, warns = [], []
    cls = {sp: collections.Counter() for sp in ("train", "val", "test")}
    frames = collections.defaultdict(list)
    hashes = {}
    counts = {}
    for sp in ("train", "val", "test"):
        imgs = sorted((root / "images" / sp).glob("*.jpg"))
        counts[sp] = len(imgs)
        if not imgs:
            errors.append(f"{sp}: no images")
        for f in imgs:
            lab = root / "labels" / sp / (f.stem + ".txt")
            if not lab.exists():
                errors.append(f"missing label: {lab.name}")
                continue
            im = cv2.imread(str(f))
            if im is None:
                errors.append(f"corrupt image: {f.name}")
            for ln in lab.read_text().splitlines():
                p = ln.split()
                try:
                    c, *v = int(p[0]), *map(float, p[1:])
                    assert len(v) == 4 and c in (0, 1) and all(0 <= x <= 1 for x in v) and v[2] > 0 and v[3] > 0
                except Exception:
                    errors.append(f"bad label line in {lab.name}: {ln!r}")
                    continue
                cls[sp][c] += 1
            h = hashlib.md5(f.read_bytes()).hexdigest()
            if h in hashes and hashes[h][0] != sp:
                errors.append(f"identical image in {hashes[h][0]} and {sp}: {f.name}")
            hashes.setdefault(h, (sp, f.name))
            m = FRAME.match(f.stem)
            if m:
                frames[m["stream"]].append((int(m["n"]), sp))
    for st, lst in frames.items():
        lst.sort()
        for (n1, s1), (n2, s2) in zip(lst, lst[1:]):
            if s1 != s2 and n2 - n1 < a.min_gap:
                errors.append(f"possible leakage: {st} frames {n1}({s1}) / {n2}({s2}) are {n2 - n1} apart")
    tot = collections.Counter()
    for sp in cls:
        tot.update(cls[sp])
    if tot and min(tot.values()) / max(tot.values()) < 0.5:
        warns.append(f"class imbalance: corn={tot[0]} weed={tot[1]}")
    rep = {"images": counts, "boxes": {sp: {"corn": c[0], "weed": c[1]} for sp, c in cls.items()},
           "errors": errors[:50], "n_errors": len(errors), "warnings": warns}
    print(json.dumps(rep, indent=2))
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
