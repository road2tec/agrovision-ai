"""Download the CornWeed dataset (Zenodo 7961764, CC-BY-4.0) with resume + MD5 verification.

    python scripts/download_dataset.py [--out D:/agrovision_data/raw]
"""
import argparse
import hashlib
import sys
import time
import urllib.request
from pathlib import Path

URL = "https://zenodo.org/api/records/7961764/files/maize_dataset.zip/content"
SIZE = 8693397534
MD5 = "9b409e835b51c0f7b01524dcb1dfeda6"   # published in the Zenodo record metadata


def md5(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def download(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    dst = out / "maize_dataset.zip"
    for attempt in range(1, 200):
        have = dst.stat().st_size if dst.exists() else 0
        if have >= SIZE:
            break
        req = urllib.request.Request(URL, headers={"Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(dst, "ab") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
        except Exception as e:
            print(f"retry {attempt}: {e}", file=sys.stderr)
            time.sleep(5)
    if dst.stat().st_size != SIZE:
        sys.exit(f"incomplete download: {dst.stat().st_size}/{SIZE}")
    got = md5(dst)
    if got != MD5:
        sys.exit(f"MD5 mismatch: {got} != {MD5}")
    print("OK", dst, "md5 verified")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="D:/agrovision_data/raw")
    download(Path(ap.parse_args().out))
