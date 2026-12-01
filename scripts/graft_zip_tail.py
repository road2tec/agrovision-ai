"""Make a partially downloaded Zenodo zip readable: fetch only the zip tail (central directory) by HTTP range and
write it at its true offset (the unread middle stays sparse). Entries fully inside the downloaded prefix read normally and
zipfile verifies each entry's CRC32 on read. Entries beyond the prefix (the unlabelled 'testing/' images) are not usable.
    python scripts/graft_zip_tail.py D:/agrovision_data/raw/maize_dataset.zip
"""
import sys, urllib.request
URL = "https://zenodo.org/api/records/7961764/files/maize_dataset.zip/content"
SIZE = 8693397534
TAIL = 6 << 20
path = sys.argv[1]
req = urllib.request.Request(URL, headers={"Range": f"bytes={SIZE - TAIL}-{SIZE - 1}"})
tail = urllib.request.urlopen(req, timeout=120).read()
assert len(tail) == TAIL
with open(path, "r+b") as f:
    f.seek(0, 2)
    have = f.tell()
    assert have < SIZE - TAIL, "download already past the tail; nothing to graft"
    f.truncate(SIZE)
    f.seek(SIZE - TAIL)
    f.write(tail)
print("grafted tail; prefix bytes available:", have)
