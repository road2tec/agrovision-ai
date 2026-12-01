"""List a remote zip's contents via HTTP range requests (no full download)."""
import io, sys, zipfile, urllib.request, collections
URL = sys.argv[1]; SIZE = int(sys.argv[2])
class R(io.RawIOBase):
    def __init__(s): s.pos = 0; s.cache = {}
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s, o, w=0):
        s.pos = o if w == 0 else (s.pos + o if w == 1 else SIZE + o); return s.pos
    def read(s, n=-1):
        if n < 0: n = SIZE - s.pos
        n = min(n, SIZE - s.pos)
        if n <= 0: return b""
        blk = max(n, 1 << 20)
        end = min(s.pos + blk, SIZE) - 1
        req = urllib.request.Request(URL, headers={"Range": f"bytes={s.pos}-{end}"})
        d = urllib.request.urlopen(req, timeout=60).read()
        r = d[:n]; s.pos += len(r); return r
z = zipfile.ZipFile(R())
names = z.namelist(); print("entries:", len(names))
by = collections.Counter()
for i in z.infolist():
    parts = i.filename.split("/"); by["/".join(parts[:-1][:3]) + " ." + i.filename.rsplit(".", 1)[-1]] += 1
for k, v in sorted(by.items()): print(v, k)
print([n for n in names if not n.endswith("/")][:12])

print("-----")
for i in z.infolist():
    if i.filename.count("/") == 1 and not i.filename.endswith("/"):
        d = z.read(i).decode("utf-8", "replace"); print("##", i.filename, i.file_size); print(d[:700])
import re
pre = collections.Counter(re.sub(r"_?(bonirob_)?color_\d+.*", "", n.split("/")[-1]) for n in names if n.startswith("maize_dataset/data/") and n.endswith(".png"))
print(pre)
t = z.read("maize_dataset/data/" + [n for n in names if n.startswith("maize_dataset/data/") and n.endswith(".txt")][0].split("/")[-1]).decode()
print(t[:300])
