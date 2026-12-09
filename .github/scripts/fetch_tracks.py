"""Download the six MIST track files into data/mist/ for the C++ tests, checked against the checksums
pinned in python/amateurastro/db.py (the one list of downloads; read as text so this needs only the
standard library). Files already present with the right checksum are kept.

    python .github/scripts/fetch_tracks.py
"""
import hashlib
import re
import sys
import urllib.request
from pathlib import Path

root = Path(__file__).resolve().parents[2]
db = (root / "python" / "amateurastro" / "db.py").read_text(encoding="utf-8")
releases = re.search(r'RELEASES = "([^"]+)"', db).group(1)
tracks = re.findall(r'"(feh_[mp]\d\.\d\d\.txt)": \("([\w.-]+)", "([0-9a-f]{64})"\)', db)
if len(tracks) != 6:
    sys.exit(f"expected 6 track entries in db.py, found {len(tracks)}")

out = root / "data" / "mist"
out.mkdir(parents=True, exist_ok=True)
for name, release, digest in tracks:
    dest = out / name
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == digest:
        print(f"{name}: cached")
        continue
    urllib.request.urlretrieve(f"{releases}{release}/{name}", dest)
    got = hashlib.sha256(dest.read_bytes()).hexdigest()
    if got != digest:
        dest.unlink()
        sys.exit(f"{name}: checksum mismatch ({got})")
    print(f"{name}: downloaded")
