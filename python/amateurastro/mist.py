"""Download MIST v1.2 stellar evolution tracks (MESA models) and shrink them for the C++ engine.

    python -m amateurastro.mist            # all metallicities (~660 MB download, ~60 MB kept)
    python -m amateurastro.mist p0.00      # just solar

Writes data/mist/feh_<tag>.txt, one block per initial mass:
    TRACK <initial_mass> <n_rows>
    <eep> <star_age_yr> <star_mass> <log_L> <log_Teff> <log_R> <phase>
MIST phases: -1 pre-MS, 0 MS, 2 RGB, 3 core He burning, 4 early AGB, 5 TP-AGB, 6 post-AGB, 9 Wolf-Rayet.
"""
import functools
import io
import sys
import tarfile
import urllib.request
from pathlib import Path

from amateurastro import db

URL = "https://mist.science/data/tarballs_v1.2/MIST_v1.2_feh_{tag}_afe_p0.0_vvcrit0.4_EEPS.txz"
TAGS = ["m1.00", "m0.50", "m0.25", "p0.00", "p0.25", "p0.50"]
KEEP = ["star_age", "star_mass", "log_L", "log_Teff", "log_R", "phase"]
OUT = db.ROOT / "data" / "mist"


def shrink_eep(text: str) -> list[str]:
    """Rows of one .track.eep file -> '<eep> <KEEP columns>' lines. Row i is EEP i+1 (MIST convention)."""
    lines = text.splitlines()
    first_data = next(i for i, line in enumerate(lines) if line.strip() and not line.startswith("#"))
    names = lines[first_data - 1].lstrip("#").split()  # last header line holds the column names
    idx = [names.index(k) for k in KEEP]
    out = []
    for eep, line in enumerate(lines[first_data:], start=1):
        v = line.split()
        if v:
            *nums, phase = (float(v[i]) for i in idx)  # phase is stored as a float in MIST
            out.append(f"{eep} " + " ".join(f"{x:.8g}" for x in nums) + f" {int(phase)}")
    return out


def fetch(tag: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / f"feh_{tag}.txt"
    if dest.exists():
        print(f"{dest.name} already there")
        return dest
    print(f"downloading {tag} ...", flush=True)
    with urllib.request.urlopen(URL.format(tag=tag)) as r:
        blob = r.read()
    tracks = []
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:xz") as tar:
        for m in tar:  # read members in memory only; nothing is extracted to disk
            if m.isfile() and m.name.endswith(".track.eep"):
                mass = int(Path(m.name).name[:5]) / 100.0  # '00100M.track.eep' -> 1.00 Msun
                rows = shrink_eep(tar.extractfile(m).read().decode())
                tracks.append((mass, rows))
    tracks.sort()
    tmp = dest.with_suffix(".part")
    with open(tmp, "w") as f:
        for mass, rows in tracks:
            f.write(f"TRACK {mass:.2f} {len(rows)}\n")
            f.write("\n".join(rows) + "\n")
    tmp.replace(dest)  # only a complete file gets the real name
    print(f"{dest.name}: {len(tracks)} tracks", flush=True)
    return dest


@functools.cache
def engine():
    """The C++ engine with all downloaded tracks loaded (once per process, ~1 s).
    Build it first: see cpp/CMakeLists.txt or the README."""
    from amateurastro import stellar_engine
    for t in TAGS:  # first use after pip install (or a cut-off one): get missing tracks
        if not (OUT / f"feh_{t}.txt").exists():
            try:
                db.asset(OUT / f"feh_{t}.txt")  # our shrunk copy: 89 MB in all
            except OSError:
                fetch(t)  # fall back to mist.science (~660 MB, shrunk here)
    return stellar_engine.Engine(str(OUT))


if __name__ == "__main__":
    for t in sys.argv[1:] or TAGS:
        fetch(t)
