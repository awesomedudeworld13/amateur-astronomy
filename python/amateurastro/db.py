"""Local SQLite cache for everything we pull from the archives."""
import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

# One home for data and models, in a source checkout or after a pip install.
def _home() -> tuple[Path, bool]:
    """(where data/ and models/ live, is it a source checkout): $AMATEURASTRO_HOME if set, else the repo
    root when running from a checkout, else ~/.amateurastro (a pip install)."""
    if os.environ.get("AMATEURASTRO_HOME"):
        return Path(os.environ["AMATEURASTRO_HOME"]), False
    repo = Path(__file__).resolve().parents[2]
    if (repo / "pyproject.toml").exists() and (repo / "data").exists():
        return repo, True
    return Path.home() / ".amateurastro", False


ROOT, IN_CHECKOUT = _home()
DB_PATH = ROOT / "data" / "astro.db"

RELEASES = "https://github.com/awesomedudeworld13/amateur-astronomy/releases/download/"

# Every file amateurastro downloads: name -> (GitHub release, SHA-256 checksum). A copy whose checksum doesn't
# match is outdated (a newer release changed the entry here) and gets downloaded again; a download that
# doesn't match is refused, so a tampered or corrupted file is never used. To publish a new version of a
# file: upload it to a new release and change its entry.
ASSETS = {
    "feh_m1.00.txt": ("data-v1", "0821f88b99317e65ec9063895cf347effe021516a88f2a24cbe223d7e10598f4"),
    "feh_m0.50.txt": ("data-v1", "6f1730d981b05ccb5230eee42a770ebcb6fff8da48d17603aada8a0ebdd84cc2"),
    "feh_m0.25.txt": ("data-v1", "879deda396b3f8f5a5f045f2da88798f3e321311ef2f8ce05d4e2d957e68e852"),
    "feh_p0.00.txt": ("data-v1", "3fd557ff67ba4a19135810eb0556b55f8eab040ab310fb7910049c968315294e"),
    "feh_p0.25.txt": ("data-v1", "ddaef487ed73b1042e31432bfaa15d54a3003af71aace6e4ef9d9733dfd7139e"),
    "feh_p0.50.txt": ("data-v1", "25c985e4700e16bc83bfcf4cc14a6f94680dbdc22163fb2631a93a7eb8ddeb15"),
    "mass_hi.txt": ("data-v1", "2eeb2b32bfd38d6c5dfbf4222cc1c4186e9129be6fa8f73bd4eb9b83b33d72bd"),
    "mass_lo.txt": ("data-v1", "cc5465e996dd97ceb95945ca98b0d980f0c096d9cf3e878daa61594aa2843141"),
    "mass_mid.txt": ("data-v1", "d62026ea210d8634079c3b545aa16125637702f57e8c338b77a5289edc0c8b8e"),
    "mass_support.npy": ("data-v1", "7790b64cb73eec4c929add9a5bcecdddcb931b523250148dd716a19074183772"),
    "transients_lgbm.txt": ("data-v1", "2da33351df0f4fc21f8080826abdeea35e67e8d8345cba10c1aaa6bbdca3b6c9"),
    "xp_mlp.pt": ("data-v1", "bd6843c0f6ac2d0da0a923cf996109831ae7bdbd91d0fe75a51ec448229dbc19"),
    "amateurastro-app-win.jar": ("app-v1", "4c41b26225dd436e1cf66d57e6ae79176e9833937e30bad9d9a22f821522e8bc"),
    "amateurastro-app-mac.jar": ("app-v1", "6fd1a733b8004a4f2ab7e00d6a833bd017d13bd62facc72225bbddd8999b3d53"),
    "amateurastro-app-mac-aarch64.jar": ("app-v1", "3e767c37e2d8c8d94f723bcd62a4b0d6f123c0cc66730842956c6784049e4929"),
    "amateurastro-app-linux.jar": ("app-v1", "95be23bedb32213f590c385627004107a05b480c7ec00400cee491fd0bb550c4"),
}
_checked: set[Path] = set()  # files already verified in this session (hashing 90 MB once is enough)


def sha256(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def asset(p: Path) -> Path:
    """A downloadable file (e.g. ROOT / "models" / "mass_mid.txt"): fetched on first use, re-fetched when this
    version of amateurastro expects a different one, and refused if its checksum doesn't match.
    In a source checkout, files you made yourself (retrained models) are left alone."""
    import time, urllib.request
    if p.name not in ASSETS:  # not a release file: fine if it's yours (e.g. a model you trained), never downloaded
        if p.exists():
            return p
        raise KeyError(f"{p.name} is not one of amateurastro's downloadable files")
    release, digest = ASSETS[p.name]
    if p.exists() and (p in _checked or IN_CHECKOUT or sha256(p) == digest):
        _checked.add(p)
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    print(f"{'Updating' if p.exists() else 'First use: downloading'} {p.name} ...", flush=True)
    tmp = p.with_name(p.name + ".part")
    for attempt in range(4):  # home connections drop mid-download: try again
        try:
            urllib.request.urlretrieve(RELEASES + release + "/" + p.name, tmp)
            break
        except OSError:
            if attempt == 3:
                raise
            print("  connection dropped, retrying ...", flush=True)
            time.sleep(5 * (attempt + 1))
    if sha256(tmp) != digest:
        tmp.unlink()
        raise RuntimeError(f"{p.name} downloaded, but its checksum is wrong (corrupted or tampered with), so it "
                           "wasn't used. Try again; if it keeps happening, please report it.")
    tmp.replace(p)  # only a complete, verified file gets the real name
    _checked.add(p)
    return p

SCHEMA = """
CREATE TABLE IF NOT EXISTS stars (          -- Gaia DR3 gaia_source + astrophysical_parameters
    source_id       INTEGER PRIMARY KEY,
    ra REAL, dec REAL,                      -- deg (J2016)
    parallax REAL, distance_pc REAL,        -- mas, pc (1000/parallax)
    pmra REAL, pmdec REAL,                  -- mas/yr
    radial_velocity REAL,                   -- km/s
    phot_g_mean_mag REAL, bp_rp REAL,
    teff REAL, logg REAL, mh REAL,          -- K, log cgs, [M/H] dex (GSP-Phot)
    radius REAL, lum REAL, mass REAL,       -- R_sun, L_sun, M_sun (FLAME)
    age REAL,                               -- Gyr (FLAME)
    evolstage INTEGER,                      -- FLAME evolutionary stage (100-1300, MIST EEP-like)
    fetched_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS planets (        -- NASA Exoplanet Archive pscomppars
    pl_name     TEXT PRIMARY KEY,
    hostname    TEXT,
    gaia_dr3_id INTEGER,                    -- joins to stars.source_id
    pl_orbsmax REAL,                        -- AU
    pl_rade REAL, pl_bmasse REAL,           -- Earth radii, Earth masses
    pl_orbper REAL, pl_eqt REAL,            -- days, K
    st_teff REAL, st_rad REAL, st_mass REAL,
    st_lum REAL,                            -- log10(L/L_sun)
    st_age REAL, sy_dist REAL,              -- Gyr, pc
    fetched_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS star_params (     -- every estimated parameter, from any method
    source_id INTEGER,
    param  TEXT,                             -- mass, teff, logg, mh, alpham, fe_h, c_fe, mg_fe, ...
    value REAL, lo REAL, hi REAL,            -- median and 16th-84th percentile (same units as stars)
    method TEXT,                             -- ml_photometry, xp_mlp, hipparcos_bv, ...
    fetched_at TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (source_id, param, method)
);
CREATE TABLE IF NOT EXISTS aliases (         -- other catalogs' names for our stars
    source_id INTEGER,                       -- Gaia DR3 id, or NEGATIVE for stars we created
    catalog TEXT,                            -- 'hip', 'ztf', 'user', ...
    ext_id  TEXT,
    PRIMARY KEY (catalog, ext_id)
);
CREATE TABLE IF NOT EXISTS objects (        -- SIMBAD name resolution
    name        TEXT PRIMARY KEY,           -- what we asked for
    main_id     TEXT,
    otype       TEXT,                       -- e.g. 'RSG*', 'YSO', 'PM*'
    sp_type     TEXT,
    gaia_dr3_id INTEGER,
    fetched_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


def connect(path=DB_PATH) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    # note: one-off migration from milestone 6a's table; delete once every DB has run it
    if con.execute("SELECT 1 FROM sqlite_master WHERE name='mass_estimates'").fetchone():
        with con:
            con.execute("INSERT OR REPLACE INTO star_params (source_id, param, value, lo, hi, method, fetched_at) "
                        "SELECT source_id, 'mass', mass, mass_lo, mass_hi, method, fetched_at FROM mass_estimates")
            con.execute("DROP TABLE mass_estimates")
    return con


def _plain(v):
    """sqlite3 silently stores numpy/astropy scalars as BLOBs (raw bytes); convert or refuse."""
    if isinstance(v, np.generic):
        return v.item()
    if v is None or isinstance(v, (int, float, str)):
        return v
    raise TypeError(f"refusing to store {type(v).__name__} in SQLite: {v!r}")


def upsert(con: sqlite3.Connection, table: str, df: pd.DataFrame) -> int:
    """Insert or replace rows. `table` comes from our own code, never user input."""
    if df.empty:
        return 0
    clean = df.astype(object).where(df.notna(), None)  # NaN/<NA> -> None, stored as NULL
    rows = [tuple(_plain(v) for v in row) for row in clean.itertuples(index=False, name=None)]
    cols = ",".join(df.columns)
    marks = ",".join("?" * len(df.columns))
    with con:
        con.executemany(f"INSERT OR REPLACE INTO {table} ({cols}) VALUES ({marks})", rows)
    return len(df)
