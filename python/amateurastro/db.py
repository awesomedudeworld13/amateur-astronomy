"""Local SQLite cache for everything we pull from the archives."""
import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

# One home for data and models, in a source checkout or after a pip install.
def _home() -> Path:
    """Where data/ and models/ live: $AMATEURASTRO_HOME if set, else the source checkout (repo root)
    when running from it, else ~/.amateurastro (a pip install)."""
    if os.environ.get("AMATEURASTRO_HOME"):
        return Path(os.environ["AMATEURASTRO_HOME"])
    repo = Path(__file__).resolve().parents[2]
    return repo if (repo / "data").exists() else Path.home() / ".amateurastro"


ROOT = _home()
DB_PATH = ROOT / "data" / "astro.db"

# Trained models and shrunk MIST tracks, published as GitHub release files (same file names).
ASSETS_URL = "https://github.com/awesomedudeworld13/amateur-astronomy/releases/download/data-v1/"


def asset(p: Path, url: str | None = None) -> Path:
    """A model/track file (e.g. ROOT / "models" / "mass_mid.txt"), downloaded on first use."""
    import time, urllib.request
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        print(f"First use: downloading {p.name} ...", flush=True)
        tmp = p.with_name(p.name + ".part")
        for attempt in range(4):  # home connections drop mid-download: try again
            try:
                urllib.request.urlretrieve((url or ASSETS_URL) + p.name, tmp)
                break
            except OSError:
                if attempt == 3:
                    raise
                print("  connection dropped, retrying ...", flush=True)
                time.sleep(5 * (attempt + 1))
        tmp.replace(p)  # only a complete file gets the real name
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
