"""Local SQLite cache for everything we pull from the archives."""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "astro.db"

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
CREATE TABLE IF NOT EXISTS mass_estimates (  -- astroml.masses, for stars Gaia has no mass for
    source_id INTEGER PRIMARY KEY,
    mass REAL, mass_lo REAL, mass_hi REAL,  -- M_sun: median and 16th-84th percentile
    method TEXT,
    fetched_at TEXT DEFAULT CURRENT_TIMESTAMP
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
