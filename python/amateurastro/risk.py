"""Supernova progenitor risk: which massive stars are closest to core collapse?

    python -m amateurastro.risk fetch    # luminous stars: Hipparcos (too bright for Gaia) + Gaia to 2 kpc
    python -m amateurastro.risk update   # score every candidate -> risk table (GET /risk reads it)

A star needs about 8 M_sun or more to end as a core-collapse supernova. For each candidate:
  Teff + luminosity -> fit_mass (MIST tracks) -> mass and where it is in its life (locate)
  -> fraction of life used, and time left until the end of its track (core collapse).
Repeating it at the low and high mass edges gives a range. Massive stars live ~5-40 Myr, and spend
their last ~10% as supergiants, so a red supergiant like Betelgeuse has ~0.1 Myr or less left.
"""
import math
import re
import sys

import numpy as np
import pandas as pd

from amateurastro import db, ingest, mist

MIN_MASS = 8.0
# VizieR mirrors, tried in order (2026-12: CDS returns 404, Harvard's database was unreachable for hours)
VIZIER_SERVERS = ["vizier.cfa.harvard.edu", "vizier.idia.ac.za", "vizier.cds.unistra.fr"]
HIP_COLS = ["HIP", "RAICRS", "DEICRS", "Vmag", "Plx", "e_Plx", "B-V", "SpType"]
TABLE = """CREATE TABLE IF NOT EXISTS risk (
    source_id INTEGER PRIMARY KEY,
    mass REAL, mass_lo REAL, mass_hi REAL,     -- M_sun
    phase INTEGER, age_yr REAL, lifetime_yr REAL,
    time_left_yr REAL, time_left_lo REAL, time_left_hi REAL,  -- range from the mass range
    life_used REAL,                            -- age / lifetime, 0..1
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
)"""

# Spectral type -> Teff. Code = letter offset + subtype (O5 = 5, B2 = 12, M2 = 62).
# Main-sequence scale: Pecaut & Mamajek 2013. Red supergiants are cooler at the same type:
# Levesque et al. 2005. Hot supergiants are close enough to the dwarf scale for this purpose.
_LETTER = {"O": 0, "B": 10, "A": 20, "F": 30, "G": 40, "K": 50, "M": 60}
_DWARF = [(3, 44900), (5, 41400), (7, 36500), (9, 31900), (10, 31400), (11, 26000), (12, 20600),
          (13, 17000), (15, 15700), (17, 14000), (18, 12300), (19, 10700), (20, 9700), (22, 8840),
          (25, 8080), (30, 7220), (32, 6810), (35, 6510), (38, 6170), (40, 5920), (42, 5770),
          (45, 5660), (48, 5490), (50, 5280), (52, 4990), (55, 4450), (57, 4050), (60, 3850),
          (62, 3560), (64, 3210), (66, 2860)]
_RSG = [(50, 4300), (51, 4100), (55, 3840), (60, 3790), (61, 3745), (62, 3660), (63, 3605),
        (64, 3535), (65, 3450)]


def parse_sptype(sp: str):
    """'M2Ib' -> (62.0, True). First star of a composite ('M1Ib + B2.5V'). None if unreadable."""
    m = re.match(r"\s*([OBAFGKM])(\d(?:\.\d+)?)?\s*(Ia\+?|Iab|Ib|III|II|IV|V|I|0)?", sp or "")
    if not m:
        return None
    code = _LETTER[m.group(1)] + float(m.group(2) or 5)
    supergiant = m.group(3) in ("I", "Ia", "Ia+", "Iab", "Ib", "0")
    return code, supergiant


def teff_from(sptype: str | None, b_v: float | None) -> float | None:
    p = parse_sptype(sptype)
    if p:
        code, sg = p
        table = _RSG if sg and code >= 50 else _DWARF
        x, y = zip(*table)
        return float(np.interp(code, x, y))
    # Ballesteros 2012 (poor for hot stars, hence 2nd choice). Not past B-V = 2: carbon stars (types C, N, R, S,
    # which the parser skips) are redder still, and the ~2200 K that gives sends bc_v off to absurd luminosities
    if b_v is not None and not math.isnan(b_v) and b_v <= 2.0:
        return 4600 * (1 / (0.92 * b_v + 1.7) + 1 / (0.92 * b_v + 0.62))
    return None


def bc_v(teff: float) -> float:
    """Bolometric correction for the V band (Flower 1996 as corrected by Torres 2010)."""
    lt = math.log10(teff)
    if lt < 3.70:
        a = (-0.190537291496456e5, 0.155144866764412e5, -0.421278819301717e4, 0.381476328422343e3)
    elif lt < 3.90:
        a = (-0.370510203809015e5, 0.385672629965804e5, -0.150651486316025e5, 0.261724637119416e4,
             -0.170623810323864e3)
    else:
        a = (-0.118115450538963e6, 0.137145973583929e6, -0.636233812100225e5, 0.147412923562646e5,
             -0.170587278406872e4, 0.788731721804990e2)
    return sum(c * lt ** i for i, c in enumerate(a))


def hipparcos(row_limit: int = -1, **query) -> pd.DataFrame:
    """Rows of the Hipparcos main catalog (HIP_COLS), from the first VizieR mirror that answers.
    query: column constraints, e.g. Vmag="<7"."""
    from astroquery.vizier import Vizier
    errors = []
    for server in VIZIER_SERVERS:
        try:
            v = Vizier(row_limit=row_limit, columns=HIP_COLS, timeout=120)
            v.VIZIER_SERVER = server
            return v.query_constraints(catalog="I/239/hip_main", **query)[0].to_pandas()
        except Exception as e:  # mirror down -> try the next one
            errors.append(f"{server}: {str(e)[:100]}")
    raise ConnectionError("all VizieR mirrors failed: " + "; ".join(errors))


def hipparcos_luminous(max_abs_v: float = -2.0) -> pd.DataFrame:
    """Hipparcos stars brighter than M_V = max_abs_v, as rows for the stars table (negative ids)."""
    h = hipparcos(Plx=">0.5", Vmag="<7")
    h = h[h["Plx"] / h["e_Plx"] > 3]
    h["abs_v"] = h["Vmag"] + 5 * np.log10(h["Plx"] / 100)
    h = h[h["abs_v"] < max_abs_v].copy()
    h["teff"] = [teff_from(s, b) for s, b in zip(h["SpType"], h["B-V"])]
    h = h.dropna(subset=["teff"])
    # note: no dust correction; distant reddened stars come out too faint (L too low) -> masses low
    h["lum"] = 10 ** (-0.4 * (h["abs_v"] + h["teff"].map(bc_v) - 4.74))
    return pd.DataFrame({"source_id": -h["HIP"].astype("int64"), "ra": h["RAICRS"], "dec": h["DEICRS"],
                         "parallax": h["Plx"], "distance_pc": 1000 / h["Plx"], "teff": h["teff"],
                         "lum": h["lum"], "hip": h["HIP"].astype("int64"), "sptype": h["SpType"]})


def fetch():
    con = db.connect()
    hip = hipparcos_luminous()
    db.upsert(con, "stars", hip.drop(columns=["hip", "sptype"]))
    db.upsert(con, "aliases", pd.DataFrame({"source_id": hip["source_id"], "catalog": "hip",
                                            "ext_id": hip["hip"].astype(str)}))
    print(f"{len(hip)} luminous Hipparcos stars (ids = -HIP)")
    # Gaia stars brighter than 2000 L_sun out to 2 kpc (the tops of the HR diagram). Such stars are
    # brighter than G ~ 13 at that distance; the magnitude cut keeps the archive query small enough.
    try:
        gaia = ingest._gaia("g.phot_g_mean_mag < 13 AND g.parallax > 0.5 AND g.parallax_over_error > 5 "
                            "AND a.lum_flame >= 2000", 20_000)
        db.upsert(con, "stars", gaia)
        print(f"{len(gaia)} luminous Gaia stars")
    except Exception as e:  # the archive is flaky; Hipparcos alone still gives the brightest candidates
        print(f"Gaia query failed ({str(e)[:80].strip()}); kept the Hipparcos stars")


def score(teff: float, lum: float, feh: float = 0.0):
    """dict with mass, phase, time left (and its range) for one star, or None if it's no progenitor."""
    eng = mist.engine()
    f = eng.fit_mass(feh, math.log10(teff), math.log10(lum))
    if not f.ok or f.mass_hi < MIN_MASS:
        return None

    def at(mass):
        try:
            s = eng.locate(mass, feh, math.log10(teff), math.log10(lum))
        except ValueError:
            return None
        return s, s.lifetime - s.age

    mid = at(f.mass)
    if mid is None:
        return None
    s, left = mid
    edges = [x[1] for x in (at(f.mass_lo), at(f.mass_hi)) if x]
    return {"mass": f.mass, "mass_lo": f.mass_lo, "mass_hi": f.mass_hi, "phase": s.phase, "age_yr": s.age,
            "lifetime_yr": s.lifetime, "time_left_yr": left, "time_left_lo": min(edges + [left]),
            "time_left_hi": max(edges + [left]), "life_used": s.age / s.lifetime}


def _name_hipparcos(con, ids):
    """Proper names (Betelgeuse = '* alf Ori') for Hipparcos-only stars, via SIMBAD 'HIP n'."""
    have = {r[0] for r in con.execute("SELECT gaia_dr3_id FROM objects WHERE gaia_dr3_id < 0")}
    todo = [i for i in ids if i not in have]
    if not todo:
        return
    try:
        names = ingest.simbad_lookup([f"HIP {-i}" for i in todo])
    except ConnectionError as e:  # SIMBAD down: the list just shows HIP numbers
        print(f"no names: {e}")
        return
    # These stars have no Gaia id; objects.gaia_dr3_id holds our own (negative) id for them.
    names["gaia_dr3_id"] = -names["name"].str.split().str[-1].astype("int64")
    db.upsert(con, "objects", names)


def update(con=None):
    con = con or db.connect()
    con.execute(TABLE)
    rows = con.execute("SELECT source_id, teff, lum, mh FROM stars WHERE teff > 0 AND lum >= 1000").fetchall()
    out = []
    for sid, teff, lum, mh in rows:
        r = score(teff, lum, mh if mh is not None else 0.0)
        if r:
            out.append({"source_id": sid, **r})
    with con:
        con.execute("DELETE FROM risk")
    db.upsert(con, "risk", pd.DataFrame(out))
    _name_hipparcos(con, [r["source_id"] for r in out if r["source_id"] < 0])
    print(f"{len(out)} of {len(rows)} luminous stars are core-collapse candidates (>= {MIN_MASS:g} M_sun)")


if __name__ == "__main__":
    {"fetch": fetch, "update": update}[sys.argv[1]]()
